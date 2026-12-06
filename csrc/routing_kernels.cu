// train/routing_kernels.cu - K2: GPU group-limited top-k routing, deterministic stable permutation,
// tile worklist builder (zero host sync), and analytical routing backward.
//
// Matches Ling-3.0-tiny MoE.route (model.py MoE.route):
//   scores = sigmoid(logits)
//   sel    = scores + expert_bias
//   gs     = sel.view(N, 8, 16).topk(2).sum(-1)
//   gidx   = gs.topk(4)
//   idx    = masked_sel.topk(8)
//   w      = scores.gather(idx); w = w / (w.sum(-1) + 1e-20) * 2.5
//
// Copyright (c) 2026 Strata contributors.
#include "strata_train_api.h"

#include <cuda_runtime.h>
#include <math_constants.h>
#include <stdint.h>
#include <string>

namespace strata::train {

// Shared thread-local last error string + device switch helper (used across all train TUs).
static thread_local std::string g_last_error;

void set_last_error(const char* what, cudaError_t e) {
    g_last_error = std::string(what) + ": " + cudaGetErrorString(e);
}

void set_last_error_msg(const char* msg) {
    g_last_error = msg ? msg : "";
}

int ensure_device(int device_index) {
    static thread_local int current_dev = -1;
    if (device_index >= 0 && device_index != current_dev) {
        cudaError_t e = cudaSetDevice(device_index);
        if (e != cudaSuccess) {
            set_last_error("cudaSetDevice", e);
            return (int) e;
        }
        current_dev = device_index;
    }
    return 0;
}

int check_cuda(const char* what) {
    cudaError_t e = cudaGetLastError();
    if (e != cudaSuccess) {
        set_last_error(what, e);
        return (int) e;
    }
    return 0;
}

namespace {

constexpr int ROUTE_BLOCK_TOKS = 64;   // 64 tokens per block (8 warps -> 8 tokens/warp, or 256 threads = 8 warps)
constexpr int ROUTE_THREADS    = 256;  // 8 warps; each warp loops over 8 tokens sequentially to fill block_hist

// Exact group-limited top-k for Ling-3.0-tiny: E=128, G=8 (16 per group), topk_g=4, top_k=8.
// 1 warp (32 lanes) handles 1 token:
//   lane l in [0..31]: group g = l >> 2 (0..7), sub = l & 3 (0..3), holds 4 experts: 16*g + 4*sub + {0,1,2,3}.
// Deterministic tie-breaking: strictly smaller index wins on equal float values (matches PyTorch stable/topk).
__global__ void __launch_bounds__(ROUTE_THREADS)
route_topk_hist_kernel(
    const float* __restrict__ logits,
    const float* __restrict__ expert_bias,
    int32_t* __restrict__ idx_out,
    float* __restrict__ w_out,
    float* __restrict__ scores_sel_out,
    int32_t* __restrict__ block_hist,
    int N,
    float route_scale) {

    __shared__ int32_t s_hist[128];
    if (threadIdx.x < 128) s_hist[threadIdx.x] = 0;
    __syncthreads();

    const int warp_id = threadIdx.x >> 5;
    const int lane    = threadIdx.x & 31;
    const int g       = lane >> 2;  // 0..7
    const int sub     = lane & 3;   // 0..3
    const int e_base  = g * 16 + sub * 4;

    // Load expert bias for this lane's 4 experts once per block (reused across up to 8 tokens/warp).
    const float4 b4 = *reinterpret_cast<const float4*>(expert_bias + e_base);
    const float bias[4] = {b4.x, b4.y, b4.z, b4.w};

    const int tok_start = blockIdx.x * ROUTE_BLOCK_TOKS;
    const int tok_end   = (tok_start + ROUTE_BLOCK_TOKS < N) ? (tok_start + ROUTE_BLOCK_TOKS) : N;

    for (int tok = tok_start + warp_id; tok < tok_end; tok += 8) {
        const float4 lg4 = *reinterpret_cast<const float4*>(logits + (size_t) tok * 128 + e_base);
        const float lg[4] = {lg4.x, lg4.y, lg4.z, lg4.w};

        float sc[4];
        float sel[4];
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            // Standard IEEE expf matches PyTorch sigmoid to <= 1 ULP.
            sc[i]  = 1.0f / (1.0f + expf(-lg[i]));
            sel[i] = sc[i] + bias[i];
        }

        // Step 1: Per-group top-2 sum over the 4 lanes of group g (16 experts).
        float t0 = -CUDART_INF_F, t1 = -CUDART_INF_F;
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            const float v = sel[i];
            if (v > t0) {
                t1 = t0;
                t0 = v;
            } else if (v > t1) {
                t1 = v;
            }
        }
        // Merge (t0, t1) across the 4 lanes in the same group (offsets 1, 2 within 4-lane sub-group).
#pragma unroll
        for (int off = 1; off <= 2; off <<= 1) {
            const float o0 = __shfl_xor_sync(0xffffffffu, t0, off, 4);
            const float o1 = __shfl_xor_sync(0xffffffffu, t1, off, 4);
            float n0, n1;
            if (o0 > t0) {
                n0 = o0;
                n1 = fmaxf(t0, o1);
            } else {
                n0 = t0;
                n1 = fmaxf(t1, o0);
            }
            t0 = n0;
            t1 = n1;
        }
        const float group_score = t0 + t1;

        // Step 2: Gather all 8 group scores to lane 0 and pick top-4 groups (lower group index wins ties).
        uint32_t gmask = 0u;
        float gs_all[8];
#pragma unroll
        for (int gg = 0; gg < 8; ++gg) {
            gs_all[gg] = __shfl_sync(0xffffffffu, group_score, gg * 4);
        }
        if (lane == 0) {
            uint32_t used = 0u;
#pragma unroll
            for (int r = 0; r < 4; ++r) {
                int best_g = -1;
                float best_v = -CUDART_INF_F;
#pragma unroll
                for (int gg = 0; gg < 8; ++gg) {
                    if ((used & (1u << gg)) == 0u) {
                        const float v = gs_all[gg];
                        if (best_g < 0 || v > best_v) {
                            best_v = v;
                            best_g = gg;
                        }
                    }
                }
                used |= (1u << best_g);
            }
            gmask = used;
        }
        gmask = __shfl_sync(0xffffffffu, gmask, 0);

        // Mask out unselected groups.
        if ((gmask & (1u << g)) == 0u) {
#pragma unroll
            for (int i = 0; i < 4; ++i) sel[i] = -CUDART_INF_F;
        }

        // Step 3: Pick top-8 experts across all 32 lanes (lower expert id wins exact ties).
        int32_t sel_idx[8];
        float   sel_sc[8];
#pragma unroll
        for (int k = 0; k < 8; ++k) {
            float best_v = -CUDART_INF_F;
            int   best_e = 128;
            int   best_local = -1;
#pragma unroll
            for (int i = 0; i < 4; ++i) {
                const float v = sel[i];
                const int   e = e_base + i;
                if (v > best_v || (v == best_v && e < best_e)) {
                    best_v = v;
                    best_e = e;
                    best_local = i;
                }
            }
            float best_s = (best_local >= 0) ? sc[best_local] : 0.0f;

            // Warp argmax reduction with deterministic lower-id tie-break.
#pragma unroll
            for (int off = 16; off > 0; off >>= 1) {
                const float ov = __shfl_xor_sync(0xffffffffu, best_v, off);
                const int   oe = __shfl_xor_sync(0xffffffffu, best_e, off);
                const float os = __shfl_xor_sync(0xffffffffu, best_s, off);
                if (ov > best_v || (ov == best_v && oe < best_e)) {
                    best_v = ov;
                    best_e = oe;
                    best_s = os;
                }
            }

            sel_idx[k] = best_e;
            sel_sc[k]  = best_s;

            // Mask out the chosen expert in the lane that owns it.
            if (best_e >= e_base && best_e < e_base + 4) {
                sel[best_e - e_base] = -CUDART_INF_F;
            }
        }

        // Step 4: Normalize selected scores * route_scale, write outputs, and increment shared histogram.
        if (lane < 8) {
            float sum_s = 0.0f;
#pragma unroll
            for (int k = 0; k < 8; ++k) sum_s += sel_sc[k];
            const float denom = sum_s + 1e-20f;
            const int32_t e = sel_idx[lane];
            const float s = sel_sc[lane];
            const size_t pos = (size_t) tok * 8 + lane;
            idx_out[pos] = e;
            scores_sel_out[pos] = s;
            w_out[pos] = (s / denom) * route_scale;
            atomicAdd(&s_hist[e], 1);
        }
    }

    __syncthreads();
    if (threadIdx.x < 128) {
        block_hist[(size_t) blockIdx.x * 128 + threadIdx.x] = s_hist[threadIdx.x];
    }
}

// Single-block scan over block_hist [num_blocks, 128] -> per-block offsets, counts[128], offsets[129],
// and dense tile_map [max_tiles * 3] = (expert_id, row_start, row_count) with sentinel -1.
__global__ void __launch_bounds__(128)
scan_hist_build_tiles_kernel(
    int32_t* __restrict__ block_hist,
    int32_t* __restrict__ counts_out,
    int32_t* __restrict__ offsets_out,
    int32_t* __restrict__ tile_map,
    int num_blocks,
    int tile_bm,
    int max_tiles) {

    const int e = threadIdx.x;  // 0..127

    // Exclusive prefix sum across blocks for expert e -> per-block local start offset within expert e.
    int32_t total = 0;
    for (int b = 0; b < num_blocks; ++b) {
        int32_t c = block_hist[(size_t) b * 128 + e];
        block_hist[(size_t) b * 128 + e] = total;
        total += c;
    }
    counts_out[e] = total;

    // Exclusive scan of counts[0..127] and ntiles[0..127] across 128 threads (4 warps).
    __shared__ int32_t s_cnt[128];
    __shared__ int32_t s_off[129];
    __shared__ int32_t s_ntiles[128];
    __shared__ int32_t s_toff[129];

    s_cnt[e] = total;
    s_ntiles[e] = (total + tile_bm - 1) / tile_bm;
    __syncthreads();

    if (e == 0) {
        int32_t acc_r = 0;
        int32_t acc_t = 0;
        for (int i = 0; i < 128; ++i) {
            s_off[i] = acc_r;
            s_toff[i] = acc_t;
            acc_r += s_cnt[i];
            acc_t += s_ntiles[i];
        }
        s_off[128] = acc_r;
        s_toff[128] = acc_t;
    }
    __syncthreads();

    offsets_out[e] = s_off[e];
    if (e == 0) offsets_out[128] = s_off[128];

    // Write tile_map entries for expert e.
    const int32_t row_base = s_off[e];
    const int32_t t_base   = s_toff[e];
    const int32_t nt       = s_ntiles[e];
    for (int t = 0; t < nt; ++t) {
        const int32_t r0 = row_base + t * tile_bm;
        const int32_t rem = total - t * tile_bm;
        const int32_t rc = (rem < tile_bm) ? rem : tile_bm;
        const int32_t ti = t_base + t;
        tile_map[3 * ti + 0] = e;
        tile_map[3 * ti + 1] = r0;
        tile_map[3 * ti + 2] = rc;
    }

    // Fill remaining sentinel slots in tile_map with expert_id = -1.
    const int32_t total_tiles = s_toff[128];
    for (int ti = total_tiles + e; ti < max_tiles; ti += 128) {
        tile_map[3 * ti + 0] = -1;
        tile_map[3 * ti + 1] = 0;
        tile_map[3 * ti + 2] = 0;
    }
}

// Deterministic stable scatter permutation:
// For each block of ROUTE_BLOCK_TOKS tokens, processes assignments in strictly ascending (tok, slot) order
// so within every expert e, sorted_assign contains assignments in exact ascending order (identical to argsort(stable=True)).
__global__ void __launch_bounds__(128)
scatter_perm_stable_kernel(
    const int32_t* __restrict__ idx,
    const int32_t* __restrict__ offsets,
    const int32_t* __restrict__ block_hist,
    int32_t* __restrict__ sorted_assign,
    int32_t* __restrict__ inv_perm,
    int N) {

    // Load this block's tokens' expert assignments into shared memory (64 * 8 = 512 ints = 2 KB).
    __shared__ int32_t s_idx[ROUTE_BLOCK_TOKS * 8];
    const int tok_start = blockIdx.x * ROUTE_BLOCK_TOKS;
    const int tok_end   = (tok_start + ROUTE_BLOCK_TOKS < N) ? (tok_start + ROUTE_BLOCK_TOKS) : N;
    const int n_assign  = (tok_end - tok_start) * 8;

    for (int i = threadIdx.x; i < n_assign; i += 128) {
        s_idx[i] = idx[tok_start * 8 + i];
    }
    __syncthreads();

    // Thread e owns expert e (0..127) and scans the block's <= 512 assignments in exact ascending order!
    // Zero atomics, 100% deterministic stable order, 512 shared-memory broadcasts (~0.005 ms total).
    const int e = threadIdx.x;
    int32_t dst = offsets[e] + block_hist[(size_t) blockIdx.x * 128 + e];
    const int32_t base_assign = tok_start * 8;
    for (int i = 0; i < n_assign; ++i) {
        if (s_idx[i] == e) {
            const int32_t a = base_assign + i;
            sorted_assign[dst] = a;
            inv_perm[a] = dst;
            ++dst;
        }
    }
}

// Analytical routing backward:
//   Forward: s_k = sigmoid(logits[n, idx[n,k]]), S = sum_j s_j + 1e-20, w_k = R * s_k / S.
//   Backward:
//     dot_wdw = sum_j w_j * dw_j
//     ds_k    = (R * dw_k - dot_wdw) / S
//     dlogits[n, idx[n,k]] = ds_k * s_k * (1 - s_k),  0 elsewhere.
__global__ void __launch_bounds__(256)
route_bwd_kernel(
    const float* __restrict__ dw,
    const int32_t* __restrict__ idx,
    const float* __restrict__ w,
    const float* __restrict__ scores_sel,
    float* __restrict__ dlogits,
    int N,
    float route_scale) {

    // 1 warp (32 lanes) handles 1 token: zeroes 128 floats (4 floats/lane) and scatters the 8 gradients.
    const int warp_id = (blockIdx.x * blockDim.x + threadIdx.x) >> 5;
    const int lane    = threadIdx.x & 31;
    if (warp_id >= N) return;

    float* row = dlogits + (size_t) warp_id * 128;
    *reinterpret_cast<float4*>(row + lane * 4) = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
    __syncwarp();

    if (lane < 8) {
        const size_t base = (size_t) warp_id * 8;
        const float sk  = scores_sel[base + lane];
        const float wk  = w[base + lane];
        const float dwk = dw[base + lane];
        const int32_t e = idx[base + lane];

        // Sum sk and wk*dwk across lanes 0..7 using warp shuffle.
        float sum_s = sk;
        float dot_w = wk * dwk;
#pragma unroll
        for (int off = 4; off > 0; off >>= 1) {
            sum_s += __shfl_xor_sync(0x000000ffu, sum_s, off, 8);
            dot_w += __shfl_xor_sync(0x000000ffu, dot_w, off, 8);
        }
        const float denom = sum_s + 1e-20f;
        const float ds = (route_scale * dwk - dot_w) / denom;
        row[e] = ds * sk * (1.0f - sk);
    }
}

// ------------------------------------------------------------------------------------------------------------------
// Softmax top-k routing (e.g. Qwen4-35B-A3B: E=256, top_k=8; supports E in {64, 128, 256}, top_k in [1..16]).
// ------------------------------------------------------------------------------------------------------------------
template <int E_EXP>
__global__ void __launch_bounds__(ROUTE_THREADS)
route_softmax_topk_hist_kernel(
    const float* __restrict__ logits,
    int32_t* __restrict__ idx_out,
    float* __restrict__ w_out,
    float* __restrict__ probs_sel_out,
    int32_t* __restrict__ block_hist,
    int N,
    int top_k,
    int norm_topk_prob,
    float route_scale) {

    constexpr int PER_LANE = E_EXP / 32;
    __shared__ int32_t s_hist[E_EXP];
    for (int i = threadIdx.x; i < E_EXP; i += ROUTE_THREADS) s_hist[i] = 0;
    __syncthreads();

    const int warp_id = threadIdx.x >> 5;
    const int lane    = threadIdx.x & 31;
    const int e_base  = lane * PER_LANE;

    const int tok_start = blockIdx.x * ROUTE_BLOCK_TOKS;
    const int tok_end   = (tok_start + ROUTE_BLOCK_TOKS < N) ? (tok_start + ROUTE_BLOCK_TOKS) : N;

    for (int tok = tok_start + warp_id; tok < tok_end; tok += 8) {
        const float* row = logits + (size_t) tok * E_EXP + e_base;
        float vals[PER_LANE];
        float lmax = -CUDART_INF_F;
#pragma unroll
        for (int i = 0; i < PER_LANE; ++i) {
            vals[i] = row[i];
            lmax = fmaxf(lmax, vals[i]);
        }
#pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
            lmax = fmaxf(lmax, __shfl_xor_sync(0xffffffffu, lmax, off));
        }

        float lsum = 0.0f;
#pragma unroll
        for (int i = 0; i < PER_LANE; ++i) {
            vals[i] = expf(vals[i] - lmax);
            lsum += vals[i];
        }
#pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
            lsum += __shfl_xor_sync(0xffffffffu, lsum, off);
        }
        const float inv_sum = 1.0f / lsum;
#pragma unroll
        for (int i = 0; i < PER_LANE; ++i) {
            vals[i] *= inv_sum;
        }

        int32_t sel_idx[16];
        float   sel_p[16];
        for (int k = 0; k < top_k; ++k) {
            float best_v = -CUDART_INF_F;
            int   best_e = E_EXP;
#pragma unroll
            for (int i = 0; i < PER_LANE; ++i) {
                const float v = vals[i];
                const int   e = e_base + i;
                if (v > best_v || (v == best_v && e < best_e)) {
                    best_v = v;
                    best_e = e;
                }
            }
#pragma unroll
            for (int off = 16; off > 0; off >>= 1) {
                const float ov = __shfl_xor_sync(0xffffffffu, best_v, off);
                const int   oe = __shfl_xor_sync(0xffffffffu, best_e, off);
                if (ov > best_v || (ov == best_v && oe < best_e)) {
                    best_v = ov;
                    best_e = oe;
                }
            }
            sel_idx[k] = best_e;
            sel_p[k]   = best_v;
            if (best_e >= e_base && best_e < e_base + PER_LANE) {
                vals[best_e - e_base] = -CUDART_INF_F;
            }
        }

        if (lane < top_k) {
            float sum_p = 0.0f;
            for (int k = 0; k < top_k; ++k) sum_p += sel_p[k];
            const int32_t e = sel_idx[lane];
            const float p = sel_p[lane];
            const size_t pos = (size_t) tok * (size_t) top_k + lane;
            idx_out[pos] = e;
            probs_sel_out[pos] = p;
            w_out[pos] = norm_topk_prob ? ((p / (sum_p + 1e-20f)) * route_scale) : (p * route_scale);
            atomicAdd(&s_hist[e], 1);
        }
    }

    __syncthreads();
    for (int i = threadIdx.x; i < E_EXP; i += ROUTE_THREADS) {
        block_hist[(size_t) blockIdx.x * E_EXP + i] = s_hist[i];
    }
}

template <int E_EXP>
__global__ void __launch_bounds__(E_EXP)
scan_hist_build_tiles_general_kernel(
    int32_t* __restrict__ block_hist,
    int32_t* __restrict__ counts_out,
    int32_t* __restrict__ offsets_out,
    int32_t* __restrict__ tile_map,
    int num_blocks,
    int tile_bm,
    int max_tiles) {

    const int e = threadIdx.x;
    int32_t total = 0;
    for (int b = 0; b < num_blocks; ++b) {
        int32_t c = block_hist[(size_t) b * E_EXP + e];
        block_hist[(size_t) b * E_EXP + e] = total;
        total += c;
    }
    counts_out[e] = total;

    __shared__ int32_t s_cnt[E_EXP];
    __shared__ int32_t s_off[E_EXP + 1];
    __shared__ int32_t s_ntiles[E_EXP];
    __shared__ int32_t s_toff[E_EXP + 1];

    s_cnt[e] = total;
    s_ntiles[e] = (total + tile_bm - 1) / tile_bm;
    __syncthreads();

    if (e == 0) {
        int32_t acc_r = 0;
        int32_t acc_t = 0;
        for (int i = 0; i < E_EXP; ++i) {
            s_off[i] = acc_r;
            s_toff[i] = acc_t;
            acc_r += s_cnt[i];
            acc_t += s_ntiles[i];
        }
        s_off[E_EXP] = acc_r;
        s_toff[E_EXP] = acc_t;
    }
    __syncthreads();

    offsets_out[e] = s_off[e];
    if (e == 0) offsets_out[E_EXP] = s_off[E_EXP];

    const int32_t row_base = s_off[e];
    const int32_t t_base   = s_toff[e];
    const int32_t nt       = s_ntiles[e];
    for (int t = 0; t < nt; ++t) {
        const int32_t r0 = row_base + t * tile_bm;
        const int32_t rem = total - t * tile_bm;
        const int32_t rc = (rem < tile_bm) ? rem : tile_bm;
        const int32_t ti = t_base + t;
        tile_map[3 * ti + 0] = e;
        tile_map[3 * ti + 1] = r0;
        tile_map[3 * ti + 2] = rc;
    }

    const int32_t total_tiles = s_toff[E_EXP];
    for (int ti = total_tiles + e; ti < max_tiles; ti += E_EXP) {
        tile_map[3 * ti + 0] = -1;
        tile_map[3 * ti + 1] = 0;
        tile_map[3 * ti + 2] = 0;
    }
}

template <int E_EXP>
__global__ void __launch_bounds__(E_EXP)
scatter_perm_stable_general_kernel(
    const int32_t* __restrict__ idx,
    const int32_t* __restrict__ offsets,
    const int32_t* __restrict__ block_hist,
    int32_t* __restrict__ sorted_assign,
    int32_t* __restrict__ inv_perm,
    int N,
    int top_k) {

    __shared__ int32_t s_idx[ROUTE_BLOCK_TOKS * 16];
    const int tok_start = blockIdx.x * ROUTE_BLOCK_TOKS;
    const int tok_end   = (tok_start + ROUTE_BLOCK_TOKS < N) ? (tok_start + ROUTE_BLOCK_TOKS) : N;
    const int n_assign  = (tok_end - tok_start) * top_k;

    for (int i = threadIdx.x; i < n_assign; i += E_EXP) {
        s_idx[i] = idx[(size_t) tok_start * top_k + i];
    }
    __syncthreads();

    const int e = threadIdx.x;
    int32_t dst = offsets[e] + block_hist[(size_t) blockIdx.x * E_EXP + e];
    const int32_t base_assign = tok_start * top_k;
    for (int i = 0; i < n_assign; ++i) {
        if (s_idx[i] == e) {
            const int32_t a = base_assign + i;
            sorted_assign[dst] = a;
            inv_perm[a] = dst;
            ++dst;
        }
    }
}

template <int E_EXP>
__global__ void __launch_bounds__(256)
route_softmax_bwd_kernel(
    const float* __restrict__ logits,
    const float* __restrict__ dw,
    const int32_t* __restrict__ idx,
    const float* __restrict__ w,
    const float* __restrict__ probs_sel,
    float* __restrict__ dlogits,
    int N,
    int top_k,
    int norm_topk_prob,
    float route_scale) {

    constexpr int PER_LANE = E_EXP / 32;
    const int warp_id = (blockIdx.x * blockDim.x + threadIdx.x) >> 5;
    const int lane    = threadIdx.x & 31;
    if (warp_id >= N) return;

    float* drow = dlogits + (size_t) warp_id * E_EXP;
    const size_t base = (size_t) warp_id * (size_t) top_k;

    // Compute dot_w = sum_{k=0..top_k-1} w[k] * dw[k] across lanes 0..31.
    float my_w = (lane < top_k) ? w[base + lane] : 0.0f;
    float my_dw = (lane < top_k) ? dw[base + lane] : 0.0f;
    float dot_w = my_w * my_dw;
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        dot_w += __shfl_xor_sync(0xffffffffu, dot_w, off);
    }

    if (norm_topk_prob) {
        // Partition function cancels identically: dlogits[e_k] = w_k * (dw_k - dot_w / route_scale), 0 elsewhere.
        const int e_base = lane * PER_LANE;
#pragma unroll
        for (int i = 0; i < PER_LANE; ++i) drow[e_base + i] = 0.0f;
        __syncwarp();
        if (lane < top_k) {
            const int32_t e = idx[base + lane];
            const float inv_r = (route_scale != 0.0f) ? (1.0f / route_scale) : 0.0f;
            drow[e] = my_w * (my_dw - dot_w * inv_r);
        }
    } else {
        // Unnormalized softmax top-k: dlogits[e] = p[e] * (g[e] - dot_w), where g[e_k] = route_scale * dw_k.
        const int e_base = lane * PER_LANE;
        const float* lrow = logits + (size_t) warp_id * E_EXP + e_base;
        float vals[PER_LANE];
        float lmax = -CUDART_INF_F;
#pragma unroll
        for (int i = 0; i < PER_LANE; ++i) {
            vals[i] = lrow[i];
            lmax = fmaxf(lmax, vals[i]);
        }
#pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
            lmax = fmaxf(lmax, __shfl_xor_sync(0xffffffffu, lmax, off));
        }
        float lsum = 0.0f;
#pragma unroll
        for (int i = 0; i < PER_LANE; ++i) {
            vals[i] = expf(vals[i] - lmax);
            lsum += vals[i];
        }
#pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
            lsum += __shfl_xor_sync(0xffffffffu, lsum, off);
        }
        const float inv_sum = 1.0f / lsum;
#pragma unroll
        for (int i = 0; i < PER_LANE; ++i) {
            drow[e_base + i] = -(vals[i] * inv_sum) * dot_w;
        }
        __syncwarp();
        if (lane < top_k) {
            const int32_t e = idx[base + lane];
            const float pk = probs_sel[base + lane];
            drow[e] += pk * route_scale * my_dw;
        }
    }
}

}  // namespace
}  // namespace strata::train

extern "C" {

STRATA_TRAIN_API const char* strata_train_last_error(void) {
    return strata::train::g_last_error.c_str();
}

STRATA_TRAIN_API int strata_route_group_topk_fwd(
    const float* logits,
    const float* expert_bias,
    int32_t* idx_out,
    float* w_out,
    float* scores_sel_out,
    int32_t* counts_out,
    int32_t* offsets_out,
    int32_t* sorted_assign_out,
    int32_t* inv_perm_out,
    int32_t* tile_map_out,
    int32_t* block_hist_scratch,
    int N,
    int n_exp,
    int top_k,
    int n_group,
    int topk_group,
    float route_scale,
    int tile_bm,
    int max_tiles,
    int device_index,
    void* stream) {

    using namespace strata::train;
    if (n_exp != 128 || top_k != 8 || n_group != 8 || topk_group != 4) {
        set_last_error_msg("strata_route_group_topk_fwd currently specialized for E=128, top_k=8, G=8, topk_g=4");
        return -1;
    }
    int rc = ensure_device(device_index);
    if (rc != 0) return rc;
    if (N <= 0) return 0;

    cudaStream_t s = static_cast<cudaStream_t>(stream);
    const int num_blocks = (N + ROUTE_BLOCK_TOKS - 1) / ROUTE_BLOCK_TOKS;

    route_topk_hist_kernel<<<num_blocks, ROUTE_THREADS, 0, s>>>(
        logits, expert_bias, idx_out, w_out, scores_sel_out, block_hist_scratch, N, route_scale);
    rc = check_cuda("route_topk_hist_kernel");
    if (rc != 0) return rc;

    scan_hist_build_tiles_kernel<<<1, 128, 0, s>>>(
        block_hist_scratch, counts_out, offsets_out, tile_map_out, num_blocks, tile_bm, max_tiles);
    rc = check_cuda("scan_hist_build_tiles_kernel");
    if (rc != 0) return rc;

    scatter_perm_stable_kernel<<<num_blocks, 128, 0, s>>>(
        idx_out, offsets_out, block_hist_scratch, sorted_assign_out, inv_perm_out, N);
    return check_cuda("scatter_perm_stable_kernel");
}

STRATA_TRAIN_API int strata_route_group_topk_bwd(
    const float* dw,
    const int32_t* idx,
    const float* w,
    const float* scores_sel,
    float* dlogits_out,
    int N,
    int n_exp,
    int top_k,
    float route_scale,
    int device_index,
    void* stream) {

    using namespace strata::train;
    if (n_exp != 128 || top_k != 8) {
        set_last_error_msg("strata_route_group_topk_bwd currently specialized for E=128, top_k=8");
        return -1;
    }
    int rc = ensure_device(device_index);
    if (rc != 0) return rc;
    if (N <= 0) return 0;

    cudaStream_t s = static_cast<cudaStream_t>(stream);
    const int warps_per_block = 8;
    const int blocks = (N + warps_per_block - 1) / warps_per_block;
    route_bwd_kernel<<<blocks, 256, 0, s>>>(dw, idx, w, scores_sel, dlogits_out, N, route_scale);
    return check_cuda("route_bwd_kernel");
}

STRATA_TRAIN_API int strata_route_softmax_topk_fwd(
    const float* logits,
    int32_t* idx_out,
    float* w_out,
    float* probs_sel_out,
    int32_t* counts_out,
    int32_t* offsets_out,
    int32_t* sorted_assign_out,
    int32_t* inv_perm_out,
    int32_t* tile_map_out,
    int32_t* block_hist_scratch,
    int N,
    int n_exp,
    int top_k,
    int norm_topk_prob,
    float route_scale,
    int tile_bm,
    int max_tiles,
    int device_index,
    void* stream) {

    using namespace strata::train;
    if ((n_exp != 64 && n_exp != 128 && n_exp != 256) || top_k < 1 || top_k > 16) {
        set_last_error_msg("strata_route_softmax_topk_fwd requires n_exp in {64, 128, 256} and 1 <= top_k <= 16");
        return -1;
    }
    int rc = ensure_device(device_index);
    if (rc != 0) return rc;
    if (N <= 0) return 0;

    cudaStream_t s = static_cast<cudaStream_t>(stream);
    const int num_blocks = (N + ROUTE_BLOCK_TOKS - 1) / ROUTE_BLOCK_TOKS;

#define LAUNCH_SOFTMAX_ROUTE(E_EXP)                                                                                \
    do {                                                                                                           \
        route_softmax_topk_hist_kernel<E_EXP><<<num_blocks, ROUTE_THREADS, 0, s>>>(                                \
            logits, idx_out, w_out, probs_sel_out, block_hist_scratch, N, top_k, norm_topk_prob, route_scale);     \
        rc = check_cuda("route_softmax_topk_hist_kernel");                                                         \
        if (rc != 0) return rc;                                                                                    \
        scan_hist_build_tiles_general_kernel<E_EXP><<<1, E_EXP, 0, s>>>(                                           \
            block_hist_scratch, counts_out, offsets_out, tile_map_out, num_blocks, tile_bm, max_tiles);            \
        rc = check_cuda("scan_hist_build_tiles_general_kernel");                                                   \
        if (rc != 0) return rc;                                                                                    \
        scatter_perm_stable_general_kernel<E_EXP><<<num_blocks, E_EXP, 0, s>>>(                                    \
            idx_out, offsets_out, block_hist_scratch, sorted_assign_out, inv_perm_out, N, top_k);                  \
        return check_cuda("scatter_perm_stable_general_kernel");                                                   \
    } while (0)

    switch (n_exp) {
        case 64:  LAUNCH_SOFTMAX_ROUTE(64);
        case 128: LAUNCH_SOFTMAX_ROUTE(128);
        case 256: LAUNCH_SOFTMAX_ROUTE(256);
        default:  return -1;
    }
#undef LAUNCH_SOFTMAX_ROUTE
}

STRATA_TRAIN_API int strata_route_softmax_topk_bwd(
    const float* logits,
    const float* dw,
    const int32_t* idx,
    const float* w,
    const float* probs_sel,
    float* dlogits_out,
    int N,
    int n_exp,
    int top_k,
    int norm_topk_prob,
    float route_scale,
    int device_index,
    void* stream) {

    using namespace strata::train;
    if ((n_exp != 64 && n_exp != 128 && n_exp != 256) || top_k < 1 || top_k > 16) {
        set_last_error_msg("strata_route_softmax_topk_bwd requires n_exp in {64, 128, 256} and 1 <= top_k <= 16");
        return -1;
    }
    int rc = ensure_device(device_index);
    if (rc != 0) return rc;
    if (N <= 0) return 0;

    cudaStream_t s = static_cast<cudaStream_t>(stream);
    const int blocks = (N + 7) / 8;
    switch (n_exp) {
        case 64:
            route_softmax_bwd_kernel<64><<<blocks, 256, 0, s>>>(
                logits, dw, idx, w, probs_sel, dlogits_out, N, top_k, norm_topk_prob, route_scale);
            break;
        case 128:
            route_softmax_bwd_kernel<128><<<blocks, 256, 0, s>>>(
                logits, dw, idx, w, probs_sel, dlogits_out, N, top_k, norm_topk_prob, route_scale);
            break;
        case 256:
            route_softmax_bwd_kernel<256><<<blocks, 256, 0, s>>>(
                logits, dw, idx, w, probs_sel, dlogits_out, N, top_k, norm_topk_prob, route_scale);
            break;
        default: return -1;
    }
    return check_cuda("route_softmax_bwd_kernel");
}

}  // extern "C"
