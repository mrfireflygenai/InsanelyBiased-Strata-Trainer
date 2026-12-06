// train/loss_kernels.cu - K3 + K4: Fused vocab-tiled lm_head loss (online logsumexp, CE, top-20+other KD,
// optional top-16+other stock anchor KL, zero-cancellation backward probabilities) plus deterministic fixed-tile
// BF16 Tensor-Core GEMM for batch-invariant K3 execution.
//
// Copyright (c) 2026 Strata contributors.
#include "gguf_dequant.cuh"
#include "strata_train_api.h"

#include <cuda_bf16.h>
#include <cuda_runtime.h>
#include <math_constants.h>
#include <stdint.h>

namespace strata::train {

void set_last_error(const char* what, cudaError_t e);
void set_last_error_msg(const char* msg);
int ensure_device(int device_index);
int check_cuda(const char* what);

namespace {

constexpr int LOSS_THREADS = 256;

__device__ __forceinline__ float warp_max(float v) {
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) v = fmaxf(v, __shfl_xor_sync(0xffffffffu, v, off));
    return v;
}

__device__ __forceinline__ float warp_sum(float v) {
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) v += __shfl_xor_sync(0xffffffffu, v, off);
    return v;
}

// K3 Step 1: Online logsumexp update over vocab tile [v0, v0 + V_tile) + sparse logit gather.
// 1 block of 256 threads per token in [0, C). Fixed reduction order across threads -> deterministic!
__global__ void __launch_bounds__(LOSS_THREADS)
loss_online_lse_tile_kernel(
    const float* __restrict__ logits_tile,
    float* __restrict__ row_max,
    float* __restrict__ row_sum,
    const int32_t* __restrict__ sparse_ids,
    float* __restrict__ sparse_logits,
    int C,
    int V_tile,
    int v0) {

    const int t = blockIdx.x;
    if (t >= C) return;

    const float* row = logits_tile + (size_t) t * V_tile;

    // Gather sparse logits falling in [v0, v0 + V_tile).
    if (threadIdx.x < STRATA_LOSS_MAX_SPARSE) {
        const int32_t sid = sparse_ids[(size_t) t * STRATA_LOSS_MAX_SPARSE + threadIdx.x];
        if (sid >= v0 && sid < v0 + V_tile) {
            sparse_logits[(size_t) t * STRATA_LOSS_MAX_SPARSE + threadIdx.x] = row[sid - v0];
        }
    }

    // Pass 1: tile max.
    float tmax = -CUDART_INF_F;
    for (int j = threadIdx.x; j < V_tile; j += LOSS_THREADS) {
        tmax = fmaxf(tmax, row[j]);
    }
    tmax = warp_max(tmax);
    __shared__ float s_part[8];
    if ((threadIdx.x & 31) == 0) s_part[threadIdx.x >> 5] = tmax;
    __syncthreads();

    __shared__ float s_m_new;
    if (threadIdx.x == 0) {
        float bm = s_part[0];
#pragma unroll
        for (int w = 1; w < 8; ++w) bm = fmaxf(bm, s_part[w]);
        const float m_old = row_max[t];
        s_m_new = fmaxf(m_old, bm);
    }
    __syncthreads();

    const float m_new = s_m_new;
    // Pass 2: sum exp(z - m_new).
    float tsum = 0.0f;
    for (int j = threadIdx.x; j < V_tile; j += LOSS_THREADS) {
        tsum += expf(row[j] - m_new);
    }
    tsum = warp_sum(tsum);
    if ((threadIdx.x & 31) == 0) s_part[threadIdx.x >> 5] = tsum;
    __syncthreads();

    if (threadIdx.x == 0) {
        float bsum = 0.0f;
#pragma unroll
        for (int w = 0; w < 8; ++w) bsum += s_part[w];
        const float m_old = row_max[t];
        const float s_old = row_sum[t];
        const float scaled_old = (s_old > 0.0f) ? (s_old * expf(m_old - m_new)) : 0.0f;
        row_max[t] = m_new;
        row_sum[t] = scaled_old + bsum;
    }
}

// Helper: insert or merge (id, delta) into deduplicated per-token array (max 37 entries).
__device__ __forceinline__ void merge_sparse(
    int32_t ids[STRATA_LOSS_MAX_SPARSE],
    float deltas[STRATA_LOSS_MAX_SPARSE],
    int& count,
    int32_t id,
    float delta) {

    if (id < 0 || delta == 0.0f) return;
    for (int i = 0; i < count; ++i) {
        if (ids[i] == id) {
            deltas[i] += delta;
            return;
        }
    }
    if (count < STRATA_LOSS_MAX_SPARSE) {
        ids[count] = id;
        deltas[count] = delta;
        ++count;
    }
}

// K3 Step 2: Compute exact CE, top-20+other KD, optional top-16+other Anchor KL, and deduplicated backward coeffs.
// Exact match to train.py chunk_loss (lines 40-56), including clamp_min subgradient rules!
__global__ void __launch_bounds__(128)
loss_sparse_eval_kernel(
    const float* __restrict__ row_max,
    const float* __restrict__ row_sum,
    const int32_t* __restrict__ labels,
    const int32_t* __restrict__ kd_ids,
    const float* __restrict__ kd_lps,
    const uint8_t* __restrict__ has_kd,
    const int32_t* __restrict__ anc_ids,
    const float* __restrict__ anc_lps,
    const uint8_t* __restrict__ has_anc,
    const float* __restrict__ sparse_logits,
    float ce_scale,
    float kd_scale,
    float anc_scale,
    float* __restrict__ lse_out,
    float* __restrict__ ce_out,
    float* __restrict__ kd_out,
    float* __restrict__ anc_out,
    float* __restrict__ c_q_out,
    int32_t* __restrict__ uniq_ids_out,
    float* __restrict__ uniq_deltas_out,
    int32_t* __restrict__ n_uniq_out,
    int C) {

    const int t = blockIdx.x * blockDim.x + threadIdx.x;
    if (t >= C) return;

    const float lse = row_max[t] + logf(row_sum[t]);
    if (lse_out != nullptr) lse_out[t] = lse;

    const float* sl = sparse_logits + (size_t) t * STRATA_LOSS_MAX_SPARSE;

    int32_t u_ids[STRATA_LOSS_MAX_SPARSE];
    float   u_deltas[STRATA_LOSS_MAX_SPARSE];
    int     n_u = 0;
    float   c_q = 0.0f;

    // 1. Cross-Entropy term (slot 0)
    float ce_val = 0.0f;
    const int32_t y = labels[t];
    if (y >= 0) {
        ce_val = lse - sl[0];
        if (ce_scale != 0.0f) {
            c_q += ce_scale;
            merge_sparse(u_ids, u_deltas, n_u, y, -ce_scale);
        }
    }
    if (ce_out != nullptr) ce_out[t] = ce_val;

    // Helper lambda for Top-K + "other" KL (identical form for KD top-20 and Anchor top-16).
    const auto eval_sparse_kl = [&](const int32_t* ids_ptr, const float* lps_ptr, int K,
                                    int slot_off, float scale) -> float {
        float p_sum = 0.0f;
        float q_sum = 0.0f;
        float kl_val = 0.0f;
        float p_arr[STRATA_LOSS_MAX_KD];
        float q_arr[STRATA_LOSS_MAX_KD];
        int32_t id_arr[STRATA_LOSS_MAX_KD];
        bool val_arr[STRATA_LOSS_MAX_KD];

        for (int i = 0; i < K; ++i) {
            const float lp = lps_ptr[i];
            const bool valid = isfinite(lp);
            val_arr[i] = valid;
            id_arr[i]  = ids_ptr[i];
            if (valid) {
                const float lqi = sl[slot_off + i] - lse;
                const float pi  = expf(lp);
                const float qi  = expf(lqi);
                p_arr[i] = pi;
                q_arr[i] = qi;
                p_sum += pi;
                q_sum += qi;
                kl_val += pi * (lp - lqi);
            } else {
                p_arr[i] = 0.0f;
                q_arr[i] = 0.0f;
            }
        }

        const float po_raw = 1.0f - p_sum;
        const float po     = (po_raw > 0.0f) ? po_raw : 0.0f;
        const float qo_raw = 1.0f - q_sum;
        const float qo     = (qo_raw > 1e-6f) ? qo_raw : 1e-6f;
        if (po > 1e-6f) {
            const float po_c = (po > 1e-12f) ? po : 1e-12f;
            kl_val += po * (logf(po_c) - logf(qo));
        }

        if (scale != 0.0f) {
            // Exact analytical derivative matching PyTorch clamp_min(1e-6) subgradient.
            const float gamma = (po > 1e-6f && qo_raw > 1e-6f) ? (po / qo) : 0.0f;
            const float s_g   = p_sum - gamma * q_sum;
            c_q += scale * s_g;
            for (int i = 0; i < K; ++i) {
                if (val_arr[i]) {
                    merge_sparse(u_ids, u_deltas, n_u, id_arr[i], scale * (gamma * q_arr[i] - p_arr[i]));
                }
            }
        }
        return kl_val;
    };

    // 2. Top-20 KD term (slots 1..20)
    float kd_val = 0.0f;
    if (has_kd != nullptr && has_kd[t] != 0) {
        kd_val = eval_sparse_kl(
            kd_ids + (size_t) t * STRATA_LOSS_MAX_KD,
            kd_lps + (size_t) t * STRATA_LOSS_MAX_KD,
            STRATA_LOSS_MAX_KD, 1, kd_scale);
    }
    if (kd_out != nullptr) kd_out[t] = kd_val;

    // 3. Optional Top-16 Stock-Anchor KL term (slots 21..36)
    float anc_val = 0.0f;
    if (has_anc != nullptr && has_anc[t] != 0) {
        anc_val = eval_sparse_kl(
            anc_ids + (size_t) t * STRATA_LOSS_MAX_ANC,
            anc_lps + (size_t) t * STRATA_LOSS_MAX_ANC,
            STRATA_LOSS_MAX_ANC, 1 + STRATA_LOSS_MAX_KD, anc_scale);
    }
    if (anc_out != nullptr) anc_out[t] = anc_val;

    if (c_q_out != nullptr) {
        c_q_out[t] = c_q;
        n_uniq_out[t] = n_u;
        int32_t* dst_ids = uniq_ids_out + (size_t) t * STRATA_LOSS_MAX_SPARSE;
        float*   dst_del = uniq_deltas_out + (size_t) t * STRATA_LOSS_MAX_SPARSE;
        for (int i = 0; i < n_u; ++i) {
            dst_ids[i] = u_ids[i];
            dst_del[i] = u_deltas[i];
        }
    }
}

// K3 Step 3: Recomputed logits_tile [C, V_tile] fp32 -> dz_tile [C, V_tile] bf16, fusing deduplicated sparse deltas
// in fp32 BEFORE bf16 rounding to eliminate catastrophic cancellation when q_y ~ 1.0!
__global__ void __launch_bounds__(LOSS_THREADS)
loss_bwd_probs_tile_kernel(
    const float* __restrict__ logits_tile,
    const float* __restrict__ lse,
    const float* __restrict__ c_q,
    const int32_t* __restrict__ uniq_ids,
    const float* __restrict__ uniq_deltas,
    const int32_t* __restrict__ n_uniq,
    __nv_bfloat16* __restrict__ dz_tile,
    int C,
    int V_tile,
    int v0) {

    const int t = blockIdx.x;
    if (t >= C) return;

    const float lse_t = lse[t];
    const float cq_t  = c_q[t];
    const float* src  = logits_tile + (size_t) t * V_tile;
    __nv_bfloat16* dst = dz_tile + (size_t) t * V_tile;

    // Dense pass: dz = bf16(c_q * exp(z - lse)).
    for (int j = threadIdx.x; j < V_tile; j += LOSS_THREADS) {
        const float q = expf(src[j] - lse_t);
        dst[j] = __float2bfloat16_rn(cq_t * q);
    }
    __syncthreads();

    // Sparse correction pass: all uniq_ids are strictly distinct -> zero write-write races!
    const int nu = n_uniq[t];
    if (threadIdx.x < nu) {
        const int32_t sid = uniq_ids[(size_t) t * STRATA_LOSS_MAX_SPARSE + threadIdx.x];
        if (sid >= v0 && sid < v0 + V_tile) {
            const int local_j = sid - v0;
            const float delta = uniq_deltas[(size_t) t * STRATA_LOSS_MAX_SPARSE + threadIdx.x];
            const float q = expf(src[local_j] - lse_t);
            dst[local_j] = __float2bfloat16_rn(cq_t * q + delta);
        }
    }
}

// ------------------------------------------------------------------------------------------------------------------
// K4: Deterministic Batch-Invariant BF16 Tensor-Core GEMM (fixed BM=64, BN=128, BK=32, fixed K-reduction order).
//   TRANS_B == true:  C[M, N] = (ACC ? C : 0) + A[M, K] @ B[N, K]^T
//   TRANS_B == false: C[M, N] = (ACC ? C : 0) + A[M, K] @ B[K, N]
// Every output row m depends ONLY on A[m, :] and B, independent of M or other rows in the batch!
// ------------------------------------------------------------------------------------------------------------------
constexpr int DET_THREADS   = 256;
constexpr int DET_BM        = 64;
constexpr int DET_BN        = 128;
constexpr int DET_BK        = 32;
constexpr int DET_BK_STRIDE = 40;
constexpr int DET_BN_STRIDE = 136;

template <bool TRANS_B, bool ACC>
__global__ void __launch_bounds__(DET_THREADS, 2)
bf16_gemm_det_kernel(
    const __nv_bfloat16* __restrict__ A,
    const __nv_bfloat16* __restrict__ B,
    float* __restrict__ C,
    int M,
    int N,
    int K) {

    const int m0 = blockIdx.x * DET_BM;
    const int n0_blk = blockIdx.y * DET_BN;

    alignas(16) __shared__ __nv_bfloat16 sA[DET_BM][DET_BK_STRIDE];
    alignas(16) __shared__ __nv_bfloat16 sB_nt[TRANS_B ? DET_BN : 1][TRANS_B ? DET_BK_STRIDE : 1];
    alignas(16) __shared__ __nv_bfloat16 sB_nn[TRANS_B ? 1 : DET_BK][TRANS_B ? 1 : DET_BN_STRIDE];
    (void) sB_nt; (void) sB_nn;

    const int tid     = threadIdx.x;
    const int warp_id = tid >> 5;
    const int lane    = tid & 31;
    const int wm      = warp_id >> 1;
    const int wn      = warp_id & 1;
    const int gid     = lane >> 2;
    const int tid4    = lane & 3;

    float acc[8][4] = {};
    const int m_base = wm * 16;
    const int n_base = wn * 64;

    for (int k0 = 0; k0 < K; k0 += DET_BK) {
        // Load A [64, 32] (bounds checked on M and K).
        {
            const int r = tid >> 2;
            const int c8 = tid & 3;
            const int gm = m0 + r;
            const int gk = k0 + 8 * c8;
            if (gm < M && gk + 8 <= K && (K & 7) == 0) {
                *reinterpret_cast<uint4*>(&sA[r][8 * c8]) = *reinterpret_cast<const uint4*>(A + (size_t) gm * K + gk);
            } else {
                for (int j = 0; j < 8; ++j) {
                    sA[r][8 * c8 + j] = (gm < M && gk + j < K) ? A[(size_t) gm * K + gk + j] : __float2bfloat16_rn(0.0f);
                }
            }
        }

        // Load B tile.
        if constexpr (TRANS_B) {
            // B is [N, K], load [128, 32] (256 threads -> 2 threads/row -> 16 bf16/thread).
            const int r = tid >> 1;
            const int h = tid & 1;
            const int gn = n0_blk + r;
            const int gk = k0 + 16 * h;
            if (gn < N && gk + 16 <= K && (K & 7) == 0) {
                const uint4* src4 = reinterpret_cast<const uint4*>(B + (size_t) gn * K + gk);
                uint4* dst4 = reinterpret_cast<uint4*>(&sB_nt[r][16 * h]);
                dst4[0] = src4[0];
                dst4[1] = src4[1];
            } else {
                for (int j = 0; j < 16; ++j) {
                    sB_nt[r][16 * h + j] = (gn < N && gk + j < K) ? B[(size_t) gn * K + gk + j] : __float2bfloat16_rn(0.0f);
                }
            }
        } else {
            // B is [K, N], load [32, 128] (256 threads -> 8 threads/row -> 16 bf16/thread).
            const int r = tid >> 3;
            const int c = tid & 7;
            const int gk = k0 + r;
            const int gn = n0_blk + 16 * c;
            if (gk < K && gn + 16 <= N && (N & 7) == 0) {
                const uint4* src4 = reinterpret_cast<const uint4*>(B + (size_t) gk * N + gn);
                uint4* dst4 = reinterpret_cast<uint4*>(&sB_nn[r][16 * c]);
                dst4[0] = src4[0];
                dst4[1] = src4[1];
            } else {
                for (int j = 0; j < 16; ++j) {
                    sB_nn[r][16 * c + j] = (gk < K && gn + j < N) ? B[(size_t) gk * N + gn + j] : __float2bfloat16_rn(0.0f);
                }
            }
        }
        __syncthreads();

#pragma unroll
        for (int ks = 0; ks < 2; ++ks) {
            const int k_sub = ks * 16;
            uint32_t a0, a1, a2, a3;
            ldmatrix_x4(a0, a1, a2, a3, &sA[m_base + (lane & 15)][k_sub + ((lane >> 4) << 3)]);

#pragma unroll
            for (int nt2 = 0; nt2 < 4; ++nt2) {
                const int n0 = n_base + nt2 * 16;
                uint32_t b00, b10, b01, b11;
                if constexpr (TRANS_B) {
                    ldmatrix_x4(b00, b10, b01, b11,
                                &sB_nt[n0 + ((lane >> 4) << 3) + (lane & 7)][k_sub + (((lane >> 3) & 1) << 3)]);
                } else {
                    ldmatrix_x4_trans(b00, b10, b01, b11,
                                      &sB_nn[k_sub + (lane & 15)][n0 + ((lane >> 4) << 3)]);
                }
                mma_m16n8k16_f32_bf16(acc[2 * nt2 + 0][0], acc[2 * nt2 + 0][1],
                                      acc[2 * nt2 + 0][2], acc[2 * nt2 + 0][3],
                                      a0, a1, a2, a3, b00, b10,
                                      acc[2 * nt2 + 0][0], acc[2 * nt2 + 0][1],
                                      acc[2 * nt2 + 0][2], acc[2 * nt2 + 0][3]);
                mma_m16n8k16_f32_bf16(acc[2 * nt2 + 1][0], acc[2 * nt2 + 1][1],
                                      acc[2 * nt2 + 1][2], acc[2 * nt2 + 1][3],
                                      a0, a1, a2, a3, b01, b11,
                                      acc[2 * nt2 + 1][0], acc[2 * nt2 + 1][1],
                                      acc[2 * nt2 + 1][2], acc[2 * nt2 + 1][3]);
            }
        }
        __syncthreads();
    }

    const int gm0 = m0 + m_base + gid;
    const int gm1 = m0 + m_base + gid + 8;
#pragma unroll
    for (int nt = 0; nt < 8; ++nt) {
        const int gn0 = n0_blk + n_base + nt * 8 + 2 * tid4;
        if (gm0 < M) {
            if (gn0 < N) {
                float& dst = C[(size_t) gm0 * N + gn0];
                dst = ACC ? (dst + acc[nt][0]) : acc[nt][0];
            }
            if (gn0 + 1 < N) {
                float& dst = C[(size_t) gm0 * N + gn0 + 1];
                dst = ACC ? (dst + acc[nt][1]) : acc[nt][1];
            }
        }
        if (gm1 < M) {
            if (gn0 < N) {
                float& dst = C[(size_t) gm1 * N + gn0];
                dst = ACC ? (dst + acc[nt][2]) : acc[nt][2];
            }
            if (gn0 + 1 < N) {
                float& dst = C[(size_t) gm1 * N + gn0 + 1];
                dst = ACC ? (dst + acc[nt][3]) : acc[nt][3];
            }
        }
    }
}

}  // namespace
}  // namespace strata::train

extern "C" {

STRATA_TRAIN_API int strata_loss_online_lse_tile(
    const float* logits_tile,
    float* row_max,
    float* row_sum,
    const int32_t* sparse_ids,
    float* sparse_logits,
    int C,
    int V_tile,
    int v0,
    int device_index,
    void* stream) {

    using namespace strata::train;
    int rc = ensure_device(device_index);
    if (rc != 0) return rc;
    if (C <= 0 || V_tile <= 0) return 0;

    loss_online_lse_tile_kernel<<<C, LOSS_THREADS, 0, static_cast<cudaStream_t>(stream)>>>(
        logits_tile, row_max, row_sum, sparse_ids, sparse_logits, C, V_tile, v0);
    return check_cuda("loss_online_lse_tile_kernel");
}

STRATA_TRAIN_API int strata_loss_sparse_eval(
    const float* row_max,
    const float* row_sum,
    const int32_t* labels,
    const int32_t* kd_ids,
    const float* kd_lps,
    const uint8_t* has_kd,
    const int32_t* anc_ids,
    const float* anc_lps,
    const uint8_t* has_anc,
    const float* sparse_logits,
    float ce_scale,
    float kd_scale,
    float anc_scale,
    float* lse_out,
    float* ce_out,
    float* kd_out,
    float* anc_out,
    float* c_q_out,
    int32_t* uniq_ids_out,
    float* uniq_deltas_out,
    int32_t* n_uniq_out,
    int C,
    int device_index,
    void* stream) {

    using namespace strata::train;
    int rc = ensure_device(device_index);
    if (rc != 0) return rc;
    if (C <= 0) return 0;

    const int blocks = (C + 127) / 128;
    loss_sparse_eval_kernel<<<blocks, 128, 0, static_cast<cudaStream_t>(stream)>>>(
        row_max, row_sum, labels, kd_ids, kd_lps, has_kd, anc_ids, anc_lps, has_anc,
        sparse_logits, ce_scale, kd_scale, anc_scale,
        lse_out, ce_out, kd_out, anc_out, c_q_out, uniq_ids_out, uniq_deltas_out, n_uniq_out, C);
    return check_cuda("loss_sparse_eval_kernel");
}

STRATA_TRAIN_API int strata_loss_bwd_probs_tile(
    const float* logits_tile,
    const float* lse,
    const float* c_q,
    const int32_t* uniq_ids,
    const float* uniq_deltas,
    const int32_t* n_uniq,
    void* dz_tile_bf16,
    int C,
    int V_tile,
    int v0,
    int device_index,
    void* stream) {

    using namespace strata::train;
    int rc = ensure_device(device_index);
    if (rc != 0) return rc;
    if (C <= 0 || V_tile <= 0) return 0;

    loss_bwd_probs_tile_kernel<<<C, LOSS_THREADS, 0, static_cast<cudaStream_t>(stream)>>>(
        logits_tile, lse, c_q, uniq_ids, uniq_deltas, n_uniq,
        static_cast<__nv_bfloat16*>(dz_tile_bf16), C, V_tile, v0);
    return check_cuda("loss_bwd_probs_tile_kernel");
}

STRATA_TRAIN_API int strata_bf16_gemm_det(
    const void* a_bf16,
    const void* b_bf16,
    float* c_fp32,
    int M,
    int N,
    int K,
    int trans_b,
    int accumulate,
    int device_index,
    void* stream) {

    using namespace strata::train;
    int rc = ensure_device(device_index);
    if (rc != 0) return rc;
    if (M <= 0 || N <= 0 || K <= 0) return 0;

    const dim3 grid((M + DET_BM - 1) / DET_BM, (N + DET_BN - 1) / DET_BN, 1);
    cudaStream_t s = static_cast<cudaStream_t>(stream);
    const auto* a = static_cast<const __nv_bfloat16*>(a_bf16);
    const auto* b = static_cast<const __nv_bfloat16*>(b_bf16);

    if (trans_b && !accumulate) {
        bf16_gemm_det_kernel<true, false><<<grid, DET_THREADS, 0, s>>>(a, b, c_fp32, M, N, K);
    } else if (trans_b && accumulate) {
        bf16_gemm_det_kernel<true, true><<<grid, DET_THREADS, 0, s>>>(a, b, c_fp32, M, N, K);
    } else if (!trans_b && !accumulate) {
        bf16_gemm_det_kernel<false, false><<<grid, DET_THREADS, 0, s>>>(a, b, c_fp32, M, N, K);
    } else {
        bf16_gemm_det_kernel<false, true><<<grid, DET_THREADS, 0, s>>>(a, b, c_fp32, M, N, K);
    }
    return check_cuda("bf16_gemm_det_kernel");
}

}  // extern "C"
