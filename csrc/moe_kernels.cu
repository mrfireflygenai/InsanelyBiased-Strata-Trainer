// train/moe_kernels.cu - K1 + K4: Fused grouped MoE forward & backward CUDA kernels using
// sm_80+/sm_89/sm_120 BF16 Tensor-Core MMA (mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32)
// with on-the-fly shared-memory tile dequantization for INT8_ROW, Q8_0, Q6_K, IQ3_XXS, and IQ3_S.
//
// Quantization block formats and lookup tables follow llama.cpp / ggml (MIT License).
// Copyright (c) 2023-2026 The ggml authors.
// Copyright (c) 2026 Strata contributors.
#include "gguf_dequant.cuh"
#include "strata_train_api.h"

#include <cuda_bf16.h>
#include <cuda_runtime.h>
#include <stdint.h>

namespace strata::train {

// Defined in routing_kernels.cu
void set_last_error(const char* what, cudaError_t e);
void set_last_error_msg(const char* msg);
int ensure_device(int device_index);
int check_cuda(const char* what);

namespace {

constexpr int MOE_THREADS   = 256;   // 8 warps: 4 warps along M (16 rows each), 2 warps along N
constexpr int MOE_BM        = 64;
constexpr int MOE_BN        = 128;
constexpr int MOE_BK        = 32;
constexpr int MOE_BK_STRIDE = 40;    // 32 + 8 bf16 padding -> 80 bytes/row (16B aligned, bank-conflict-free)
constexpr int MOE_BN_STRIDE = 136;   // 128 + 8 bf16 padding -> 272 bytes/row (16B aligned, bank-conflict-free)

// Helper: runtime-format dispatch wrapper (used only when FMT == -1, uniform across half-block -> zero divergence).
template <int FMT>
__device__ __forceinline__ void dequant_16_dispatch(
    int runtime_fmt,
    const uint8_t* __restrict__ row_ptr,
    float row_scale_f32,
    int k_start,
    const uint32_t* __restrict__ grid_xxs,
    const uint32_t* __restrict__ grid_s,
    __nv_bfloat16* __restrict__ dst_smem) {

    if constexpr (FMT >= 0) {
        const uint32_t* lut = (FMT == STRATA_FMT_IQ3_XXS) ? grid_xxs :
                              (FMT == STRATA_FMT_IQ3_S)   ? grid_s   : nullptr;
        dequant_16_to_smem_bf16<FMT>(row_ptr, row_scale_f32, k_start, lut, dst_smem);
    } else {
        switch (runtime_fmt) {
            case STRATA_FMT_INT8_ROW:
                dequant_16_to_smem_bf16<STRATA_FMT_INT8_ROW>(row_ptr, row_scale_f32, k_start, nullptr, dst_smem);
                break;
            case STRATA_FMT_Q8_0:
                dequant_16_to_smem_bf16<STRATA_FMT_Q8_0>(row_ptr, row_scale_f32, k_start, nullptr, dst_smem);
                break;
            case STRATA_FMT_Q6_K:
                dequant_16_to_smem_bf16<STRATA_FMT_Q6_K>(row_ptr, row_scale_f32, k_start, nullptr, dst_smem);
                break;
            case STRATA_FMT_IQ3_XXS:
                dequant_16_to_smem_bf16<STRATA_FMT_IQ3_XXS>(row_ptr, row_scale_f32, k_start, grid_xxs, dst_smem);
                break;
            case STRATA_FMT_IQ3_S:
                dequant_16_to_smem_bf16<STRATA_FMT_IQ3_S>(row_ptr, row_scale_f32, k_start, grid_s, dst_smem);
                break;
            case STRATA_FMT_IQ2_XXS:
                dequant_16_to_smem_bf16<STRATA_FMT_IQ2_XXS>(row_ptr, row_scale_f32, k_start, nullptr, dst_smem);
                break;
            case STRATA_FMT_IQ2_XS:
                dequant_16_to_smem_bf16<STRATA_FMT_IQ2_XS>(row_ptr, row_scale_f32, k_start, nullptr, dst_smem);
                break;
            case STRATA_FMT_IQ2_S:
                dequant_16_to_smem_bf16<STRATA_FMT_IQ2_S>(row_ptr, row_scale_f32, k_start, nullptr, dst_smem);
                break;
            case STRATA_FMT_IQ1_M:
                dequant_16_to_smem_bf16<STRATA_FMT_IQ1_M>(row_ptr, row_scale_f32, k_start, nullptr, dst_smem);
                break;
            case STRATA_FMT_Q4_K:
                dequant_16_to_smem_bf16<STRATA_FMT_Q4_K>(row_ptr, row_scale_f32, k_start, nullptr, dst_smem);
                break;
            case STRATA_FMT_BF16:
                dequant_16_to_smem_bf16<STRATA_FMT_BF16>(row_ptr, row_scale_f32, k_start, nullptr, dst_smem);
                break;
            default:
                break;
        }
    }
}

// Cooperative load of activation tile A [BM=64, BK=32] bf16 into sA[64][40].
// 256 threads -> 4 threads per row -> each thread loads 8 bf16 (one uint4 = 16 bytes!).
// If GATHER_SHIFT >= 0, source token row is (s_assign[r] >> GATHER_SHIFT); else contiguous (row0 + r).
template <int GATHER_SHIFT>
__device__ __forceinline__ void load_a_tile_64x32(
    const __nv_bfloat16* __restrict__ src,
    const int32_t* __restrict__ s_assign,
    int row0,
    int nrows,
    int k0,
    int K,
    __nv_bfloat16 sA[MOE_BM][MOE_BK_STRIDE],
    int tid) {

    const int r = tid >> 2;       // 0..63
    const int c8 = tid & 3;       // 0..3 -> 8*c8 in {0, 8, 16, 24}
    uint4 val = make_uint4(0u, 0u, 0u, 0u);
    if (r < nrows) {
        const int src_row = (GATHER_SHIFT >= 0) ? (s_assign[r] >> GATHER_SHIFT) : (row0 + r);
        val = *reinterpret_cast<const uint4*>(src + (size_t) src_row * K + k0 + 8 * c8);
    }
    *reinterpret_cast<uint4*>(&sA[r][8 * c8]) = val;
}

// ------------------------------------------------------------------------------------------------------------------
// Kernel 1: Fused Gate + Up Grouped Forward GEMM + In-Register SwiGLU
//   Grid: (max_tiles, I / 64, 1), Block: 256 threads.
//   Each block handles:
//     - one active tile from tile_map[blockIdx.x] = (expert, row0, nrows <= 64)
//     - 64 gate features [f0..f0+63] AND the matching 64 up features [f0..f0+63]
//   Warp layout: 4 warps M (16 rows each) x 2 warps N (32 gate + 32 up cols each).
//   SwiGLU runs purely in registers with ZERO extra HBM passes!
// ------------------------------------------------------------------------------------------------------------------
template <int FMT>
__global__ void __launch_bounds__(MOE_THREADS, 2)
moe_gu_swiglu_fwd_kernel(
    const __nv_bfloat16* __restrict__ x,
    const uint8_t* __restrict__ w_gate,
    const uint8_t* __restrict__ w_up,
    const __nv_bfloat16* __restrict__ s_gate,
    const __nv_bfloat16* __restrict__ s_up,
    int gate_fmt,
    int up_fmt,
    size_t gate_row_bytes,
    size_t up_row_bytes,
    size_t gate_exp_bytes,
    size_t up_exp_bytes,
    size_t s_gate_exp_stride,
    size_t s_up_exp_stride,
    const int32_t* __restrict__ sorted_assign,
    const int32_t* __restrict__ tile_map,
    __nv_bfloat16* __restrict__ h_out,
    __nv_bfloat16* __restrict__ ab_out,
    int save_ab,
    int H,
    int I,
    int top_k_shift) {

    const int ti = blockIdx.x;
    const int e  = tile_map[3 * ti + 0];
    if (e < 0) return;
    const int row0  = tile_map[3 * ti + 1];
    const int nrows = tile_map[3 * ti + 2];
    const int f0    = blockIdx.y * 64;   // 64 features per block (64 gate + 64 up = 128 weight rows)

    alignas(16) __shared__ __nv_bfloat16 sA[MOE_BM][MOE_BK_STRIDE];      // 5,120 B
    alignas(16) __shared__ __nv_bfloat16 sB[MOE_BN][MOE_BK_STRIDE];      // 10,240 B (rows 0..63 = gate, 64..127 = up)
    __shared__ int32_t s_assign[MOE_BM];                     // 256 B
    __shared__ uint32_t s_grid_xxs[(FMT == STRATA_FMT_IQ3_XXS || FMT < 0) ? 256 : 1];
    __shared__ uint32_t s_grid_s[(FMT == STRATA_FMT_IQ3_S || FMT < 0) ? 512 : 1];

    const int tid     = threadIdx.x;
    const int warp_id = tid >> 5;
    const int lane    = tid & 31;
    const int wm      = warp_id >> 1;  // 0..3 -> rows [wm*16 .. wm*16+15]
    const int wn      = warp_id & 1;   // 0..1 -> features [wn*32 .. wn*32+31]
    const int gid     = lane >> 2;     // 0..7
    const int tid4    = lane & 3;      // 0..3

    if (tid < MOE_BM) {
        s_assign[tid] = (tid < nrows) ? sorted_assign[row0 + tid] : 0;
    }
    if constexpr (FMT == STRATA_FMT_IQ3_XXS || FMT < 0) {
        if (FMT == STRATA_FMT_IQ3_XXS || gate_fmt == STRATA_FMT_IQ3_XXS || up_fmt == STRATA_FMT_IQ3_XXS) {
            stage_grid_lut<STRATA_FMT_IQ3_XXS, MOE_THREADS>(s_grid_xxs, tid);
        }
    }
    if constexpr (FMT == STRATA_FMT_IQ3_S || FMT < 0) {
        if (FMT == STRATA_FMT_IQ3_S || gate_fmt == STRATA_FMT_IQ3_S || up_fmt == STRATA_FMT_IQ3_S) {
            stage_grid_lut<STRATA_FMT_IQ3_S, MOE_THREADS>(s_grid_s, tid);
        }
    }
    __syncthreads();

    // Each thread loads 16 elements of one weight row per BK=32 step (256 threads / 128 rows = 2 threads/row).
    const int w_row_local = tid >> 1;   // 0..63 = gate, 64..127 = up
    const int w_half      = tid & 1;    // 0 -> k+0..15, 1 -> k+16..31
    const bool is_up      = (w_row_local >= 64);
    const int feat_idx    = f0 + (w_row_local & 63);
    const int my_fmt      = is_up ? up_fmt : gate_fmt;

    const uint8_t* my_w_row = is_up
        ? (w_up   + (size_t) e * up_exp_bytes   + (size_t) feat_idx * up_row_bytes)
        : (w_gate + (size_t) e * gate_exp_bytes + (size_t) feat_idx * gate_row_bytes);

    float my_scale = 1.0f;
    if constexpr (FMT == STRATA_FMT_INT8_ROW || FMT < 0) {
        if (my_fmt == STRATA_FMT_INT8_ROW) {
            const __nv_bfloat16* sp = is_up
                ? (s_up   + (size_t) e * s_up_exp_stride   + feat_idx)
                : (s_gate + (size_t) e * s_gate_exp_stride + feat_idx);
            my_scale = __bfloat162float(*sp);
        }
    }

    // 4 n8 tiles for gate (32 features) + 4 n8 tiles for up (matching 32 features) = 32 FP32 regs!
    float acc_g[4][4] = {};
    float acc_u[4][4] = {};

    const int m_base   = wm * 16;
    const int n_g_base = wn * 32;
    const int n_u_base = 64 + wn * 32;

    for (int k0 = 0; k0 < H; k0 += MOE_BK) {
        // Load A tile [64, 32] (gathered on the fly from x[tok]) and dequantize B tile [128, 32].
        if (top_k_shift == 3) {
            load_a_tile_64x32<3>(x, s_assign, row0, nrows, k0, H, sA, tid);
        } else {
            const int r = tid >> 2;
            const int c8 = tid & 3;
            uint4 val = make_uint4(0u, 0u, 0u, 0u);
            if (r < nrows) {
                const int src_row = s_assign[r] / (1 << top_k_shift);
                val = *reinterpret_cast<const uint4*>(x + (size_t) src_row * H + k0 + 8 * c8);
            }
            *reinterpret_cast<uint4*>(&sA[r][8 * c8]) = val;
        }
        dequant_16_dispatch<FMT>(
            my_fmt, my_w_row, my_scale, k0 + 16 * w_half, s_grid_xxs, s_grid_s, &sB[w_row_local][16 * w_half]);
        __syncthreads();

        // Two k16 MMA sub-steps.
#pragma unroll
        for (int ks = 0; ks < 2; ++ks) {
            const int k_sub = ks * 16;
            uint32_t a0, a1, a2, a3;
            ldmatrix_x4(a0, a1, a2, a3, &sA[m_base + (lane & 15)][k_sub + ((lane >> 4) << 3)]);

            // Gate: 4 n8 tiles (loaded 2 at a time via ldmatrix_x4)
#pragma unroll
            for (int nt2 = 0; nt2 < 2; ++nt2) {
                const int n0 = n_g_base + nt2 * 16;
                uint32_t b00, b10, b01, b11;
                ldmatrix_x4(b00, b10, b01, b11,
                            &sB[n0 + ((lane >> 4) << 3) + (lane & 7)][k_sub + (((lane >> 3) & 1) << 3)]);
                mma_m16n8k16_f32_bf16(acc_g[2 * nt2 + 0][0], acc_g[2 * nt2 + 0][1],
                                      acc_g[2 * nt2 + 0][2], acc_g[2 * nt2 + 0][3],
                                      a0, a1, a2, a3, b00, b10,
                                      acc_g[2 * nt2 + 0][0], acc_g[2 * nt2 + 0][1],
                                      acc_g[2 * nt2 + 0][2], acc_g[2 * nt2 + 0][3]);
                mma_m16n8k16_f32_bf16(acc_g[2 * nt2 + 1][0], acc_g[2 * nt2 + 1][1],
                                      acc_g[2 * nt2 + 1][2], acc_g[2 * nt2 + 1][3],
                                      a0, a1, a2, a3, b01, b11,
                                      acc_g[2 * nt2 + 1][0], acc_g[2 * nt2 + 1][1],
                                      acc_g[2 * nt2 + 1][2], acc_g[2 * nt2 + 1][3]);
            }

            // Up: 4 n8 tiles (same A registers reused!)
#pragma unroll
            for (int nt2 = 0; nt2 < 2; ++nt2) {
                const int n0 = n_u_base + nt2 * 16;
                uint32_t b00, b10, b01, b11;
                ldmatrix_x4(b00, b10, b01, b11,
                            &sB[n0 + ((lane >> 4) << 3) + (lane & 7)][k_sub + (((lane >> 3) & 1) << 3)]);
                mma_m16n8k16_f32_bf16(acc_u[2 * nt2 + 0][0], acc_u[2 * nt2 + 0][1],
                                      acc_u[2 * nt2 + 0][2], acc_u[2 * nt2 + 0][3],
                                      a0, a1, a2, a3, b00, b10,
                                      acc_u[2 * nt2 + 0][0], acc_u[2 * nt2 + 0][1],
                                      acc_u[2 * nt2 + 0][2], acc_u[2 * nt2 + 0][3]);
                mma_m16n8k16_f32_bf16(acc_u[2 * nt2 + 1][0], acc_u[2 * nt2 + 1][1],
                                      acc_u[2 * nt2 + 1][2], acc_u[2 * nt2 + 1][3],
                                      a0, a1, a2, a3, b01, b11,
                                      acc_u[2 * nt2 + 1][0], acc_u[2 * nt2 + 1][1],
                                      acc_u[2 * nt2 + 1][2], acc_u[2 * nt2 + 1][3]);
            }
        }
        __syncthreads();
    }

    // In-register SwiGLU epilogue: matches F.silu(a_bf16) * b_bf16.
    const int r0 = m_base + gid;
    const int r1 = m_base + gid + 8;
    const auto silu_mul = [](float g_f, float u_f) -> __nv_bfloat16 {
        // Match PyTorch bf16 F.linear -> F.silu(a) * b precision closely.
        const float gb = __bfloat162float(__float2bfloat16_rn(g_f));
        const float ub = __bfloat162float(__float2bfloat16_rn(u_f));
        const float sig = 1.0f / (1.0f + expf(-gb));
        return __float2bfloat16_rn((gb * sig) * ub);
    };

#pragma unroll
    for (int nt = 0; nt < 4; ++nt) {
        const int col0 = f0 + wn * 32 + nt * 8 + 2 * tid4;
        if (r0 < nrows) {
            const size_t r_abs = (size_t) (row0 + r0);
            const __nv_bfloat162 h2(silu_mul(acc_g[nt][0], acc_u[nt][0]),
                                    silu_mul(acc_g[nt][1], acc_u[nt][1]));
            *reinterpret_cast<__nv_bfloat162*>(h_out + r_abs * I + col0) = h2;
            if (save_ab) {
                const __nv_bfloat162 g2 = __floats2bfloat162_rn(acc_g[nt][0], acc_g[nt][1]);
                const __nv_bfloat162 u2 = __floats2bfloat162_rn(acc_u[nt][0], acc_u[nt][1]);
                *reinterpret_cast<__nv_bfloat162*>(ab_out + r_abs * (2 * I) + col0)     = g2;
                *reinterpret_cast<__nv_bfloat162*>(ab_out + r_abs * (2 * I) + I + col0) = u2;
            }
        }
        if (r1 < nrows) {
            const size_t r_abs = (size_t) (row0 + r1);
            const __nv_bfloat162 h2(silu_mul(acc_g[nt][2], acc_u[nt][2]),
                                    silu_mul(acc_g[nt][3], acc_u[nt][3]));
            *reinterpret_cast<__nv_bfloat162*>(h_out + r_abs * I + col0) = h2;
            if (save_ab) {
                const __nv_bfloat162 g2 = __floats2bfloat162_rn(acc_g[nt][2], acc_g[nt][3]);
                const __nv_bfloat162 u2 = __floats2bfloat162_rn(acc_u[nt][2], acc_u[nt][3]);
                *reinterpret_cast<__nv_bfloat162*>(ab_out + r_abs * (2 * I) + col0)     = g2;
                *reinterpret_cast<__nv_bfloat162*>(ab_out + r_abs * (2 * I) + I + col0) = u2;
            }
        }
    }
}

// ------------------------------------------------------------------------------------------------------------------
// Kernel 2: Fused Down Grouped Forward GEMM + Routing-Weight Scatter / Deterministic Slot Store
//   Grid: (max_tiles, H / 128, 1), Block: 256 threads.
//   DET == 0: scales by w[assign] and atomicAdds directly into y_fp32[tok, col] (zero 96 MB intermediate!).
//   DET == 1: stores bf16(o) into slots_bf16[assign, col] for fixed-order k=0..7 reduction (K4 batch-invariant!).
// ------------------------------------------------------------------------------------------------------------------
template <int FMT, bool DET>
__global__ void __launch_bounds__(MOE_THREADS, 2)
moe_down_fwd_kernel(
    const __nv_bfloat16* __restrict__ h,
    const uint8_t* __restrict__ w_dn,
    const __nv_bfloat16* __restrict__ s_dn,
    size_t dn_row_bytes,
    size_t dn_exp_bytes,
    const float* __restrict__ w_route,
    const int32_t* __restrict__ sorted_assign,
    const int32_t* __restrict__ tile_map,
    __nv_bfloat16* __restrict__ slots_bf16,
    float* __restrict__ y_fp32,
    int H,
    int I,
    int top_k_shift) {

    const int ti = blockIdx.x;
    const int e  = tile_map[3 * ti + 0];
    if (e < 0) return;
    const int row0  = tile_map[3 * ti + 1];
    const int nrows = tile_map[3 * ti + 2];
    const int d0    = blockIdx.y * MOE_BN;   // 128 output dims per block

    alignas(16) __shared__ __nv_bfloat16 sA[MOE_BM][MOE_BK_STRIDE];
    alignas(16) __shared__ __nv_bfloat16 sB[MOE_BN][MOE_BK_STRIDE];
    __shared__ int32_t s_assign[MOE_BM];
    __shared__ float   s_w[DET ? 1 : MOE_BM];
    (void) s_w;
    __shared__ uint32_t s_grid_xxs[(FMT == STRATA_FMT_IQ3_XXS) ? 256 : 1];
    __shared__ uint32_t s_grid_s[(FMT == STRATA_FMT_IQ3_S) ? 512 : 1];

    const int tid     = threadIdx.x;
    const int warp_id = tid >> 5;
    const int lane    = tid & 31;
    const int wm      = warp_id >> 1;  // 0..3
    const int wn      = warp_id & 1;   // 0..1 -> 64 cols each (8 n8 tiles)
    const int gid     = lane >> 2;
    const int tid4    = lane & 3;

    if (tid < MOE_BM) {
        if (tid < nrows) {
            const int32_t a = sorted_assign[row0 + tid];
            s_assign[tid] = a;
            if constexpr (!DET) s_w[tid] = w_route[a];
        } else {
            s_assign[tid] = 0;
            if constexpr (!DET) s_w[tid] = 0.0f;
        }
    }
    if constexpr (FMT == STRATA_FMT_IQ3_XXS) stage_grid_lut<STRATA_FMT_IQ3_XXS, MOE_THREADS>(s_grid_xxs, tid);
    if constexpr (FMT == STRATA_FMT_IQ3_S)   stage_grid_lut<STRATA_FMT_IQ3_S, MOE_THREADS>(s_grid_s, tid);
    __syncthreads();

    const int w_row_local = tid >> 1;   // 0..127
    const int w_half      = tid & 1;    // 0..1
    const int out_idx     = d0 + w_row_local;
    const uint8_t* my_w_row = w_dn + (size_t) e * dn_exp_bytes + (size_t) out_idx * dn_row_bytes;

    float my_scale = 1.0f;
    if constexpr (FMT == STRATA_FMT_INT8_ROW) {
        my_scale = __bfloat162float(s_dn[(size_t) e * H + out_idx]);
    }

    float acc[8][4] = {};
    const int m_base = wm * 16;
    const int n_base = wn * 64;

    for (int k0 = 0; k0 < I; k0 += MOE_BK) {
        load_a_tile_64x32<-1>(h, s_assign, row0, nrows, k0, I, sA, tid);
        dequant_16_dispatch<FMT>(FMT, my_w_row, my_scale, k0 + 16 * w_half, s_grid_xxs, s_grid_s,
                                 &sB[w_row_local][16 * w_half]);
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
                ldmatrix_x4(b00, b10, b01, b11,
                            &sB[n0 + ((lane >> 4) << 3) + (lane & 7)][k_sub + (((lane >> 3) & 1) << 3)]);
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

    const int r0 = m_base + gid;
    const int r1 = m_base + gid + 8;

    if constexpr (DET) {
        const int32_t a0_idx = (r0 < nrows) ? s_assign[r0] : 0;
        const int32_t a1_idx = (r1 < nrows) ? s_assign[r1] : 0;
#pragma unroll
        for (int nt = 0; nt < 8; ++nt) {
            const int col0 = d0 + n_base + nt * 8 + 2 * tid4;
            if (r0 < nrows) {
                *reinterpret_cast<__nv_bfloat162*>(slots_bf16 + (size_t) a0_idx * H + col0) =
                    __floats2bfloat162_rn(acc[nt][0], acc[nt][1]);
            }
            if (r1 < nrows) {
                *reinterpret_cast<__nv_bfloat162*>(slots_bf16 + (size_t) a1_idx * H + col0) =
                    __floats2bfloat162_rn(acc[nt][2], acc[nt][3]);
            }
        }
    } else {
        const int tok0 = (r0 < nrows) ? (s_assign[r0] >> top_k_shift) : 0;
        const int tok1 = (r1 < nrows) ? (s_assign[r1] >> top_k_shift) : 0;
        const float w0 = (r0 < nrows) ? s_w[r0] : 0.0f;
        const float w1 = (r1 < nrows) ? s_w[r1] : 0.0f;
#pragma unroll
        for (int nt = 0; nt < 8; ++nt) {
            const int col0 = d0 + n_base + nt * 8 + 2 * tid4;
            if (r0 < nrows) {
                float* dst = y_fp32 + (size_t) tok0 * H + col0;
                // Round via bf16 before weighting to match reference F.linear(bf16).float() * w.
                atomicAdd(dst + 0, __bfloat162float(__float2bfloat16_rn(acc[nt][0])) * w0);
                atomicAdd(dst + 1, __bfloat162float(__float2bfloat16_rn(acc[nt][1])) * w0);
            }
            if (r1 < nrows) {
                float* dst = y_fp32 + (size_t) tok1 * H + col0;
                atomicAdd(dst + 0, __bfloat162float(__float2bfloat16_rn(acc[nt][2])) * w1);
                atomicAdd(dst + 1, __bfloat162float(__float2bfloat16_rn(acc[nt][3])) * w1);
            }
        }
    }
}

// Deterministic K4 reduction for down_fwd: strict k = 0..top_k-1 fp32 weighted sum -> bf16.
__global__ void __launch_bounds__(256)
reduce_weighted_slots_bf16_kernel(
    const __nv_bfloat16* __restrict__ slots_bf16,
    const float* __restrict__ w_route,
    __nv_bfloat16* __restrict__ y_out,
    int N,
    int H,
    int top_k) {

    const int tok = blockIdx.x;
    if (tok >= N) return;
    float ws[8];
    const float* wr = w_route + (size_t) tok * top_k;
#pragma unroll
    for (int k = 0; k < 8; ++k) ws[k] = (k < top_k) ? wr[k] : 0.0f;

    const size_t base_slot = (size_t) tok * top_k;
    for (int col = threadIdx.x; col < H; col += blockDim.x) {
        float acc = 0.0f;
        for (int k = 0; k < top_k; ++k) {
            acc += __bfloat162float(slots_bf16[(base_slot + k) * H + col]) * ws[k];
        }
        y_out[(size_t) tok * H + col] = __float2bfloat16_rn(acc);
    }
}

// ------------------------------------------------------------------------------------------------------------------
// Kernel 3: Grouped Down Backward GEMM: g_out [M, I] fp32 = dy[tok] @ W_dn[e]
//   W_dn[e] is stored [H, I] with GGUF blocks along I (the GEMM output dimension!).
//   Tile: BM=64 tokens, BN=128 output cols (along I), BK=32 contraction rows (along H).
//   Uses hardware ldmatrix.m8n8.x4.trans directly on sW[BK=32][BN=128+8]!
//   Grid: (max_tiles, I / 128, 1), Block: 256 threads.
// ------------------------------------------------------------------------------------------------------------------
template <int FMT>
__global__ void __launch_bounds__(MOE_THREADS, 2)
moe_down_bwd_kernel(
    const __nv_bfloat16* __restrict__ dy,
    const uint8_t* __restrict__ w_dn,
    const __nv_bfloat16* __restrict__ s_dn,
    size_t dn_row_bytes,
    size_t dn_exp_bytes,
    const int32_t* __restrict__ sorted_assign,
    const int32_t* __restrict__ tile_map,
    float* __restrict__ g_out,
    int H,
    int I,
    int top_k_shift) {

    const int ti = blockIdx.x;
    const int e  = tile_map[3 * ti + 0];
    if (e < 0) return;
    const int row0  = tile_map[3 * ti + 1];
    const int nrows = tile_map[3 * ti + 2];
    const int n_col0 = blockIdx.y * MOE_BN;   // 128 output features of I

    alignas(16) __shared__ __nv_bfloat16 sA[MOE_BM][MOE_BK_STRIDE];      // [64][40] = 5,120 B
    alignas(16) __shared__ __nv_bfloat16 sW[MOE_BK][MOE_BN_STRIDE];      // [32][136] = 8,704 B
    __shared__ int32_t s_assign[MOE_BM];
    __shared__ uint32_t s_grid_xxs[(FMT == STRATA_FMT_IQ3_XXS) ? 256 : 1];
    __shared__ uint32_t s_grid_s[(FMT == STRATA_FMT_IQ3_S) ? 512 : 1];

    const int tid     = threadIdx.x;
    const int warp_id = tid >> 5;
    const int lane    = tid & 31;
    const int wm      = warp_id >> 1;
    const int wn      = warp_id & 1;
    const int gid     = lane >> 2;
    const int tid4    = lane & 3;

    if (tid < MOE_BM) {
        s_assign[tid] = (tid < nrows) ? sorted_assign[row0 + tid] : 0;
    }
    if constexpr (FMT == STRATA_FMT_IQ3_XXS) stage_grid_lut<STRATA_FMT_IQ3_XXS, MOE_THREADS>(s_grid_xxs, tid);
    if constexpr (FMT == STRATA_FMT_IQ3_S)   stage_grid_lut<STRATA_FMT_IQ3_S, MOE_THREADS>(s_grid_s, tid);
    __syncthreads();

    // 256 threads / 32 rows of W = 8 threads per row -> each thread decodes 16 consecutive columns along I!
    const int wk_local = tid >> 3;        // 0..31 (row inside K-tile)
    const int wn_chunk = tid & 7;         // 0..7  -> 16*wn_chunk in [0, 16, ..., 112]
    const int col_start = n_col0 + 16 * wn_chunk;
    const uint8_t* w_exp_base = w_dn + (size_t) e * dn_exp_bytes;
    const __nv_bfloat16* s_exp_base = (FMT == STRATA_FMT_INT8_ROW) ? (s_dn + (size_t) e * H) : nullptr;

    float acc[8][4] = {};
    const int m_base = wm * 16;
    const int n_base = wn * 64;

    for (int k0 = 0; k0 < H; k0 += MOE_BK) {
        if (top_k_shift == 3) {
            load_a_tile_64x32<3>(dy, s_assign, row0, nrows, k0, H, sA, tid);
        } else {
            const int r = tid >> 2;
            const int c8 = tid & 3;
            uint4 val = make_uint4(0u, 0u, 0u, 0u);
            if (r < nrows) {
                const int src_row = s_assign[r] / (1 << top_k_shift);
                val = *reinterpret_cast<const uint4*>(dy + (size_t) src_row * H + k0 + 8 * c8);
            }
            *reinterpret_cast<uint4*>(&sA[r][8 * c8]) = val;
        }

        const int w_row_idx = k0 + wk_local;
        const uint8_t* my_w_row = w_exp_base + (size_t) w_row_idx * dn_row_bytes;
        const float my_scale = (FMT == STRATA_FMT_INT8_ROW) ? __bfloat162float(s_exp_base[w_row_idx]) : 1.0f;
        dequant_16_dispatch<FMT>(FMT, my_w_row, my_scale, col_start, s_grid_xxs, s_grid_s,
                                 &sW[wk_local][16 * wn_chunk]);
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
                ldmatrix_x4_trans(b00, b10, b01, b11,
                                  &sW[k_sub + (lane & 15)][n0 + ((lane >> 4) << 3)]);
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

    const int r0 = m_base + gid;
    const int r1 = m_base + gid + 8;
#pragma unroll
    for (int nt = 0; nt < 8; ++nt) {
        const int col0 = n_col0 + n_base + nt * 8 + 2 * tid4;
        if (r0 < nrows) {
            float* dst = g_out + (size_t) (row0 + r0) * I + col0;
            dst[0] = acc[nt][0];
            dst[1] = acc[nt][1];
        }
        if (r1 < nrows) {
            float* dst = g_out + (size_t) (row0 + r1) * I + col0;
            dst[0] = acc[nt][2];
            dst[1] = acc[nt][3];
        }
    }
}

// ------------------------------------------------------------------------------------------------------------------
// Kernel 4: Fused SwiGLU Backward + Routing Weight Gradient dw = <h_p, g_p>
//   Uses the algebraic identity: dw_p = <o_p, dy_t> = <h_p W_dn^T, dy_t> = <h_p, dy_t W_dn> = <h_p, g_p>!
//   Eliminates storing or recomputing the 96 MB o_p tensor!
//   Grid: M blocks (1 block per assignment row p), Block: 256 threads (each thread handles I / 256 = 2 elems).
// ------------------------------------------------------------------------------------------------------------------
__global__ void __launch_bounds__(256)
moe_swiglu_bwd_dw_kernel(
    const __nv_bfloat16* __restrict__ ab,
    const float* __restrict__ g,
    const float* __restrict__ w_route,
    const int32_t* __restrict__ sorted_assign,
    __nv_bfloat16* __restrict__ dgu,
    float* __restrict__ dw_out,
    int M,
    int I) {

    const int p = blockIdx.x;
    if (p >= M) return;

    const int32_t assign = sorted_assign[p];
    const float wp = w_route[assign];
    const __nv_bfloat16* a_row = ab + (size_t) p * (2 * I);
    const __nv_bfloat16* b_row = a_row + I;
    const float* g_row         = g + (size_t) p * I;
    __nv_bfloat16* da_row      = dgu + (size_t) p * (2 * I);
    __nv_bfloat16* db_row      = da_row + I;

    float partial_dw = 0.0f;
    for (int j = threadIdx.x; j < I; j += blockDim.x) {
        const float a  = __bfloat162float(a_row[j]);
        const float b  = __bfloat162float(b_row[j]);
        const float gv = g_row[j];

        const float sig    = 1.0f / (1.0f + expf(-a));
        const float silu_a = a * sig;
        // Match the bf16 h_p that entered down_fwd!
        const float h_val  = __bfloat162float(__float2bfloat16_rn(silu_a * b));
        partial_dw += h_val * gv;

        const float dh = wp * gv;
        const float db = dh * silu_a;
        const float da = dh * b * sig * (1.0f + a * (1.0f - sig));
        da_row[j] = __float2bfloat16_rn(da);
        db_row[j] = __float2bfloat16_rn(db);
    }

    // Deterministic fixed-order warp + block reduction for dw[assign].
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        partial_dw += __shfl_xor_sync(0xffffffffu, partial_dw, off);
    }
    __shared__ float s_part[8];
    if ((threadIdx.x & 31) == 0) s_part[threadIdx.x >> 5] = partial_dw;
    __syncthreads();
    if (threadIdx.x == 0) {
        float sum = 0.0f;
#pragma unroll
        for (int w = 0; w < 8; ++w) sum += s_part[w];
        dw_out[assign] = sum;
    }
}

// ------------------------------------------------------------------------------------------------------------------
// Kernel 5: Grouped Gate + Up Backward GEMM: dx[tok] += dgu[p] @ W_gu[e]
//   Contraction K = 2*I (0..I-1 = W_gate[e], I..2*I-1 = W_up[e]), output N = H (blocks along H!).
//   Grid: (max_tiles, H / 128, 1), Block: 256 threads.
//   DET == 0: atomicAdd fp32 into dx_fp32[tok, col].
//   DET == 1: writes fp32 into dx_slots_fp32[assign, col] for fixed-order k=0..7 reduction.
// ------------------------------------------------------------------------------------------------------------------
template <int FMT, bool DET>
__global__ void __launch_bounds__(MOE_THREADS, 2)
moe_gu_bwd_kernel(
    const __nv_bfloat16* __restrict__ dgu,
    const uint8_t* __restrict__ w_gate,
    const uint8_t* __restrict__ w_up,
    const __nv_bfloat16* __restrict__ s_gate,
    const __nv_bfloat16* __restrict__ s_up,
    int gate_fmt,
    int up_fmt,
    size_t gate_row_bytes,
    size_t up_row_bytes,
    size_t gate_exp_bytes,
    size_t up_exp_bytes,
    size_t s_gate_exp_stride,
    size_t s_up_exp_stride,
    const int32_t* __restrict__ sorted_assign,
    const int32_t* __restrict__ tile_map,
    float* __restrict__ dx_slots_fp32,
    float* __restrict__ dx_fp32,
    int H,
    int I,
    int top_k_shift) {

    const int ti = blockIdx.x;
    const int e  = tile_map[3 * ti + 0];
    if (e < 0) return;
    const int row0   = tile_map[3 * ti + 1];
    const int nrows  = tile_map[3 * ti + 2];
    const int n_col0 = blockIdx.y * MOE_BN;   // 128 output hidden dims

    alignas(16) __shared__ __nv_bfloat16 sA[MOE_BM][MOE_BK_STRIDE];
    alignas(16) __shared__ __nv_bfloat16 sW[MOE_BK][MOE_BN_STRIDE];
    __shared__ int32_t s_assign[MOE_BM];
    __shared__ uint32_t s_grid_xxs[(FMT == STRATA_FMT_IQ3_XXS || FMT < 0) ? 256 : 1];
    __shared__ uint32_t s_grid_s[(FMT == STRATA_FMT_IQ3_S || FMT < 0) ? 512 : 1];

    const int tid     = threadIdx.x;
    const int warp_id = tid >> 5;
    const int lane    = tid & 31;
    const int wm      = warp_id >> 1;
    const int wn      = warp_id & 1;
    const int gid     = lane >> 2;
    const int tid4    = lane & 3;

    if (tid < MOE_BM) {
        s_assign[tid] = (tid < nrows) ? sorted_assign[row0 + tid] : 0;
    }
    if constexpr (FMT == STRATA_FMT_IQ3_XXS || FMT < 0) {
        if (FMT == STRATA_FMT_IQ3_XXS || gate_fmt == STRATA_FMT_IQ3_XXS || up_fmt == STRATA_FMT_IQ3_XXS) {
            stage_grid_lut<STRATA_FMT_IQ3_XXS, MOE_THREADS>(s_grid_xxs, tid);
        }
    }
    if constexpr (FMT == STRATA_FMT_IQ3_S || FMT < 0) {
        if (FMT == STRATA_FMT_IQ3_S || gate_fmt == STRATA_FMT_IQ3_S || up_fmt == STRATA_FMT_IQ3_S) {
            stage_grid_lut<STRATA_FMT_IQ3_S, MOE_THREADS>(s_grid_s, tid);
        }
    }
    __syncthreads();

    const int wk_local  = tid >> 3;           // 0..31
    const int wn_chunk  = tid & 7;            // 0..7
    const int col_start = n_col0 + 16 * wn_chunk;

    const uint8_t* wg_base = w_gate + (size_t) e * gate_exp_bytes;
    const uint8_t* wu_base = w_up   + (size_t) e * up_exp_bytes;
    const __nv_bfloat16* sg_base = (gate_fmt == STRATA_FMT_INT8_ROW) ? (s_gate + (size_t) e * s_gate_exp_stride) : nullptr;
    const __nv_bfloat16* su_base = (up_fmt == STRATA_FMT_INT8_ROW)   ? (s_up   + (size_t) e * s_up_exp_stride)   : nullptr;
    (void) sg_base; (void) su_base;

    float acc[8][4] = {};
    const int m_base = wm * 16;
    const int n_base = wn * 64;
    const int K_tot  = 2 * I;

    for (int k0 = 0; k0 < K_tot; k0 += MOE_BK) {
        load_a_tile_64x32<-1>(dgu, s_assign, row0, nrows, k0, K_tot, sA, tid);

        const bool is_up = (k0 >= I);
        const int local_row = (is_up ? (k0 - I) : k0) + wk_local;
        const int cur_fmt   = is_up ? up_fmt : gate_fmt;
        const uint8_t* my_w_row = is_up
            ? (wu_base + (size_t) local_row * up_row_bytes)
            : (wg_base + (size_t) local_row * gate_row_bytes);
        float my_scale = 1.0f;
        if constexpr (FMT == STRATA_FMT_INT8_ROW || FMT < 0) {
            if (cur_fmt == STRATA_FMT_INT8_ROW) {
                my_scale = __bfloat162float(is_up ? su_base[local_row] : sg_base[local_row]);
            }
        }
        dequant_16_dispatch<FMT>(cur_fmt, my_w_row, my_scale, col_start, s_grid_xxs, s_grid_s,
                                 &sW[wk_local][16 * wn_chunk]);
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
                ldmatrix_x4_trans(b00, b10, b01, b11,
                                  &sW[k_sub + (lane & 15)][n0 + ((lane >> 4) << 3)]);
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

    const int r0 = m_base + gid;
    const int r1 = m_base + gid + 8;
    if constexpr (DET) {
        const int32_t a0_idx = (r0 < nrows) ? s_assign[r0] : 0;
        const int32_t a1_idx = (r1 < nrows) ? s_assign[r1] : 0;
#pragma unroll
        for (int nt = 0; nt < 8; ++nt) {
            const int col0 = n_col0 + n_base + nt * 8 + 2 * tid4;
            if (r0 < nrows) {
                float* dst = dx_slots_fp32 + (size_t) a0_idx * H + col0;
                dst[0] = acc[nt][0];
                dst[1] = acc[nt][1];
            }
            if (r1 < nrows) {
                float* dst = dx_slots_fp32 + (size_t) a1_idx * H + col0;
                dst[0] = acc[nt][2];
                dst[1] = acc[nt][3];
            }
        }
    } else {
        const int tok0 = (r0 < nrows) ? (s_assign[r0] >> top_k_shift) : 0;
        const int tok1 = (r1 < nrows) ? (s_assign[r1] >> top_k_shift) : 0;
#pragma unroll
        for (int nt = 0; nt < 8; ++nt) {
            const int col0 = n_col0 + n_base + nt * 8 + 2 * tid4;
            if (r0 < nrows) {
                float* dst = dx_fp32 + (size_t) tok0 * H + col0;
                atomicAdd(dst + 0, acc[nt][0]);
                atomicAdd(dst + 1, acc[nt][1]);
            }
            if (r1 < nrows) {
                float* dst = dx_fp32 + (size_t) tok1 * H + col0;
                atomicAdd(dst + 0, acc[nt][2]);
                atomicAdd(dst + 1, acc[nt][3]);
            }
        }
    }
}

__global__ void __launch_bounds__(256)
reduce_slots_fp32_to_bf16_kernel(
    const float* __restrict__ slots_fp32,
    __nv_bfloat16* __restrict__ out_bf16,
    int N,
    int H,
    int top_k) {

    const int tok = blockIdx.x;
    if (tok >= N) return;
    const size_t base_slot = (size_t) tok * top_k;
    for (int col = threadIdx.x; col < H; col += blockDim.x) {
        float acc = 0.0f;
        for (int k = 0; k < top_k; ++k) {
            acc += slots_fp32[(base_slot + k) * H + col];
        }
        out_bf16[(size_t) tok * H + col] = __float2bfloat16_rn(acc);
    }
}

__global__ void __launch_bounds__(256)
f32_to_bf16_kernel(const float* __restrict__ src, __nv_bfloat16* __restrict__ dst, int64_t n) {
    const int64_t i = ((int64_t) blockIdx.x * blockDim.x + threadIdx.x) * 4;
    if (i + 3 < n) {
        const float4 v = *reinterpret_cast<const float4*>(src + i);
        __nv_bfloat162 b0 = __floats2bfloat162_rn(v.x, v.y);
        __nv_bfloat162 b1 = __floats2bfloat162_rn(v.z, v.w);
        uint2 u;
        u.x = *reinterpret_cast<const uint32_t*>(&b0);
        u.y = *reinterpret_cast<const uint32_t*>(&b1);
        *reinterpret_cast<uint2*>(dst + i) = u;
    } else {
        for (int64_t j = i; j < n && j < i + 4; ++j) {
            dst[j] = __float2bfloat16_rn(src[j]);
        }
    }
}

int top_k_to_shift(int top_k) {
    int s = 0;
    while ((1 << s) < top_k && s < 16) ++s;
    return ((1 << s) == top_k) ? s : -1;
}

}  // namespace
}  // namespace strata::train

extern "C" {

STRATA_TRAIN_API int strata_moe_gu_swiglu_fwd(
    const void* x_bf16,
    const void* w_gate,
    const void* w_up,
    const void* s_gate_bf16,
    const void* s_up_bf16,
    int gate_fmt,
    int up_fmt,
    const int32_t* sorted_assign,
    const int32_t* tile_map,
    void* h_out_bf16,
    void* ab_out_bf16,
    int save_ab,
    int N,
    int H,
    int I,
    int E,
    int top_k,
    int max_tiles,
    int device_index,
    void* stream) {

    using namespace strata::train;
    (void) E;
    if (H % 256 != 0 || I % 64 != 0) {
        set_last_error_msg("strata_moe_gu_swiglu_fwd requires H % 256 == 0 and I % 64 == 0");
        return -1;
    }
    const int tk_shift = top_k_to_shift(top_k);
    if (tk_shift < 0) {
        set_last_error_msg("strata_moe_gu_swiglu_fwd requires power-of-two top_k");
        return -1;
    }
    int rc = ensure_device(device_index);
    if (rc != 0) return rc;
    if (N <= 0 || max_tiles <= 0) return 0;

    const size_t g_rb = weight_row_bytes(gate_fmt, H);
    const size_t u_rb = weight_row_bytes(up_fmt, H);
    const bool packed = (w_up == nullptr);
    const uint8_t* wg_ptr = static_cast<const uint8_t*>(w_gate);
    const uint8_t* wu_ptr = packed ? (wg_ptr + (size_t) I * g_rb) : static_cast<const uint8_t*>(w_up);
    const size_t g_eb = packed ? ((size_t) (2 * I) * g_rb) : ((size_t) I * g_rb);
    const size_t u_eb = packed ? ((size_t) (2 * I) * u_rb) : ((size_t) I * u_rb);

    const __nv_bfloat16* sg_ptr = static_cast<const __nv_bfloat16*>(s_gate_bf16);
    const __nv_bfloat16* su_ptr = (s_up_bf16 == nullptr && sg_ptr != nullptr)
        ? (sg_ptr + I) : static_cast<const __nv_bfloat16*>(s_up_bf16);
    const size_t sg_es = (s_up_bf16 == nullptr) ? (size_t) (2 * I) : (size_t) I;
    const size_t su_es = sg_es;

    const dim3 grid(max_tiles, I / 64, 1);
    cudaStream_t s = static_cast<cudaStream_t>(stream);
    const int static_fmt = (gate_fmt == up_fmt) ? gate_fmt : -1;

#define LAUNCH_GU_FWD(F) \
    moe_gu_swiglu_fwd_kernel<F><<<grid, MOE_THREADS, 0, s>>>( \
        static_cast<const __nv_bfloat16*>(x_bf16), wg_ptr, wu_ptr, sg_ptr, su_ptr, \
        gate_fmt, up_fmt, g_rb, u_rb, g_eb, u_eb, sg_es, su_es, \
        sorted_assign, tile_map, static_cast<__nv_bfloat16*>(h_out_bf16), \
        static_cast<__nv_bfloat16*>(ab_out_bf16), save_ab, H, I, tk_shift)

    switch (static_fmt) {
        case STRATA_FMT_INT8_ROW: LAUNCH_GU_FWD(STRATA_FMT_INT8_ROW); break;
        case STRATA_FMT_Q8_0:     LAUNCH_GU_FWD(STRATA_FMT_Q8_0); break;
        case STRATA_FMT_Q6_K:     LAUNCH_GU_FWD(STRATA_FMT_Q6_K); break;
        case STRATA_FMT_IQ3_XXS:  LAUNCH_GU_FWD(STRATA_FMT_IQ3_XXS); break;
        case STRATA_FMT_IQ3_S:    LAUNCH_GU_FWD(STRATA_FMT_IQ3_S); break;
        case STRATA_FMT_IQ2_XXS:  LAUNCH_GU_FWD(STRATA_FMT_IQ2_XXS); break;
        case STRATA_FMT_IQ2_XS:   LAUNCH_GU_FWD(STRATA_FMT_IQ2_XS); break;
        case STRATA_FMT_IQ2_S:    LAUNCH_GU_FWD(STRATA_FMT_IQ2_S); break;
        case STRATA_FMT_IQ1_M:    LAUNCH_GU_FWD(STRATA_FMT_IQ1_M); break;
        case STRATA_FMT_Q4_K:     LAUNCH_GU_FWD(STRATA_FMT_Q4_K); break;
        case STRATA_FMT_BF16:     LAUNCH_GU_FWD(STRATA_FMT_BF16); break;
        default:                  LAUNCH_GU_FWD(-1); break;
    }
#undef LAUNCH_GU_FWD
    return check_cuda("moe_gu_swiglu_fwd_kernel");
}

STRATA_TRAIN_API int strata_moe_down_fwd(
    const void* h_bf16,
    const void* w_dn,
    const void* s_dn_bf16,
    int dn_fmt,
    const float* w_route,
    const int32_t* sorted_assign,
    const int32_t* tile_map,
    void* slots_scratch_bf16,
    float* y_fp32_scratch,
    void* y_out_bf16,
    int deterministic,
    int N,
    int H,
    int I,
    int E,
    int top_k,
    int max_tiles,
    int device_index,
    void* stream) {

    using namespace strata::train;
    (void) E;
    if (H % 128 != 0 || I % 256 != 0) {
        set_last_error_msg("strata_moe_down_fwd requires H % 128 == 0 and I % 256 == 0");
        return -1;
    }
    const int tk_shift = top_k_to_shift(top_k);
    if (tk_shift < 0) {
        set_last_error_msg("strata_moe_down_fwd requires power-of-two top_k");
        return -1;
    }
    int rc = ensure_device(device_index);
    if (rc != 0) return rc;
    if (N <= 0 || max_tiles <= 0) return 0;

    cudaStream_t s = static_cast<cudaStream_t>(stream);
    const size_t rb = weight_row_bytes(dn_fmt, I);
    const size_t eb = (size_t) H * rb;
    const dim3 grid(max_tiles, H / MOE_BN, 1);

    if (!deterministic) {
        cudaError_t e = cudaMemsetAsync(y_fp32_scratch, 0, (size_t) N * H * sizeof(float), s);
        if (e != cudaSuccess) {
            set_last_error("cudaMemsetAsync(y_fp32)", e);
            return (int) e;
        }
    }

#define LAUNCH_DN_FWD(F, D) \
    moe_down_fwd_kernel<F, D><<<grid, MOE_THREADS, 0, s>>>( \
        static_cast<const __nv_bfloat16*>(h_bf16), static_cast<const uint8_t*>(w_dn), \
        static_cast<const __nv_bfloat16*>(s_dn_bf16), rb, eb, w_route, sorted_assign, tile_map, \
        static_cast<__nv_bfloat16*>(slots_scratch_bf16), y_fp32_scratch, H, I, tk_shift)

    if (deterministic) {
        switch (dn_fmt) {
            case STRATA_FMT_INT8_ROW: LAUNCH_DN_FWD(STRATA_FMT_INT8_ROW, true); break;
            case STRATA_FMT_Q8_0:     LAUNCH_DN_FWD(STRATA_FMT_Q8_0, true); break;
            case STRATA_FMT_Q6_K:     LAUNCH_DN_FWD(STRATA_FMT_Q6_K, true); break;
            case STRATA_FMT_IQ3_XXS:  LAUNCH_DN_FWD(STRATA_FMT_IQ3_XXS, true); break;
            case STRATA_FMT_IQ3_S:    LAUNCH_DN_FWD(STRATA_FMT_IQ3_S, true); break;
            case STRATA_FMT_IQ2_XXS:  LAUNCH_DN_FWD(STRATA_FMT_IQ2_XXS, true); break;
            case STRATA_FMT_IQ2_XS:   LAUNCH_DN_FWD(STRATA_FMT_IQ2_XS, true); break;
            case STRATA_FMT_IQ2_S:    LAUNCH_DN_FWD(STRATA_FMT_IQ2_S, true); break;
            case STRATA_FMT_IQ1_M:    LAUNCH_DN_FWD(STRATA_FMT_IQ1_M, true); break;
            case STRATA_FMT_Q4_K:     LAUNCH_DN_FWD(STRATA_FMT_Q4_K, true); break;
            case STRATA_FMT_BF16:     LAUNCH_DN_FWD(STRATA_FMT_BF16, true); break;
            default: set_last_error_msg("unsupported dn_fmt"); return -1;
        }
        rc = check_cuda("moe_down_fwd_kernel(det)");
        if (rc != 0) return rc;
        reduce_weighted_slots_bf16_kernel<<<N, 256, 0, s>>>(
            static_cast<const __nv_bfloat16*>(slots_scratch_bf16), w_route,
            static_cast<__nv_bfloat16*>(y_out_bf16), N, H, top_k);
        return check_cuda("reduce_weighted_slots_bf16_kernel");
    } else {
        switch (dn_fmt) {
            case STRATA_FMT_INT8_ROW: LAUNCH_DN_FWD(STRATA_FMT_INT8_ROW, false); break;
            case STRATA_FMT_Q8_0:     LAUNCH_DN_FWD(STRATA_FMT_Q8_0, false); break;
            case STRATA_FMT_Q6_K:     LAUNCH_DN_FWD(STRATA_FMT_Q6_K, false); break;
            case STRATA_FMT_IQ3_XXS:  LAUNCH_DN_FWD(STRATA_FMT_IQ3_XXS, false); break;
            case STRATA_FMT_IQ3_S:    LAUNCH_DN_FWD(STRATA_FMT_IQ3_S, false); break;
            case STRATA_FMT_IQ2_XXS:  LAUNCH_DN_FWD(STRATA_FMT_IQ2_XXS, false); break;
            case STRATA_FMT_IQ2_XS:   LAUNCH_DN_FWD(STRATA_FMT_IQ2_XS, false); break;
            case STRATA_FMT_IQ2_S:    LAUNCH_DN_FWD(STRATA_FMT_IQ2_S, false); break;
            case STRATA_FMT_IQ1_M:    LAUNCH_DN_FWD(STRATA_FMT_IQ1_M, false); break;
            case STRATA_FMT_Q4_K:     LAUNCH_DN_FWD(STRATA_FMT_Q4_K, false); break;
            case STRATA_FMT_BF16:     LAUNCH_DN_FWD(STRATA_FMT_BF16, false); break;
            default: set_last_error_msg("unsupported dn_fmt"); return -1;
        }
        rc = check_cuda("moe_down_fwd_kernel");
        if (rc != 0) return rc;
        const int64_t numel = (int64_t) N * H;
        const int blocks = (int) ((numel + 1023) / 1024);
        f32_to_bf16_kernel<<<blocks, 256, 0, s>>>(y_fp32_scratch, static_cast<__nv_bfloat16*>(y_out_bf16), numel);
        return check_cuda("f32_to_bf16_kernel");
    }
#undef LAUNCH_DN_FWD
}

STRATA_TRAIN_API int strata_moe_down_bwd(
    const void* dy_bf16,
    const void* w_dn,
    const void* s_dn_bf16,
    int dn_fmt,
    const int32_t* sorted_assign,
    const int32_t* tile_map,
    float* g_out_fp32,
    int N,
    int H,
    int I,
    int E,
    int top_k,
    int max_tiles,
    int device_index,
    void* stream) {

    using namespace strata::train;
    (void) E;
    if (H % 32 != 0 || I % 256 != 0) {
        set_last_error_msg("strata_moe_down_bwd requires H % 32 == 0 and I % 256 == 0");
        return -1;
    }
    const int tk_shift = top_k_to_shift(top_k);
    if (tk_shift < 0) {
        set_last_error_msg("strata_moe_down_bwd requires power-of-two top_k");
        return -1;
    }
    int rc = ensure_device(device_index);
    if (rc != 0) return rc;
    if (N <= 0 || max_tiles <= 0) return 0;

    cudaStream_t s = static_cast<cudaStream_t>(stream);
    const size_t rb = weight_row_bytes(dn_fmt, I);
    const size_t eb = (size_t) H * rb;
    const dim3 grid(max_tiles, I / MOE_BN, 1);

#define LAUNCH_DN_BWD(F) \
    moe_down_bwd_kernel<F><<<grid, MOE_THREADS, 0, s>>>( \
        static_cast<const __nv_bfloat16*>(dy_bf16), static_cast<const uint8_t*>(w_dn), \
        static_cast<const __nv_bfloat16*>(s_dn_bf16), rb, eb, sorted_assign, tile_map, \
        g_out_fp32, H, I, tk_shift)

    switch (dn_fmt) {
        case STRATA_FMT_INT8_ROW: LAUNCH_DN_BWD(STRATA_FMT_INT8_ROW); break;
        case STRATA_FMT_Q8_0:     LAUNCH_DN_BWD(STRATA_FMT_Q8_0); break;
        case STRATA_FMT_Q6_K:     LAUNCH_DN_BWD(STRATA_FMT_Q6_K); break;
        case STRATA_FMT_IQ3_XXS:  LAUNCH_DN_BWD(STRATA_FMT_IQ3_XXS); break;
        case STRATA_FMT_IQ3_S:    LAUNCH_DN_BWD(STRATA_FMT_IQ3_S); break;
        case STRATA_FMT_IQ2_XXS:  LAUNCH_DN_BWD(STRATA_FMT_IQ2_XXS); break;
        case STRATA_FMT_IQ2_XS:   LAUNCH_DN_BWD(STRATA_FMT_IQ2_XS); break;
        case STRATA_FMT_IQ2_S:    LAUNCH_DN_BWD(STRATA_FMT_IQ2_S); break;
        case STRATA_FMT_IQ1_M:    LAUNCH_DN_BWD(STRATA_FMT_IQ1_M); break;
        case STRATA_FMT_Q4_K:     LAUNCH_DN_BWD(STRATA_FMT_Q4_K); break;
        case STRATA_FMT_BF16:     LAUNCH_DN_BWD(STRATA_FMT_BF16); break;
        default: set_last_error_msg("unsupported dn_fmt"); return -1;
    }
#undef LAUNCH_DN_BWD
    return check_cuda("moe_down_bwd_kernel");
}

STRATA_TRAIN_API int strata_moe_swiglu_bwd_dw(
    const void* ab_bf16,
    const float* g_fp32,
    const float* w_route,
    const int32_t* sorted_assign,
    void* dgu_out_bf16,
    float* dw_out_fp32,
    int N,
    int I,
    int top_k,
    int device_index,
    void* stream) {

    using namespace strata::train;
    int rc = ensure_device(device_index);
    if (rc != 0) return rc;
    const int M = N * top_k;
    if (M <= 0) return 0;

    cudaStream_t s = static_cast<cudaStream_t>(stream);
    moe_swiglu_bwd_dw_kernel<<<M, 256, 0, s>>>(
        static_cast<const __nv_bfloat16*>(ab_bf16), g_fp32, w_route, sorted_assign,
        static_cast<__nv_bfloat16*>(dgu_out_bf16), dw_out_fp32, M, I);
    return check_cuda("moe_swiglu_bwd_dw_kernel");
}

STRATA_TRAIN_API int strata_moe_gu_bwd(
    const void* dgu_bf16,
    const void* w_gate,
    const void* w_up,
    const void* s_gate_bf16,
    const void* s_up_bf16,
    int gate_fmt,
    int up_fmt,
    const int32_t* sorted_assign,
    const int32_t* tile_map,
    float* dx_slots_scratch_fp32,
    float* dx_fp32_scratch,
    void* dx_out_bf16,
    int deterministic,
    int N,
    int H,
    int I,
    int E,
    int top_k,
    int max_tiles,
    int device_index,
    void* stream) {

    using namespace strata::train;
    (void) E;
    if (H % 256 != 0 || I % 32 != 0) {
        set_last_error_msg("strata_moe_gu_bwd requires H % 256 == 0 and I % 32 == 0");
        return -1;
    }
    const int tk_shift = top_k_to_shift(top_k);
    if (tk_shift < 0) {
        set_last_error_msg("strata_moe_gu_bwd requires power-of-two top_k");
        return -1;
    }
    int rc = ensure_device(device_index);
    if (rc != 0) return rc;
    if (N <= 0 || max_tiles <= 0) return 0;

    cudaStream_t s = static_cast<cudaStream_t>(stream);
    const size_t g_rb = weight_row_bytes(gate_fmt, H);
    const size_t u_rb = weight_row_bytes(up_fmt, H);
    const bool packed = (w_up == nullptr);
    const uint8_t* wg_ptr = static_cast<const uint8_t*>(w_gate);
    const uint8_t* wu_ptr = packed ? (wg_ptr + (size_t) I * g_rb) : static_cast<const uint8_t*>(w_up);
    const size_t g_eb = packed ? ((size_t) (2 * I) * g_rb) : ((size_t) I * g_rb);
    const size_t u_eb = packed ? ((size_t) (2 * I) * u_rb) : ((size_t) I * u_rb);

    const __nv_bfloat16* sg_ptr = static_cast<const __nv_bfloat16*>(s_gate_bf16);
    const __nv_bfloat16* su_ptr = (s_up_bf16 == nullptr && sg_ptr != nullptr)
        ? (sg_ptr + I) : static_cast<const __nv_bfloat16*>(s_up_bf16);
    const size_t sg_es = (s_up_bf16 == nullptr) ? (size_t) (2 * I) : (size_t) I;
    const size_t su_es = sg_es;

    if (!deterministic) {
        cudaError_t e = cudaMemsetAsync(dx_fp32_scratch, 0, (size_t) N * H * sizeof(float), s);
        if (e != cudaSuccess) {
            set_last_error("cudaMemsetAsync(dx_fp32)", e);
            return (int) e;
        }
    }

    const dim3 grid(max_tiles, H / MOE_BN, 1);
    const int static_fmt = (gate_fmt == up_fmt) ? gate_fmt : -1;

#define LAUNCH_GU_BWD(F, D) \
    moe_gu_bwd_kernel<F, D><<<grid, MOE_THREADS, 0, s>>>( \
        static_cast<const __nv_bfloat16*>(dgu_bf16), wg_ptr, wu_ptr, sg_ptr, su_ptr, \
        gate_fmt, up_fmt, g_rb, u_rb, g_eb, u_eb, sg_es, su_es, \
        sorted_assign, tile_map, dx_slots_scratch_fp32, dx_fp32_scratch, H, I, tk_shift)

    if (deterministic) {
        switch (static_fmt) {
            case STRATA_FMT_INT8_ROW: LAUNCH_GU_BWD(STRATA_FMT_INT8_ROW, true); break;
            case STRATA_FMT_Q8_0:     LAUNCH_GU_BWD(STRATA_FMT_Q8_0, true); break;
            case STRATA_FMT_Q6_K:     LAUNCH_GU_BWD(STRATA_FMT_Q6_K, true); break;
            case STRATA_FMT_IQ3_XXS:  LAUNCH_GU_BWD(STRATA_FMT_IQ3_XXS, true); break;
            case STRATA_FMT_IQ3_S:    LAUNCH_GU_BWD(STRATA_FMT_IQ3_S, true); break;
            case STRATA_FMT_IQ2_XXS:  LAUNCH_GU_BWD(STRATA_FMT_IQ2_XXS, true); break;
            case STRATA_FMT_IQ2_XS:   LAUNCH_GU_BWD(STRATA_FMT_IQ2_XS, true); break;
            case STRATA_FMT_IQ2_S:    LAUNCH_GU_BWD(STRATA_FMT_IQ2_S, true); break;
            case STRATA_FMT_IQ1_M:    LAUNCH_GU_BWD(STRATA_FMT_IQ1_M, true); break;
            case STRATA_FMT_Q4_K:     LAUNCH_GU_BWD(STRATA_FMT_Q4_K, true); break;
            case STRATA_FMT_BF16:     LAUNCH_GU_BWD(STRATA_FMT_BF16, true); break;
            default:                  LAUNCH_GU_BWD(-1, true); break;
        }
        rc = check_cuda("moe_gu_bwd_kernel(det)");
        if (rc != 0) return rc;
        reduce_slots_fp32_to_bf16_kernel<<<N, 256, 0, s>>>(
            dx_slots_scratch_fp32, static_cast<__nv_bfloat16*>(dx_out_bf16), N, H, top_k);
        return check_cuda("reduce_slots_fp32_to_bf16_kernel");
    } else {
        switch (static_fmt) {
            case STRATA_FMT_INT8_ROW: LAUNCH_GU_BWD(STRATA_FMT_INT8_ROW, false); break;
            case STRATA_FMT_Q8_0:     LAUNCH_GU_BWD(STRATA_FMT_Q8_0, false); break;
            case STRATA_FMT_Q6_K:     LAUNCH_GU_BWD(STRATA_FMT_Q6_K, false); break;
            case STRATA_FMT_IQ3_XXS:  LAUNCH_GU_BWD(STRATA_FMT_IQ3_XXS, false); break;
            case STRATA_FMT_IQ3_S:    LAUNCH_GU_BWD(STRATA_FMT_IQ3_S, false); break;
            case STRATA_FMT_IQ2_XXS:  LAUNCH_GU_BWD(STRATA_FMT_IQ2_XXS, false); break;
            case STRATA_FMT_IQ2_XS:   LAUNCH_GU_BWD(STRATA_FMT_IQ2_XS, false); break;
            case STRATA_FMT_IQ2_S:    LAUNCH_GU_BWD(STRATA_FMT_IQ2_S, false); break;
            case STRATA_FMT_IQ1_M:    LAUNCH_GU_BWD(STRATA_FMT_IQ1_M, false); break;
            case STRATA_FMT_Q4_K:     LAUNCH_GU_BWD(STRATA_FMT_Q4_K, false); break;
            case STRATA_FMT_BF16:     LAUNCH_GU_BWD(STRATA_FMT_BF16, false); break;
            default:                  LAUNCH_GU_BWD(-1, false); break;
        }
        rc = check_cuda("moe_gu_bwd_kernel");
        if (rc != 0) return rc;
        const int64_t numel = (int64_t) N * H;
        const int blocks = (int) ((numel + 1023) / 1024);
        f32_to_bf16_kernel<<<blocks, 256, 0, s>>>(dx_fp32_scratch, static_cast<__nv_bfloat16*>(dx_out_bf16), numel);
        return check_cuda("f32_to_bf16_kernel(dx)");
    }
#undef LAUNCH_GU_BWD
}

STRATA_TRAIN_API int strata_f32_to_bf16(
    const float* src,
    void* dst_bf16,
    int64_t numel,
    int device_index,
    void* stream) {

    using namespace strata::train;
    int rc = ensure_device(device_index);
    if (rc != 0) return rc;
    if (numel <= 0) return 0;
    const int blocks = (int) ((numel + 1023) / 1024);
    f32_to_bf16_kernel<<<blocks, 256, 0, static_cast<cudaStream_t>(stream)>>>(
        src, static_cast<__nv_bfloat16*>(dst_bf16), numel);
    return check_cuda("strata_f32_to_bf16");
}

}  // extern "C"
