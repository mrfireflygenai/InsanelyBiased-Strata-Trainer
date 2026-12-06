// train/moe_mmq_fwd.cu - Optional Strata/llama.cpp MMQ grouped forward wrapper for benchmarking
// MMQ vs tile-dequant BF16 MMA on GGUF expert blocks (Q8_0, Q6_K, IQ3_XXS, IQ3_S).
//
// MMQ kernels are compiled from llama.cpp / ggml-cuda (MIT License).
// Copyright (c) 2023-2026 The ggml authors.
// Copyright (c) 2026 Strata contributors.
#include "strata_train_api.h"

#include <cuda_bf16.h>
#include <cuda_runtime.h>
#include <stdint.h>

#ifdef STRATA_TRAIN_WITH_MMQ
#include "common.cuh"
#include "mmq.cuh"
#include "quantize.cuh"
#include <cstdio>
#include <cstdlib>
#include <mutex>

extern "C" void ggml_abort(const char* file, int line, const char* fmt, ...) {
    std::fprintf(stderr, "ggml_abort (strata_train mmq) at %s:%d: %s\n", file, line, fmt);
    std::abort();
}
#endif

namespace strata::train {

void set_last_error(const char* what, cudaError_t e);
void set_last_error_msg(const char* msg);
int ensure_device(int device_index);
int check_cuda(const char* what);

namespace {

#ifdef STRATA_TRAIN_WITH_MMQ

// Convert BF16 [total_rows, cols] (optionally gathered via sorted_assign[r] >> shift) -> FP32 [total_rows, cols].
__global__ void __launch_bounds__(256)
iota_i32_kernel(int32_t* __restrict__ dst, int64_t n) {
    const int64_t i = (int64_t) blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) dst[i] = (int32_t) i;
}

__global__ void __launch_bounds__(256)
bf16_gather_to_f32_kernel(
    const __nv_bfloat16* __restrict__ src,
    const int32_t* __restrict__ sorted_assign,
    int gather_shift,
    float* __restrict__ dst,
    int64_t total_rows,
    int cols) {

    const int64_t r = blockIdx.x;
    if (r >= total_rows) return;
    const int64_t src_r = (gather_shift >= 0 && sorted_assign != nullptr)
        ? (int64_t) (sorted_assign[r] >> gather_shift) : r;
    const __nv_bfloat16* s_row = src + src_r * cols;
    float* d_row = dst + r * cols;
    for (int c = threadIdx.x; c < cols; c += blockDim.x) {
        d_row[c] = __bfloat162float(s_row[c]);
    }
}

ggml_type to_ggml_type(int fmt) {
    switch (fmt) {
        case STRATA_FMT_Q8_0:    return GGML_TYPE_Q8_0;
        case STRATA_FMT_Q6_K:    return GGML_TYPE_Q6_K;
        case STRATA_FMT_Q4_K:    return GGML_TYPE_Q4_K;
        case STRATA_FMT_IQ3_XXS: return GGML_TYPE_IQ3_XXS;
        case STRATA_FMT_IQ3_S:   return GGML_TYPE_IQ3_S;
        case STRATA_FMT_IQ2_XXS: return GGML_TYPE_IQ2_XXS;
        case STRATA_FMT_IQ2_XS:  return GGML_TYPE_IQ2_XS;
        case STRATA_FMT_IQ2_S:   return GGML_TYPE_IQ2_S;
        default:                 return GGML_TYPE_COUNT;
    }
}

int64_t pad512(int64_t n) { return (n + 511) / 512 * 512; }

ggml_backend_cuda_context& get_mmq_ctx() {
    static std::mutex mu;
    static ggml_backend_cuda_context* ctx = nullptr;
    std::lock_guard<std::mutex> lk(mu);
    if (!ctx) ctx = new ggml_backend_cuda_context(ggml_cuda_get_device());
    return *ctx;
}

#endif  // STRATA_TRAIN_WITH_MMQ

}  // namespace
}  // namespace strata::train

extern "C" {

STRATA_TRAIN_API int strata_moe_mmq_available(void) {
#ifdef STRATA_TRAIN_WITH_MMQ
    return 1;
#else
    return 0;
#endif
}

STRATA_TRAIN_API size_t strata_mmq_q8_bytes(int64_t rows, int64_t cols) {
#ifdef STRATA_TRAIN_WITH_MMQ
    using namespace strata::train;
    return (size_t) rows * (size_t) (pad512(cols) / QK8_1_MMQ) * sizeof(block_q8_1_mmq)
         + 128 * sizeof(block_q8_1_mmq);
#else
    (void) rows; (void) cols;
    return 0;
#endif
}

STRATA_TRAIN_API int strata_moe_mmq_gemm_fwd(
    const void* x_bf16,
    const int32_t* sorted_assign,
    int gather_shift,
    const void* w_gguf,
    int fmt,
    const int32_t* offsets,
    int64_t total_rows,
    int64_t max_rows_per_expert,
    int w_rows,
    int w_cols,
    int E,
    void* xq_scratch,
    float* x_fp32_scratch,
    float* dst_fp32,
    int device_index,
    void* stream) {

#ifdef STRATA_TRAIN_WITH_MMQ
    using namespace strata::train;
    const ggml_type t = to_ggml_type(fmt);
    if (t == GGML_TYPE_COUNT) {
        set_last_error_msg("strata_moe_mmq_gemm_fwd: unsupported GGUF format");
        return -1;
    }
    int rc = ensure_device(device_index);
    if (rc != 0) return rc;
    if (total_rows <= 0 || max_rows_per_expert <= 0 || E <= 0) return 0;

    cudaStream_t s = static_cast<cudaStream_t>(stream);
    bf16_gather_to_f32_kernel<<<(unsigned) total_rows, 256, 0, s>>>(
        static_cast<const __nv_bfloat16*>(x_bf16), sorted_assign, gather_shift,
        x_fp32_scratch, total_rows, w_cols);
    rc = check_cuda("bf16_gather_to_f32_kernel");
    if (rc != 0) return rc;

    const int64_t cols_padded = pad512(w_cols);
    quantize_mmq_q8_1_cuda(
        x_fp32_scratch, nullptr, xq_scratch, t,
        w_cols, w_cols, total_rows * w_cols, total_rows * w_cols,
        cols_padded, total_rows, 1, 1, s);
    rc = check_cuda("quantize_mmq_q8_1_cuda");
    if (rc != 0) return rc;

    int64_t blck_sz = 0;
    switch (fmt) {
        case STRATA_FMT_Q8_0:    blck_sz = QK8_0; break;
        case STRATA_FMT_Q6_K:
        case STRATA_FMT_Q4_K:
        case STRATA_FMT_IQ3_XXS:
        case STRATA_FMT_IQ3_S:
        case STRATA_FMT_IQ2_XXS:
        case STRATA_FMT_IQ2_XS:
        case STRATA_FMT_IQ2_S:   blck_sz = QK_K;  break;
        default: break;
    }
    const int64_t blocks_per_row = w_cols / blck_sz;
    const int64_t blocks_per_exp = (int64_t) w_rows * blocks_per_row;

    // mmq.cuh only reads expert_bounds when ids_dst != nullptr!
    // Reuse xq_scratch tail or expect caller-provided iota; easiest: pass ids_dst = sorted_assign when
    // gather_shift == -99, else build iota in x_fp32_scratch after quantize_mmq_q8_1_cuda finishes using it!
    int32_t* iota_ptr = reinterpret_cast<int32_t*>(x_fp32_scratch);
    iota_i32_kernel<<<(unsigned) ((total_rows + 255) / 256), 256, 0, s>>>(iota_ptr, total_rows);
    rc = check_cuda("iota_i32_kernel");
    if (rc != 0) return rc;

    mmq_args a = {};
    a.x = static_cast<const char*>(w_gguf);
    a.type_x = t;
    a.y = static_cast<const int*>(xq_scratch);
    a.ids_dst = iota_ptr;
    a.expert_bounds = offsets;
    a.dst = dst_fp32;
    a.ncols_x = w_cols;
    a.nrows_x = w_rows;
    a.stride_row_x = blocks_per_row;
    a.ncols_y = total_rows;
    a.ncols_dst = total_rows;
    a.nrows_dst = w_rows;
    a.nchannels_x = E;
    a.nchannels_y = E;
    a.stride_channel_x = blocks_per_exp;
    a.nsamples_x = 1;
    a.nsamples_y = 1;
    a.ncols_max = max_rows_per_expert;
    a.ncols_opt = max_rows_per_expert;

    auto& ctx = get_mmq_ctx();
    switch (t) {
        case GGML_TYPE_Q8_0:    mul_mat_q_case<GGML_TYPE_Q8_0>(ctx, a, s); break;
        case GGML_TYPE_Q6_K:    mul_mat_q_case<GGML_TYPE_Q6_K>(ctx, a, s); break;
        case GGML_TYPE_Q4_K:    mul_mat_q_case<GGML_TYPE_Q4_K>(ctx, a, s); break;
        case GGML_TYPE_IQ3_XXS: mul_mat_q_case<GGML_TYPE_IQ3_XXS>(ctx, a, s); break;
        case GGML_TYPE_IQ3_S:   mul_mat_q_case<GGML_TYPE_IQ3_S>(ctx, a, s); break;
        case GGML_TYPE_IQ2_XXS: mul_mat_q_case<GGML_TYPE_IQ2_XXS>(ctx, a, s); break;
        case GGML_TYPE_IQ2_XS:  mul_mat_q_case<GGML_TYPE_IQ2_XS>(ctx, a, s); break;
        case GGML_TYPE_IQ2_S:   mul_mat_q_case<GGML_TYPE_IQ2_S>(ctx, a, s); break;
        default: break;
    }
    return check_cuda("mul_mat_q_case");
#else
    (void) x_bf16; (void) sorted_assign; (void) gather_shift; (void) w_gguf; (void) fmt;
    (void) offsets; (void) total_rows; (void) max_rows_per_expert; (void) w_rows; (void) w_cols;
    (void) E; (void) xq_scratch; (void) x_fp32_scratch; (void) dst_fp32; (void) device_index; (void) stream;
    strata::train::set_last_error_msg("strata_moe_mmq_gemm_fwd built without STRATA_TRAIN_WITH_MMQ");
    return -1;
#endif
}

}  // extern "C"
