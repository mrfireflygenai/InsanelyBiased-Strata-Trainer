// train/strata_train_api.h - Pure C ABI for Strata CUDA training kernels (Ling-3.0-tiny MoE, routing, loss).
//
// Copyright (c) 2026 Strata contributors.
// Quantization block layouts and MMQ lineage adapted from llama.cpp / ggml (MIT License).
// Copyright (c) 2023-2026 The ggml authors.
#pragma once

#include <stddef.h>
#include <stdint.h>

#ifdef _WIN32
#  ifdef STRATA_TRAIN_EXPORTS
#    define STRATA_TRAIN_API __declspec(dllexport)
#  else
#    define STRATA_TRAIN_API __declspec(dllimport)
#  endif
#else
#  define STRATA_TRAIN_API __attribute__((visibility("default")))
#endif

#ifdef __cplusplus
extern "C" {
#endif

// Supported weight storage formats for MoE expert matrices [E, N_rows, K_cols].
// Block-quantized formats store blocks along the innermost K_cols dimension (GGUF layout).
enum StrataWeightFormat {
    STRATA_FMT_INT8_ROW = 0,  // int8 [E, N, K] + bf16 per-row scale [E, N]
    STRATA_FMT_Q8_0     = 1,  // GGUF block_q8_0    (32 elems / 34 bytes)
    STRATA_FMT_Q6_K     = 2,  // GGUF block_q6_K    (256 elems / 210 bytes)
    STRATA_FMT_IQ3_XXS  = 3,  // GGUF block_iq3_xxs (256 elems / 98 bytes)
    STRATA_FMT_IQ3_S    = 4,  // GGUF block_iq3_s   (256 elems / 110 bytes)
    STRATA_FMT_IQ2_XXS  = 5,  // GGUF block_iq2_xxs (256 elems / 66 bytes)
    STRATA_FMT_IQ2_XS   = 6,  // GGUF block_iq2_xs  (256 elems / 74 bytes)
    STRATA_FMT_IQ2_S    = 7,  // GGUF block_iq2_s   (256 elems / 82 bytes)
    STRATA_FMT_IQ1_M    = 8,  // GGUF block_iq1_m   (256 elems / 56 bytes)
    STRATA_FMT_Q4_K     = 9,  // GGUF block_q4_K    (256 elems / 144 bytes)
    STRATA_FMT_BF16     = 10, // native bf16 [E, N, K] (2 bytes / elem)
};

// Maximum number of sparse targets per token in K3 loss: 1 CE + 20 KD + 16 Anchor = 37.
#define STRATA_LOSS_MAX_SPARSE 37
#define STRATA_LOSS_MAX_KD     20
#define STRATA_LOSS_MAX_ANC    16

// Return 0 on success, non-zero CUDA error code on failure.
STRATA_TRAIN_API const char* strata_train_last_error(void);

// ------------------------------------------------------------------------------------------------------------------
// K2: Group-limited top-k routing, deterministic stable permutation, tile map, and analytical backward.
// ------------------------------------------------------------------------------------------------------------------

// Compute group-limited sigmoid top-k routing + stable assignment permutation + tile worklist.
// Zero host syncs.
// Shapes:
//   logits        [N, 128]      fp32
//   expert_bias   [128]         fp32
//   idx_out       [N, 8]        int32
//   w_out         [N, 8]        fp32
//   scores_sel    [N, 8]        fp32 (saved for backward)
//   counts_out    [128]         int32
//   offsets_out   [129]         int32 (exclusive scan, offsets[128] = 8*N)
//   sorted_assign [8*N]         int32 (entry = tok * 8 + slot, stable ascending order per expert)
//   inv_perm      [8*N]         int32 (inv_perm[tok * 8 + slot] = sorted position)
//   tile_map      [max_tiles*3] int32 ((expert, row_start, row_count), sentinel expert = -1)
//   block_hist    [num_blocks * 128] int32 scratch, where num_blocks = ceil(N / 64)
//   max_tiles     >= (8*N + tile_bm - 1) / tile_bm + 128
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
    void* stream);

// Routing backward: dw [N, 8] fp32 -> dlogits [N, 128] fp32.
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
    void* stream);

// Softmax top-k routing (e.g. Qwen4-35B-A3B: E=256, top_k=8; supports E <= 256, top_k <= 16, power-of-two E/top_k)
// + deterministic stable permutation + GPU tile worklist (zero host syncs).
//   logits        [N, E] fp32
//   idx_out       [N, top_k] int32
//   w_out         [N, top_k] fp32 (normalized softmax weights over selected top-k if norm_topk_prob != 0, else raw softmax)
//   probs_sel_out [N, top_k] fp32 (raw softmax probs of selected experts, saved for backward)
//   counts_out    [E] int32
//   offsets_out   [E + 1] int32
//   sorted_assign [N * top_k] int32
//   inv_perm      [N * top_k] int32
//   tile_map      [max_tiles * 3] int32
//   block_hist    [ceil(N / 64) * E] int32 scratch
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
    void* stream);

// Softmax top-k routing backward: dw [N, top_k] fp32 -> dlogits [N, E] fp32.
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
    void* stream);

// ------------------------------------------------------------------------------------------------------------------
// K1: Fused MoE experts (forward and backward) for INT8_ROW, Q8_0, Q6_K, IQ3_XXS, IQ3_S.
// ------------------------------------------------------------------------------------------------------------------

// Fused Gate+Up grouped GEMM + SwiGLU.
//   x: [N, H] bf16 (gathered on the fly via sorted_assign[row] / top_k)
//   w_gate: [E, I, H] (or packed [E, 2*I, H] when w_up == NULL)
//   w_up:   [E, I, H] or NULL if packed after gate in w_gate
//   s_gate: [E, I] (or [E, 2*I]) bf16 row scales for STRATA_FMT_INT8_ROW, else NULL
//   s_up:   [E, I] bf16 row scales or NULL
//   h_out:  [M, I] bf16  (always written; M = N * top_k)
//   ab_out: [M, 2*I] bf16 (written iff save_ab != 0; gate in [0..I), up in [I..2*I))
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
    void* stream);

// Fused Down grouped GEMM + routing-weight multiply + reduction into y_out [N, H] bf16.
//   If deterministic == 0: uses y_fp32_scratch [N, H] fp32 (zeroed internally) with atomicAdd.
//   If deterministic != 0: writes unweighted slots to slots_scratch [N * top_k, H] bf16, then
//                          sums k = 0..top_k-1 in strict ascending slot order in fp32 -> y_out_bf16.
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
    void* stream);

// Grouped Down backward GEMM: g_out [M, I] fp32 = dy[tok] @ W_dn[e].
//   dy_bf16: [N, H] bf16 (gathered on the fly via sorted_assign[row] / top_k)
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
    void* stream);

// Fused SwiGLU backward + dw reduction:
//   ab_bf16:     [M, 2*I] bf16
//   g_fp32:      [M, I]   fp32
//   w_route:     [N, top_k] fp32
//   sorted_assign: [M] int32
//   dgu_out_bf16: [M, 2*I] bf16
//   dw_out_fp32:  [N, top_k] fp32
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
    void* stream);

// Grouped Gate+Up backward GEMM: dx_out [N, H] bf16 = sum_k dgu[p] @ W_gu[e].
//   If deterministic == 0: accumulates via atomicAdd into dx_fp32_scratch [N, H], converts to bf16.
//   If deterministic != 0: writes per-slot fp32 into dx_slots_scratch [N * top_k, H], then reduces k=0..top_k-1.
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
    void* stream);

// ------------------------------------------------------------------------------------------------------------------
// K1 (benchmark comparison): Strata/llama.cpp MMQ grouped forward for GGUF types (Q8_0, Q6_K, IQ3_XXS, IQ3_S).
// ------------------------------------------------------------------------------------------------------------------
STRATA_TRAIN_API int strata_moe_mmq_available(void);

// Quantize BF16 rows (optionally gathered via ids_src[row] >> shift) into Q8_1_MMQ blocks.
STRATA_TRAIN_API size_t strata_mmq_q8_bytes(int64_t rows, int64_t cols);

STRATA_TRAIN_API int strata_moe_mmq_gemm_fwd(
    const void* x_bf16,
    const int32_t* sorted_assign,  // if gather_shift >= 0, src row is sorted_assign[r] >> gather_shift
    int gather_shift,
    const void* w_gguf,            // [E, w_rows, w_cols] raw GGUF blocks (with >= 512 bytes zero tail)
    int fmt,                       // STRATA_FMT_Q8_0 / Q6_K / IQ3_XXS / IQ3_S
    const int32_t* offsets,        // [E + 1] int32 device offsets
    int64_t total_rows,
    int64_t max_rows_per_expert,
    int w_rows,
    int w_cols,
    int E,
    void* xq_scratch,
    float* x_fp32_scratch,         // [total_rows, w_cols] fp32 scratch for quantize
    float* dst_fp32,               // [total_rows, w_rows] fp32 output
    int device_index,
    void* stream);

// ------------------------------------------------------------------------------------------------------------------
// K3: Fused vocab-tiled lm_head loss (online LSE + CE + top-20 KD + optional top-16 stock anchor) & backward.
// ------------------------------------------------------------------------------------------------------------------

// Update running online logsumexp (row_max, row_sum) over a vocab tile [v0, v0 + V_tile)
// and gather any sparse target logits whose id falls inside [v0, v0 + V_tile).
//   logits_tile:   [C, V_tile] fp32
//   row_max:       [C] fp32 (init -inf before first tile)
//   row_sum:       [C] fp32 (init 0.0f before first tile)
//   sparse_ids:    [C, 37] int32 (-1 for unused slots)
//   sparse_logits: [C, 37] fp32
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
    void* stream);

// Finalize LSE, compute exact CE, KD, Anchor losses per token, and prepare deduplicated backward coefficients.
//   row_max, row_sum: [C] fp32 -> lse_out [C] fp32
//   labels:           [C] int32 (-100 = ignore)
//   kd_ids:           [C, 20] int32 (or NULL)
//   kd_lps:           [C, 20] fp32  (or NULL; -inf = pad)
//   has_kd:           [C] uint8     (or NULL)
//   anc_ids:          [C, 16] int32 (or NULL)
//   anc_lps:          [C, 16] fp32  (or NULL; -inf = pad)
//   has_anc:          [C] uint8     (or NULL)
//   sparse_logits:    [C, 37] fp32  (slot 0 = label, slots 1..20 = kd, slots 21..36 = anc)
// Outputs:
//   lse_out:          [C] fp32
//   ce_out:           [C] fp32 (unweighted per-token CE)
//   kd_out:           [C] fp32 (unweighted per-token KD)
//   anc_out:          [C] fp32 (unweighted per-token Anchor KL)
//   c_q_out:          [C] fp32 (dense softmax weight for backward)
//   uniq_ids_out:     [C, 37] int32
//   uniq_deltas_out:  [C, 37] fp32
//   n_uniq_out:       [C] int32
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
    void* stream);

// Convert recomputed logits_tile [C, V_tile] fp32 -> dz_tile [C, V_tile] bf16 = bf16(c_q * exp(z - lse) + delta)
// with sparse deltas fused in fp32 before bf16 rounding (zero catastrophic cancellation).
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
    void* stream);

// ------------------------------------------------------------------------------------------------------------------
// K4: Deterministic batch-invariant BF16 Tensor-Core GEMM for K3 lm_head tiles (fixed BM=64, BN=128, BK=32).
// ------------------------------------------------------------------------------------------------------------------
// trans_b == 1: C[M, N] = beta*C + A[M, K] @ B[N, K]^T
// trans_b == 0: C[M, N] = beta*C + A[M, K] @ B[K, N]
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
    void* stream);

// Utility: convert fp32 [numel] -> bf16 [numel].
STRATA_TRAIN_API int strata_f32_to_bf16(
    const float* src,
    void* dst_bf16,
    int64_t numel,
    int device_index,
    void* stream);

#ifdef __cplusplus
}  // extern "C"
#endif
