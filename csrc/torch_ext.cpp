// train/torch_ext.cpp - Native PyTorch TORCH_LIBRARY extension binding strata_train_kernels.dll.
// Compiled with host MSVC (cl.exe) against PyTorch's ATen/c10 headers (no nvcc / no Python.h required).
// Load in Python via: torch.ops.load_library(".../strata_train_torch.dll")
//
// Copyright (c) 2026 Strata contributors.
#include "strata_train_api.h"

#include <ATen/ATen.h>
#include <c10/cuda/CUDAStream.h>
#include <torch/library.h>

#include <stdexcept>
#include <string>
#include <tuple>

namespace {

void check_rc(int rc, const char* op) {
    if (rc != 0) {
        const char* err = strata_train_last_error();
        TORCH_CHECK(false, op, " failed (rc=", rc, "): ", (err ? err : "unknown error"));
    }
}

void* cur_stream(const at::Tensor& t) {
    return static_cast<void*>(c10::cuda::getCurrentCUDAStream(t.device().index()).stream());
}

// K2 forward: returns (idx, w, scores_sel, counts, offsets, sorted_assign, inv_perm, tile_map)
std::tuple<at::Tensor, at::Tensor, at::Tensor, at::Tensor, at::Tensor, at::Tensor, at::Tensor, at::Tensor>
op_route_fwd(
    const at::Tensor& logits,
    const at::Tensor& expert_bias,
    int64_t n_exp,
    int64_t top_k,
    int64_t n_group,
    int64_t topk_group,
    double route_scale,
    int64_t tile_bm) {

    TORCH_CHECK(logits.is_cuda() && logits.dtype() == at::kFloat && logits.dim() == 2 && logits.is_contiguous(),
                "logits must be contiguous CUDA float32 [N, E]");
    TORCH_CHECK(expert_bias.is_cuda() && expert_bias.dtype() == at::kFloat && expert_bias.is_contiguous(),
                "expert_bias must be contiguous CUDA float32 [E]");
    const int64_t N = logits.size(0);
    TORCH_CHECK(logits.size(1) == n_exp && expert_bias.numel() == n_exp, "expert count mismatch");

    auto dev = logits.device();
    auto i32 = at::TensorOptions().dtype(at::kInt).device(dev);
    auto f32 = at::TensorOptions().dtype(at::kFloat).device(dev);

    const int64_t M = N * top_k;
    const int64_t num_blocks = std::max<int64_t>(1, (N + 63) / 64);
    const int64_t max_tiles = (M + tile_bm - 1) / tile_bm + n_exp;

    auto idx           = at::empty({N, top_k}, i32);
    auto w             = at::empty({N, top_k}, f32);
    auto scores_sel    = at::empty({N, top_k}, f32);
    auto counts        = at::empty({n_exp}, i32);
    auto offsets       = at::empty({n_exp + 1}, i32);
    auto sorted_assign = at::empty({M}, i32);
    auto inv_perm      = at::empty({M}, i32);
    auto tile_map      = at::empty({max_tiles, 3}, i32);
    auto block_hist    = at::empty({num_blocks, n_exp}, i32);

    int rc = strata_route_group_topk_fwd(
        logits.data_ptr<float>(),
        expert_bias.data_ptr<float>(),
        idx.data_ptr<int32_t>(),
        w.data_ptr<float>(),
        scores_sel.data_ptr<float>(),
        counts.data_ptr<int32_t>(),
        offsets.data_ptr<int32_t>(),
        sorted_assign.data_ptr<int32_t>(),
        inv_perm.data_ptr<int32_t>(),
        tile_map.data_ptr<int32_t>(),
        block_hist.data_ptr<int32_t>(),
        (int) N, (int) n_exp, (int) top_k, (int) n_group, (int) topk_group,
        (float) route_scale, (int) tile_bm, (int) max_tiles,
        dev.index(), cur_stream(logits));
    check_rc(rc, "strata_route_group_topk_fwd");

    return std::make_tuple(idx, w, scores_sel, counts, offsets, sorted_assign, inv_perm, tile_map);
}

// K2 backward: dw [N, top_k] -> dlogits [N, n_exp]
at::Tensor op_route_bwd(
    const at::Tensor& dw,
    const at::Tensor& idx,
    const at::Tensor& w,
    const at::Tensor& scores_sel,
    int64_t n_exp,
    double route_scale) {

    auto dw_c = dw.contiguous();
    auto idx_c = idx.contiguous();
    auto w_c = w.contiguous();
    auto sc_c = scores_sel.contiguous();
    const int64_t N = dw_c.size(0);
    const int64_t top_k = dw_c.size(1);

    auto dlogits = at::empty({N, n_exp}, dw_c.options());
    int rc = strata_route_group_topk_bwd(
        dw_c.data_ptr<float>(),
        idx_c.data_ptr<int32_t>(),
        w_c.data_ptr<float>(),
        sc_c.data_ptr<float>(),
        dlogits.data_ptr<float>(),
        (int) N, (int) n_exp, (int) top_k, (float) route_scale,
        dw_c.device().index(), cur_stream(dw_c));
    check_rc(rc, "strata_route_group_topk_bwd");
    return dlogits;
}

// K2 softmax top-k forward (Qwen4-35B-A3B: E=256, top_k=8; supports E in {64, 128, 256}, 1 <= top_k <= 16).
// Returns (idx, w, probs_sel, counts, offsets, sorted_assign, inv_perm, tile_map).
std::tuple<at::Tensor, at::Tensor, at::Tensor, at::Tensor, at::Tensor, at::Tensor, at::Tensor, at::Tensor>
op_route_softmax_fwd(
    const at::Tensor& logits,
    int64_t n_exp,
    int64_t top_k,
    bool norm_topk_prob,
    double route_scale,
    int64_t tile_bm) {

    TORCH_CHECK(logits.is_cuda() && logits.dtype() == at::kFloat && logits.dim() == 2 && logits.is_contiguous(),
                "logits must be contiguous CUDA float32 [N, E]");
    const int64_t N = logits.size(0);
    TORCH_CHECK(logits.size(1) == n_exp, "expert count mismatch");

    auto dev = logits.device();
    auto i32 = at::TensorOptions().dtype(at::kInt).device(dev);
    auto f32 = at::TensorOptions().dtype(at::kFloat).device(dev);

    const int64_t M = N * top_k;
    const int64_t num_blocks = std::max<int64_t>(1, (N + 63) / 64);
    const int64_t max_tiles = (M + tile_bm - 1) / tile_bm + n_exp;

    auto idx           = at::empty({N, top_k}, i32);
    auto w             = at::empty({N, top_k}, f32);
    auto probs_sel     = at::empty({N, top_k}, f32);
    auto counts        = at::empty({n_exp}, i32);
    auto offsets       = at::empty({n_exp + 1}, i32);
    auto sorted_assign = at::empty({M}, i32);
    auto inv_perm      = at::empty({M}, i32);
    auto tile_map      = at::empty({max_tiles, 3}, i32);
    auto block_hist    = at::empty({num_blocks, n_exp}, i32);

    int rc = strata_route_softmax_topk_fwd(
        logits.data_ptr<float>(),
        idx.data_ptr<int32_t>(),
        w.data_ptr<float>(),
        probs_sel.data_ptr<float>(),
        counts.data_ptr<int32_t>(),
        offsets.data_ptr<int32_t>(),
        sorted_assign.data_ptr<int32_t>(),
        inv_perm.data_ptr<int32_t>(),
        tile_map.data_ptr<int32_t>(),
        block_hist.data_ptr<int32_t>(),
        (int) N, (int) n_exp, (int) top_k, norm_topk_prob ? 1 : 0,
        (float) route_scale, (int) tile_bm, (int) max_tiles,
        dev.index(), cur_stream(logits));
    check_rc(rc, "strata_route_softmax_topk_fwd");

    return std::make_tuple(idx, w, probs_sel, counts, offsets, sorted_assign, inv_perm, tile_map);
}

// K2 softmax top-k backward: dw [N, top_k] -> dlogits [N, n_exp]
at::Tensor op_route_softmax_bwd(
    const at::Tensor& logits,
    const at::Tensor& dw,
    const at::Tensor& idx,
    const at::Tensor& w,
    const at::Tensor& probs_sel,
    int64_t n_exp,
    bool norm_topk_prob,
    double route_scale) {

    auto lg_c  = logits.contiguous();
    auto dw_c  = dw.contiguous();
    auto idx_c = idx.contiguous();
    auto w_c   = w.contiguous();
    auto ps_c  = probs_sel.contiguous();
    const int64_t N = dw_c.size(0);
    const int64_t top_k = dw_c.size(1);

    auto dlogits = at::empty({N, n_exp}, dw_c.options());
    int rc = strata_route_softmax_topk_bwd(
        lg_c.data_ptr<float>(),
        dw_c.data_ptr<float>(),
        idx_c.data_ptr<int32_t>(),
        w_c.data_ptr<float>(),
        ps_c.data_ptr<float>(),
        dlogits.data_ptr<float>(),
        (int) N, (int) n_exp, (int) top_k, norm_topk_prob ? 1 : 0, (float) route_scale,
        dw_c.device().index(), cur_stream(dw_c));
    check_rc(rc, "strata_route_softmax_topk_bwd");
    return dlogits;
}

// K1 forward: returns (y [N, H] bf16, ab [M, 2*I] bf16 or empty if !save_ab)
std::tuple<at::Tensor, at::Tensor> op_moe_fwd(
    const at::Tensor& x,
    const at::Tensor& w_gate,
    const c10::optional<at::Tensor>& w_up,
    const c10::optional<at::Tensor>& s_gate,
    const c10::optional<at::Tensor>& s_up,
    const at::Tensor& w_dn,
    const c10::optional<at::Tensor>& s_dn,
    int64_t gate_fmt,
    int64_t up_fmt,
    int64_t dn_fmt,
    const at::Tensor& w_route,
    const at::Tensor& sorted_assign,
    const at::Tensor& tile_map,
    int64_t H,
    int64_t I,
    int64_t E,
    int64_t top_k,
    bool save_ab,
    bool deterministic) {

    auto x_c = x.contiguous();
    auto wr_c = w_route.contiguous();
    auto sa_c = sorted_assign.contiguous();
    auto tm_c = tile_map.contiguous();
    const int64_t N = x_c.size(0);
    const int64_t M = N * top_k;
    const int64_t max_tiles = tm_c.size(0);
    auto dev = x_c.device();
    auto bf16 = at::TensorOptions().dtype(at::kBFloat16).device(dev);
    auto f32  = at::TensorOptions().dtype(at::kFloat).device(dev);

    auto h_buf  = at::empty({M, I}, bf16);
    auto ab_buf = save_ab ? at::empty({M, 2 * I}, bf16) : at::empty({0}, bf16);

    int rc = strata_moe_gu_swiglu_fwd(
        x_c.data_ptr(),
        w_gate.data_ptr(),
        w_up.has_value() ? w_up->data_ptr() : nullptr,
        s_gate.has_value() ? s_gate->data_ptr() : nullptr,
        s_up.has_value() ? s_up->data_ptr() : nullptr,
        (int) gate_fmt, (int) up_fmt,
        sa_c.data_ptr<int32_t>(),
        tm_c.data_ptr<int32_t>(),
        h_buf.data_ptr(),
        save_ab ? ab_buf.data_ptr() : nullptr,
        save_ab ? 1 : 0,
        (int) N, (int) H, (int) I, (int) E, (int) top_k, (int) max_tiles,
        dev.index(), cur_stream(x_c));
    check_rc(rc, "strata_moe_gu_swiglu_fwd");

    auto y_out = at::empty({N, H}, bf16);
    at::Tensor slots_buf, y_fp32;
    if (deterministic) {
        slots_buf = at::empty({M, H}, bf16);
    } else {
        y_fp32 = at::empty({N, H}, f32);
    }

    rc = strata_moe_down_fwd(
        h_buf.data_ptr(),
        w_dn.data_ptr(),
        s_dn.has_value() ? s_dn->data_ptr() : nullptr,
        (int) dn_fmt,
        wr_c.data_ptr<float>(),
        sa_c.data_ptr<int32_t>(),
        tm_c.data_ptr<int32_t>(),
        deterministic ? slots_buf.data_ptr() : nullptr,
        deterministic ? nullptr : y_fp32.data_ptr<float>(),
        y_out.data_ptr(),
        deterministic ? 1 : 0,
        (int) N, (int) H, (int) I, (int) E, (int) top_k, (int) max_tiles,
        dev.index(), cur_stream(x_c));
    check_rc(rc, "strata_moe_down_fwd");

    return std::make_tuple(y_out, ab_buf);
}

// K1 backward: returns (dx [N, H] bf16, dw [N, top_k] fp32)
std::tuple<at::Tensor, at::Tensor> op_moe_bwd(
    const at::Tensor& dy,
    const at::Tensor& ab,
    const at::Tensor& w_gate,
    const c10::optional<at::Tensor>& w_up,
    const c10::optional<at::Tensor>& s_gate,
    const c10::optional<at::Tensor>& s_up,
    const at::Tensor& w_dn,
    const c10::optional<at::Tensor>& s_dn,
    int64_t gate_fmt,
    int64_t up_fmt,
    int64_t dn_fmt,
    const at::Tensor& w_route,
    const at::Tensor& sorted_assign,
    const at::Tensor& tile_map,
    int64_t H,
    int64_t I,
    int64_t E,
    int64_t top_k,
    bool deterministic) {

    auto dy_c = dy.contiguous();
    auto ab_c = ab.contiguous();
    auto wr_c = w_route.contiguous();
    auto sa_c = sorted_assign.contiguous();
    auto tm_c = tile_map.contiguous();
    const int64_t N = dy_c.size(0);
    const int64_t M = N * top_k;
    const int64_t max_tiles = tm_c.size(0);
    auto dev  = dy_c.device();
    auto bf16 = at::TensorOptions().dtype(at::kBFloat16).device(dev);
    auto f32  = at::TensorOptions().dtype(at::kFloat).device(dev);

    // 1. g = dy @ W_dn  (fp32 [M, I])
    auto g_buf = at::empty({M, I}, f32);
    int rc = strata_moe_down_bwd(
        dy_c.data_ptr(),
        w_dn.data_ptr(),
        s_dn.has_value() ? s_dn->data_ptr() : nullptr,
        (int) dn_fmt,
        sa_c.data_ptr<int32_t>(),
        tm_c.data_ptr<int32_t>(),
        g_buf.data_ptr<float>(),
        (int) N, (int) H, (int) I, (int) E, (int) top_k, (int) max_tiles,
        dev.index(), cur_stream(dy_c));
    check_rc(rc, "strata_moe_down_bwd");

    // 2. SwiGLU bwd + dw = <h, g>
    auto dgu_buf = at::empty({M, 2 * I}, bf16);
    auto dw_out  = at::empty({N, top_k}, f32);
    rc = strata_moe_swiglu_bwd_dw(
        ab_c.data_ptr(),
        g_buf.data_ptr<float>(),
        wr_c.data_ptr<float>(),
        sa_c.data_ptr<int32_t>(),
        dgu_buf.data_ptr(),
        dw_out.data_ptr<float>(),
        (int) N, (int) I, (int) top_k,
        dev.index(), cur_stream(dy_c));
    check_rc(rc, "strata_moe_swiglu_bwd_dw");

    // Free g_buf before allocating dx scratch.
    g_buf = at::Tensor();

    // 3. dx = sum_k dgu @ W_gu
    auto dx_out = at::empty({N, H}, bf16);
    at::Tensor dx_slots, dx_fp32;
    if (deterministic) {
        dx_slots = at::empty({M, H}, f32);
    } else {
        dx_fp32 = at::empty({N, H}, f32);
    }
    rc = strata_moe_gu_bwd(
        dgu_buf.data_ptr(),
        w_gate.data_ptr(),
        w_up.has_value() ? w_up->data_ptr() : nullptr,
        s_gate.has_value() ? s_gate->data_ptr() : nullptr,
        s_up.has_value() ? s_up->data_ptr() : nullptr,
        (int) gate_fmt, (int) up_fmt,
        sa_c.data_ptr<int32_t>(),
        tm_c.data_ptr<int32_t>(),
        deterministic ? dx_slots.data_ptr<float>() : nullptr,
        deterministic ? nullptr : dx_fp32.data_ptr<float>(),
        dx_out.data_ptr(),
        deterministic ? 1 : 0,
        (int) N, (int) H, (int) I, (int) E, (int) top_k, (int) max_tiles,
        dev.index(), cur_stream(dy_c));
    check_rc(rc, "strata_moe_gu_bwd");

    return std::make_tuple(dx_out, dw_out);
}

// Optional Strata MMQ grouped GEMM forward (for benchmarking MMQ vs tile-dequant BF16 MMA on GGUF).
at::Tensor op_moe_mmq_gemm(
    const at::Tensor& x,
    const c10::optional<at::Tensor>& sorted_assign,
    int64_t gather_shift,
    const at::Tensor& w_gguf,
    int64_t fmt,
    const at::Tensor& offsets,
    int64_t total_rows,
    int64_t max_rows_per_expert,
    int64_t w_rows,
    int64_t w_cols,
    int64_t E) {

    auto x_c = x.contiguous();
    auto off_c = offsets.contiguous();
    auto dev = x_c.device();
    auto u8  = at::TensorOptions().dtype(at::kByte).device(dev);
    auto f32 = at::TensorOptions().dtype(at::kFloat).device(dev);

    size_t xq_bytes = strata_mmq_q8_bytes(total_rows, w_cols);
    auto xq_buf = at::empty({(int64_t) xq_bytes}, u8);
    auto xf_buf = at::empty({total_rows, w_cols}, f32);
    auto dst    = at::empty({total_rows, w_rows}, f32);

    int rc = strata_moe_mmq_gemm_fwd(
        x_c.data_ptr(),
        sorted_assign.has_value() ? sorted_assign->contiguous().data_ptr<int32_t>() : nullptr,
        (int) gather_shift,
        w_gguf.data_ptr(),
        (int) fmt,
        off_c.data_ptr<int32_t>(),
        total_rows, max_rows_per_expert,
        (int) w_rows, (int) w_cols, (int) E,
        xq_buf.data_ptr(),
        xf_buf.data_ptr<float>(),
        dst.data_ptr<float>(),
        dev.index(), cur_stream(x_c));
    check_rc(rc, "strata_moe_mmq_gemm_fwd");
    return dst;
}

bool op_mmq_available() { return strata_moe_mmq_available() != 0; }

// K3 helpers
void op_loss_online_lse_tile(
    const at::Tensor& logits_tile,
    at::Tensor& row_max,
    at::Tensor& row_sum,
    const at::Tensor& sparse_ids,
    at::Tensor& sparse_logits,
    int64_t v0) {

    const int64_t C = logits_tile.size(0);
    const int64_t V_tile = logits_tile.size(1);
    int rc = strata_loss_online_lse_tile(
        logits_tile.data_ptr<float>(),
        row_max.data_ptr<float>(),
        row_sum.data_ptr<float>(),
        sparse_ids.data_ptr<int32_t>(),
        sparse_logits.data_ptr<float>(),
        (int) C, (int) V_tile, (int) v0,
        logits_tile.device().index(), cur_stream(logits_tile));
    check_rc(rc, "strata_loss_online_lse_tile");
}

std::tuple<at::Tensor, at::Tensor, at::Tensor, at::Tensor> op_loss_sparse_fwd(
    const at::Tensor& row_max,
    const at::Tensor& row_sum,
    const at::Tensor& labels,
    const c10::optional<at::Tensor>& kd_ids,
    const c10::optional<at::Tensor>& kd_lps,
    const c10::optional<at::Tensor>& has_kd,
    const c10::optional<at::Tensor>& anc_ids,
    const c10::optional<at::Tensor>& anc_lps,
    const c10::optional<at::Tensor>& has_anc,
    const at::Tensor& sparse_logits) {

    const int64_t C = row_max.size(0);
    auto f32 = row_max.options();
    auto lse = at::empty({C}, f32);
    auto ce  = at::empty({C}, f32);
    auto kd  = at::empty({C}, f32);
    auto anc = at::empty({C}, f32);

    int rc = strata_loss_sparse_eval(
        row_max.data_ptr<float>(),
        row_sum.data_ptr<float>(),
        labels.data_ptr<int32_t>(),
        kd_ids.has_value()  ? kd_ids->data_ptr<int32_t>()  : nullptr,
        kd_lps.has_value()  ? kd_lps->data_ptr<float>()    : nullptr,
        has_kd.has_value()  ? has_kd->data_ptr<uint8_t>()  : nullptr,
        anc_ids.has_value() ? anc_ids->data_ptr<int32_t>() : nullptr,
        anc_lps.has_value() ? anc_lps->data_ptr<float>()   : nullptr,
        has_anc.has_value() ? has_anc->data_ptr<uint8_t>() : nullptr,
        sparse_logits.data_ptr<float>(),
        0.0f, 0.0f, 0.0f,
        lse.data_ptr<float>(),
        ce.data_ptr<float>(),
        kd.data_ptr<float>(),
        anc.data_ptr<float>(),
        nullptr, nullptr, nullptr, nullptr,
        (int) C, row_max.device().index(), cur_stream(row_max));
    check_rc(rc, "strata_loss_sparse_eval(fwd)");
    return std::make_tuple(lse, ce, kd, anc);
}

std::tuple<at::Tensor, at::Tensor, at::Tensor, at::Tensor> op_loss_sparse_bwd_coeffs(
    const at::Tensor& row_max,
    const at::Tensor& row_sum,
    const at::Tensor& labels,
    const c10::optional<at::Tensor>& kd_ids,
    const c10::optional<at::Tensor>& kd_lps,
    const c10::optional<at::Tensor>& has_kd,
    const c10::optional<at::Tensor>& anc_ids,
    const c10::optional<at::Tensor>& anc_lps,
    const c10::optional<at::Tensor>& has_anc,
    const at::Tensor& sparse_logits,
    double ce_scale,
    double kd_scale,
    double anc_scale) {

    const int64_t C = row_max.size(0);
    auto dev = row_max.device();
    auto f32 = at::TensorOptions().dtype(at::kFloat).device(dev);
    auto i32 = at::TensorOptions().dtype(at::kInt).device(dev);

    auto c_q         = at::empty({C}, f32);
    auto uniq_ids    = at::empty({C, STRATA_LOSS_MAX_SPARSE}, i32);
    auto uniq_deltas = at::empty({C, STRATA_LOSS_MAX_SPARSE}, f32);
    auto n_uniq      = at::empty({C}, i32);

    int rc = strata_loss_sparse_eval(
        row_max.data_ptr<float>(),
        row_sum.data_ptr<float>(),
        labels.data_ptr<int32_t>(),
        kd_ids.has_value()  ? kd_ids->data_ptr<int32_t>()  : nullptr,
        kd_lps.has_value()  ? kd_lps->data_ptr<float>()    : nullptr,
        has_kd.has_value()  ? has_kd->data_ptr<uint8_t>()  : nullptr,
        anc_ids.has_value() ? anc_ids->data_ptr<int32_t>() : nullptr,
        anc_lps.has_value() ? anc_lps->data_ptr<float>()   : nullptr,
        has_anc.has_value() ? has_anc->data_ptr<uint8_t>() : nullptr,
        sparse_logits.data_ptr<float>(),
        (float) ce_scale, (float) kd_scale, (float) anc_scale,
        nullptr, nullptr, nullptr, nullptr,
        c_q.data_ptr<float>(),
        uniq_ids.data_ptr<int32_t>(),
        uniq_deltas.data_ptr<float>(),
        n_uniq.data_ptr<int32_t>(),
        (int) C, dev.index(), cur_stream(row_max));
    check_rc(rc, "strata_loss_sparse_eval(bwd)");
    return std::make_tuple(c_q, uniq_ids, uniq_deltas, n_uniq);
}

void op_loss_bwd_probs_tile(
    const at::Tensor& logits_tile,
    const at::Tensor& lse,
    const at::Tensor& c_q,
    const at::Tensor& uniq_ids,
    const at::Tensor& uniq_deltas,
    const at::Tensor& n_uniq,
    at::Tensor& dz_tile_bf16,
    int64_t v0) {

    const int64_t C = logits_tile.size(0);
    const int64_t V_tile = logits_tile.size(1);
    int rc = strata_loss_bwd_probs_tile(
        logits_tile.data_ptr<float>(),
        lse.data_ptr<float>(),
        c_q.data_ptr<float>(),
        uniq_ids.data_ptr<int32_t>(),
        uniq_deltas.data_ptr<float>(),
        n_uniq.data_ptr<int32_t>(),
        dz_tile_bf16.data_ptr(),
        (int) C, (int) V_tile, (int) v0,
        logits_tile.device().index(), cur_stream(logits_tile));
    check_rc(rc, "strata_loss_bwd_probs_tile");
}

void op_bf16_gemm_det(
    const at::Tensor& a,
    const at::Tensor& b,
    at::Tensor& c,
    bool trans_b,
    bool accumulate) {

    auto a_c = a.contiguous();
    auto b_c = b.contiguous();
    const int64_t M = a_c.size(0);
    const int64_t K = a_c.size(1);
    const int64_t N = trans_b ? b_c.size(0) : b_c.size(1);
    int rc = strata_bf16_gemm_det(
        a_c.data_ptr(), b_c.data_ptr(), c.data_ptr<float>(),
        (int) M, (int) N, (int) K, trans_b ? 1 : 0, accumulate ? 1 : 0,
        a_c.device().index(), cur_stream(a_c));
    check_rc(rc, "strata_bf16_gemm_det");
}

}  // namespace

TORCH_LIBRARY(strata_train, m) {
    m.def("route_fwd(Tensor logits, Tensor expert_bias, int n_exp, int top_k, int n_group, int topk_group, "
          "float route_scale, int tile_bm) -> (Tensor, Tensor, Tensor, Tensor, Tensor, Tensor, Tensor, Tensor)");
    m.def("route_bwd(Tensor dw, Tensor idx, Tensor w, Tensor scores_sel, int n_exp, float route_scale) -> Tensor");
    m.def("route_softmax_fwd(Tensor logits, int n_exp, int top_k, bool norm_topk_prob, float route_scale, int tile_bm) "
          "-> (Tensor, Tensor, Tensor, Tensor, Tensor, Tensor, Tensor, Tensor)");
    m.def("route_softmax_bwd(Tensor logits, Tensor dw, Tensor idx, Tensor w, Tensor probs_sel, int n_exp, "
          "bool norm_topk_prob, float route_scale) -> Tensor");
    m.def("moe_fwd(Tensor x, Tensor w_gate, Tensor? w_up, Tensor? s_gate, Tensor? s_up, Tensor w_dn, Tensor? s_dn, "
          "int gate_fmt, int up_fmt, int dn_fmt, Tensor w_route, Tensor sorted_assign, Tensor tile_map, "
          "int H, int I, int E, int top_k, bool save_ab, bool deterministic) -> (Tensor, Tensor)");
    m.def("moe_bwd(Tensor dy, Tensor ab, Tensor w_gate, Tensor? w_up, Tensor? s_gate, Tensor? s_up, Tensor w_dn, "
          "Tensor? s_dn, int gate_fmt, int up_fmt, int dn_fmt, Tensor w_route, Tensor sorted_assign, Tensor tile_map, "
          "int H, int I, int E, int top_k, bool deterministic) -> (Tensor, Tensor)");
    m.def("moe_mmq_gemm(Tensor x, Tensor? sorted_assign, int gather_shift, Tensor w_gguf, int fmt, Tensor offsets, "
          "int total_rows, int max_rows_per_expert, int w_rows, int w_cols, int E) -> Tensor");
    m.def("mmq_available() -> bool");
    m.def("loss_online_lse_tile(Tensor logits_tile, Tensor(a!) row_max, Tensor(b!) row_sum, Tensor sparse_ids, "
          "Tensor(c!) sparse_logits, int v0) -> ()");
    m.def("loss_sparse_fwd(Tensor row_max, Tensor row_sum, Tensor labels, Tensor? kd_ids, Tensor? kd_lps, "
          "Tensor? has_kd, Tensor? anc_ids, Tensor? anc_lps, Tensor? has_anc, Tensor sparse_logits) "
          "-> (Tensor, Tensor, Tensor, Tensor)");
    m.def("loss_sparse_bwd_coeffs(Tensor row_max, Tensor row_sum, Tensor labels, Tensor? kd_ids, Tensor? kd_lps, "
          "Tensor? has_kd, Tensor? anc_ids, Tensor? anc_lps, Tensor? has_anc, Tensor sparse_logits, "
          "float ce_scale, float kd_scale, float anc_scale) -> (Tensor, Tensor, Tensor, Tensor)");
    m.def("loss_bwd_probs_tile(Tensor logits_tile, Tensor lse, Tensor c_q, Tensor uniq_ids, Tensor uniq_deltas, "
          "Tensor n_uniq, Tensor(a!) dz_tile_bf16, int v0) -> ()");
    m.def("bf16_gemm_det(Tensor a, Tensor b, Tensor(a!) c, bool trans_b, bool accumulate) -> ()");
}

TORCH_LIBRARY_IMPL(strata_train, CUDA, m) {
    m.impl("route_fwd", &op_route_fwd);
    m.impl("route_bwd", &op_route_bwd);
    m.impl("route_softmax_fwd", &op_route_softmax_fwd);
    m.impl("route_softmax_bwd", &op_route_softmax_bwd);
    m.impl("moe_fwd", &op_moe_fwd);
    m.impl("moe_bwd", &op_moe_bwd);
    m.impl("moe_mmq_gemm", &op_moe_mmq_gemm);
    m.impl("loss_online_lse_tile", &op_loss_online_lse_tile);
    m.impl("loss_sparse_fwd", &op_loss_sparse_fwd);
    m.impl("loss_sparse_bwd_coeffs", &op_loss_sparse_bwd_coeffs);
    m.impl("loss_bwd_probs_tile", &op_loss_bwd_probs_tile);
    m.impl("bf16_gemm_det", &op_bf16_gemm_det);
}

TORCH_LIBRARY_IMPL(strata_train, CatchAll, m) {
    m.impl("mmq_available", &op_mmq_available);
}
