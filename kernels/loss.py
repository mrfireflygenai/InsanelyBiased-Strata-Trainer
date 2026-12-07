"""K3 + K4: Fused vocab-tiled lm_head + CE + top-20 KD + optional top-16 stock-anchor KL.

Never allocates a [chunk, 157184] float32 logits tensor; skips all positions with no label, KD, or anchor target.
"""
from __future__ import annotations

from typing import Optional, Tuple
import torch

from . import _ext

MAX_KD = 20
MAX_ANC = 16
MAX_SPARSE = 1 + MAX_KD + MAX_ANC  # 37


def _gemm_logits_tile(h_chunk: torch.Tensor, w_tile: torch.Tensor, out_f32: torch.Tensor,
                      tmp_bf16: Optional[torch.Tensor], deterministic: bool):
    """Compute h_chunk [C, H] bf16 @ w_tile [V_t, H]^T bf16 -> out_f32 [C, V_t] fp32."""
    if deterministic:
        _ext.ops().bf16_gemm_det(h_chunk, w_tile, out_f32, True, False)
        # Match F.linear(h_bf16, lm_head_bf16).float() rounding while staying 100% batch-invariant.
        tmp_bf16.copy_(out_f32)
        out_f32.copy_(tmp_bf16)
    else:
        # Matches reference F.linear(h_bf16, lm_head_bf16).float() using peak cuBLAS BF16 Tensor Cores.
        torch.mm(h_chunk, w_tile.t(), out=tmp_bf16)
        out_f32.copy_(tmp_bf16)


def _gemm_dh_accum(dz_tile: torch.Tensor, w_tile: torch.Tensor, dh_acc_f32: torch.Tensor,
                   tmp_dh_bf16: Optional[torch.Tensor], deterministic: bool):
    """Accumulate dh_acc_f32 [C, H] += dz_tile [C, V_t] bf16 @ w_tile [V_t, H] bf16."""
    if deterministic:
        _ext.ops().bf16_gemm_det(dz_tile, w_tile, dh_acc_f32, False, True)
    else:
        torch.mm(dz_tile, w_tile, out=tmp_dh_bf16)
        dh_acc_f32.add_(tmp_dh_bf16)


def _build_sparse_ids(
    labels_act: torch.Tensor,
    kd_ids: Optional[torch.Tensor],
    kd_lps: Optional[torch.Tensor],
    has_kd: Optional[torch.Tensor],
    anc_ids: Optional[torch.Tensor],
    anc_lps: Optional[torch.Tensor],
    has_anc: Optional[torch.Tensor],
) -> torch.Tensor:
    C = labels_act.shape[0]
    dev = labels_act.device
    sparse_ids = torch.full((C, MAX_SPARSE), -1, dtype=torch.int32, device=dev)
    sparse_ids[:, 0] = torch.where(labels_act >= 0, labels_act, torch.full_like(labels_act, -1))
    if kd_ids is not None and has_kd is not None:
        valid_kd = torch.isfinite(kd_lps) & (has_kd.bool().unsqueeze(1))
        sparse_ids[:, 1 : 1 + MAX_KD] = torch.where(valid_kd, kd_ids, torch.full_like(kd_ids, -1))
    if anc_ids is not None and has_anc is not None:
        valid_anc = torch.isfinite(anc_lps) & (has_anc.bool().unsqueeze(1))
        sparse_ids[:, 1 + MAX_KD : MAX_SPARSE] = torch.where(valid_anc, anc_ids, torch.full_like(anc_ids, -1))
    return sparse_ids


class _FusedLmHeadLossFn(torch.autograd.Function):
    @staticmethod
    def forward(
        ctx,
        h_act: torch.Tensor,
        lm_head: torch.Tensor,
        labels_act: torch.Tensor,
        kd_ids: Optional[torch.Tensor],
        kd_lps: Optional[torch.Tensor],
        has_kd: Optional[torch.Tensor],
        anc_ids: Optional[torch.Tensor],
        anc_lps: Optional[torch.Tensor],
        has_anc: Optional[torch.Tensor],
        v_tile: int,
        c_tile: int,
        deterministic: bool,
    ):
        C_tot, H = h_act.shape
        V = lm_head.shape[0]
        dev = h_act.device
        h_c = h_act.contiguous()

        sparse_ids = _build_sparse_ids(labels_act, kd_ids, kd_lps, has_kd, anc_ids, anc_lps, has_anc)
        row_max = torch.full((C_tot,), float("-inf"), dtype=torch.float32, device=dev)
        row_sum = torch.zeros((C_tot,), dtype=torch.float32, device=dev)
        sparse_logits = torch.zeros((C_tot, MAX_SPARSE), dtype=torch.float32, device=dev)

        # Single reusable L2-resident tile buffer (e.g. [512, 4096] fp32 = 8 MB + 4 MB bf16).
        # Flatten-slice via .view(-1)[:nc*nv].view(nc, nv) so tail chunks/tiles are ALWAYS contiguous!
        lg_buf_flat = torch.empty((min(C_tot, c_tile) * v_tile,), dtype=torch.float32, device=dev)
        lg_bf16_flat = torch.empty((min(C_tot, c_tile) * v_tile,), dtype=torch.bfloat16, device=dev)

        ops = _ext.ops()
        for c0 in range(0, C_tot, c_tile):
            c1 = min(C_tot, c0 + c_tile)
            nc = c1 - c0
            hc = h_c[c0:c1]
            rm_c = row_max[c0:c1]
            rs_c = row_sum[c0:c1]
            si_c = sparse_ids[c0:c1]
            sl_c = sparse_logits[c0:c1]
            for v0 in range(0, V, v_tile):
                v1 = min(V, v0 + v_tile)
                nv = v1 - v0
                lg_view = lg_buf_flat[: nc * nv].view(nc, nv)
                bf16_view = lg_bf16_flat[: nc * nv].view(nc, nv)
                _gemm_logits_tile(hc, lm_head[v0:v1], lg_view, bf16_view, deterministic)
                ops.loss_online_lse_tile(lg_view, rm_c, rs_c, si_c, sl_c, v0)

        lse, ce_vec, kd_vec, anc_vec = ops.loss_sparse_fwd(
            row_max, row_sum, labels_act, kd_ids, kd_lps, has_kd, anc_ids, anc_lps, has_anc, sparse_logits
        )

        if ctx.needs_input_grad[0]:
            ctx.save_for_backward(
                h_c, lm_head, row_max, row_sum, lse, labels_act,
                kd_ids, kd_lps, has_kd, anc_ids, anc_lps, has_anc, sparse_logits,
            )
            ctx.cfg = (v_tile, c_tile, deterministic)
        return ce_vec.sum(), kd_vec.sum(), anc_vec.sum()

    @staticmethod
    def backward(ctx, grad_ce, grad_kd, grad_anc):
        (
            h_c, lm_head, row_max, row_sum, lse, labels_act,
            kd_ids, kd_lps, has_kd, anc_ids, anc_lps, has_anc, sparse_logits,
        ) = ctx.saved_tensors
        v_tile, c_tile, deterministic = ctx.cfg

        ce_scale = float(grad_ce.item()) if grad_ce is not None else 0.0
        kd_scale = float(grad_kd.item()) if grad_kd is not None else 0.0
        anc_scale = float(grad_anc.item()) if grad_anc is not None else 0.0

        C_tot, H = h_c.shape
        V = lm_head.shape[0]
        dev = h_c.device
        if ce_scale == 0.0 and kd_scale == 0.0 and anc_scale == 0.0:
            return (torch.zeros_like(h_c),) + (None,) * 11

        ops = _ext.ops()
        c_q, uniq_ids, uniq_deltas, n_uniq = ops.loss_sparse_bwd_coeffs(
            row_max, row_sum, labels_act, kd_ids, kd_lps, has_kd, anc_ids, anc_lps, has_anc,
            sparse_logits, ce_scale, kd_scale, anc_scale
        )

        dh_f32 = torch.zeros((C_tot, H), dtype=torch.float32, device=dev)
        lg_buf_flat = torch.empty((min(C_tot, c_tile) * v_tile,), dtype=torch.float32, device=dev)
        dz_buf_flat = torch.empty((min(C_tot, c_tile) * v_tile,), dtype=torch.bfloat16, device=dev)
        dh_tmp_buf = None if deterministic else torch.empty((min(C_tot, c_tile), H), dtype=torch.bfloat16, device=dev)

        for c0 in range(0, C_tot, c_tile):
            c1 = min(C_tot, c0 + c_tile)
            nc = c1 - c0
            hc = h_c[c0:c1]
            lse_c = lse[c0:c1]
            cq_c = c_q[c0:c1]
            ui_c = uniq_ids[c0:c1]
            ud_c = uniq_deltas[c0:c1]
            nu_c = n_uniq[c0:c1]
            dh_c = dh_f32[c0:c1]
            dh_tmp_v = None if deterministic else dh_tmp_buf[:nc]
            for v0 in range(0, V, v_tile):
                v1 = min(V, v0 + v_tile)
                nv = v1 - v0
                lg_view = lg_buf_flat[: nc * nv].view(nc, nv)
                dz_view = dz_buf_flat[: nc * nv].view(nc, nv)
                # Reuse dz_view as temporary bf16 buffer during logits GEMM before overwriting with probs!
                _gemm_logits_tile(hc, lm_head[v0:v1], lg_view, dz_view, deterministic)
                ops.loss_bwd_probs_tile(lg_view, lse_c, cq_c, ui_c, ud_c, nu_c, dz_view, v0)
                _gemm_dh_accum(dz_view, lm_head[v0:v1], dh_c, dh_tmp_v, deterministic)

        return (dh_f32.to(h_c.dtype),) + (None,) * 11


def fused_lm_head_loss(
    h: torch.Tensor,
    lm_head: torch.Tensor,
    labels: torch.Tensor,
    kd: Optional[Tuple[torch.Tensor, torch.Tensor, torch.Tensor]] = None,
    anchor: Optional[Tuple[torch.Tensor, torch.Tensor, torch.Tensor]] = None,
    deterministic: bool = False,
    v_tile: int = 4096,
    c_tile: int = 512,
):
    """Fused K3 output-layer + loss skipping all inactive positions.

    Args:
      h:        [T, H] bf16 hidden states
      lm_head:  [V, H] bf16 frozen output projection
      labels:   [T] int64/int32 (-100 = ignored)
      kd:       optional (pos [K], ids [K, 20], lps [K, 20])
      anchor:   optional (pos [A], ids [A, 16], lps [A, 16]) — stock-anchor top-16 KL targets

    Returns:
      (ce_sum, kd_sum) if anchor is None else (ce_sum, kd_sum, anc_sum)
    """
    T = h.shape[0]
    dev = h.device
    active = labels != -100

    kd_mask_full = None
    if kd is not None and kd[0].numel() > 0:
        kd_mask_full = torch.zeros(T, dtype=torch.bool, device=dev)
        kd_mask_full[kd[0]] = True
        active = active | kd_mask_full

    anc_mask_full = None
    if anchor is not None and anchor[0].numel() > 0:
        anc_mask_full = torch.zeros(T, dtype=torch.bool, device=dev)
        anc_mask_full[anchor[0]] = True
        active = active | anc_mask_full

    active_idx = active.nonzero(as_tuple=False).squeeze(-1)
    if active_idx.numel() == 0:
        zero = h.new_zeros((), dtype=torch.float32) + (h.sum().float() * 0.0 if h.requires_grad else 0.0)
        return (zero, zero) if anchor is None else (zero, zero, zero)

    C = active_idx.numel()
    # Map full-pack position -> compact index in [0, C)
    pos_to_act = torch.full((T,), -1, dtype=torch.long, device=dev)
    pos_to_act[active_idx] = torch.arange(C, dtype=torch.long, device=dev)

    h_act = h.index_select(0, active_idx)
    labels_act = labels.index_select(0, active_idx).to(torch.int32)

    kd_ids_c = kd_lps_c = has_kd_c = None
    if kd is not None and kd[0].numel() > 0:
        kp, ki, kl = kd
        kd_act_idx = pos_to_act[kp]
        kd_ids_c = torch.zeros((C, MAX_KD), dtype=torch.int32, device=dev)
        kd_lps_c = torch.full((C, MAX_KD), float("-inf"), dtype=torch.float32, device=dev)
        has_kd_c = torch.zeros((C,), dtype=torch.uint8, device=dev)
        kd_ids_c[kd_act_idx] = ki.to(torch.int32)
        kd_lps_c[kd_act_idx] = kl.to(torch.float32)
        has_kd_c[kd_act_idx] = 1

    anc_ids_c = anc_lps_c = has_anc_c = None
    if anchor is not None and anchor[0].numel() > 0:
        ap, ai, al = anchor
        anc_act_idx = pos_to_act[ap]
        anc_ids_c = torch.zeros((C, MAX_ANC), dtype=torch.int32, device=dev)
        anc_lps_c = torch.full((C, MAX_ANC), float("-inf"), dtype=torch.float32, device=dev)
        has_anc_c = torch.zeros((C,), dtype=torch.uint8, device=dev)
        anc_ids_c[anc_act_idx] = ai.to(torch.int32)
        anc_lps_c[anc_act_idx] = al.to(torch.float32)
        has_anc_c[anc_act_idx] = 1

    ce, kl_val, anc_val = _FusedLmHeadLossFn.apply(
        h_act, lm_head, labels_act, kd_ids_c, kd_lps_c, has_kd_c,
        anc_ids_c, anc_lps_c, has_anc_c, v_tile, c_tile, deterministic
    )
    if anchor is None:
        return ce, kl_val
    return ce, kl_val, anc_val


def fused_pack_loss(m, ids, labels, kd, seg, grad=True, zero_msg=False, T=None, anchor=None, deterministic=False):
    """Drop-in replacement for train.py pack_loss using K3 fused vocab-tiled lm_head + loss."""
    if hasattr(m, "make_ctx"):
        ctx = m.make_ctx(seg, "cuda")
    else:
        import model as M  # local import to avoid cycle
        ctx = M.Ctx(seg, "cuda")
    h = m.hidden(ids, ctx, T=T, grad=grad, zero_msg=zero_msg)[0]
    if grad and torch.is_grad_enabled():
        return fused_lm_head_loss(h, m.lm_head, labels, kd=kd, anchor=anchor, deterministic=deterministic)
    with torch.no_grad():
        return fused_lm_head_loss(h, m.lm_head, labels, kd=kd, anchor=anchor, deterministic=deterministic)
