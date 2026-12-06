"""K2: GPU group-limited top-k routing, deterministic stable permutation, tile map, and analytical backward."""
from __future__ import annotations

import torch
from . import _ext


class _FusedRouteFn(torch.autograd.Function):
    @staticmethod
    def forward(
        ctx,
        logits: torch.Tensor,
        expert_bias: torch.Tensor,
        n_exp: int,
        top_k: int,
        n_group: int,
        topk_group: int,
        route_scale: float,
        tile_bm: int,
    ):
        idx, w, scores_sel, counts, offsets, sorted_assign, inv_perm, tile_map = _ext.ops().route_fwd(
            logits.contiguous(),
            expert_bias.contiguous(),
            n_exp,
            top_k,
            n_group,
            topk_group,
            route_scale,
            tile_bm,
        )
        ctx.save_for_backward(idx, w, scores_sel)
        ctx.n_exp = n_exp
        ctx.route_scale = route_scale
        ctx.mark_non_differentiable(idx, counts, offsets, sorted_assign, inv_perm, tile_map)
        return idx, w, counts, offsets, sorted_assign, inv_perm, tile_map

    @staticmethod
    def backward(ctx, _didx, dw, *_unused):
        if dw is None:
            return (None,) * 8
        idx, w, scores_sel = ctx.saved_tensors
        dlogits = _ext.ops().route_bwd(
            dw.contiguous(), idx, w, scores_sel, ctx.n_exp, ctx.route_scale
        )
        return dlogits, None, None, None, None, None, None, None


def fused_route_and_pack(
    logits: torch.Tensor,
    expert_bias: torch.Tensor,
    n_exp: int = 128,
    top_k: int = 8,
    n_group: int = 8,
    topk_group: int = 4,
    route_scale: float = 2.5,
    tile_bm: int = 64,
):
    """Route [N, 128] fp32 logits on GPU with zero host syncs.

    Returns (idx [N,8] int32, w [N,8] fp32, counts [128] int32, offsets [129] int32,
             sorted_assign [8*N] int32, inv_perm [8*N] int32, tile_map [max_tiles, 3] int32).
    """
    return _FusedRouteFn.apply(
        logits, expert_bias, n_exp, top_k, n_group, topk_group, route_scale, tile_bm
    )


class _FusedSoftmaxRouteFn(torch.autograd.Function):
    @staticmethod
    def forward(
        ctx,
        logits: torch.Tensor,
        n_exp: int,
        top_k: int,
        norm_topk_prob: bool,
        route_scale: float,
        tile_bm: int,
    ):
        idx, w, probs_sel, counts, offsets, sorted_assign, inv_perm, tile_map = _ext.ops().route_softmax_fwd(
            logits.contiguous(),
            n_exp,
            top_k,
            norm_topk_prob,
            route_scale,
            tile_bm,
        )
        ctx.save_for_backward(logits, idx, w, probs_sel)
        ctx.n_exp = n_exp
        ctx.norm_topk_prob = norm_topk_prob
        ctx.route_scale = route_scale
        ctx.mark_non_differentiable(idx, counts, offsets, sorted_assign, inv_perm, tile_map)
        return idx, w, counts, offsets, sorted_assign, inv_perm, tile_map

    @staticmethod
    def backward(ctx, _didx, dw, *_unused):
        if dw is None:
            return (None,) * 6
        logits, idx, w, probs_sel = ctx.saved_tensors
        dlogits = _ext.ops().route_softmax_bwd(
            logits.contiguous(),
            dw.contiguous(),
            idx,
            w,
            probs_sel,
            ctx.n_exp,
            ctx.norm_topk_prob,
            ctx.route_scale,
        )
        return dlogits, None, None, None, None, None


def fused_softmax_route_and_pack(
    logits: torch.Tensor,
    n_exp: int = 256,
    top_k: int = 8,
    norm_topk_prob: bool = True,
    route_scale: float = 1.0,
    tile_bm: int = 64,
):
    """Softmax top-k router (e.g. Qwen4-35B-A3B: E=256, top_k=8) on GPU with zero host syncs.

    Returns (idx [N,top_k] int32, w [N,top_k] fp32, counts [E] int32, offsets [E+1] int32,
             sorted_assign [N*top_k] int32, inv_perm [N*top_k] int32, tile_map [max_tiles, 3] int32).
    """
    return _FusedSoftmaxRouteFn.apply(logits, n_exp, top_k, norm_topk_prob, route_scale, tile_bm)
