"""Qwen4-35B-A3B (`qwen4exp` / GSQ-RCO) training integration for `strata_train` CUDA kernels.

Provides:
  - `Qwen4StagingPool`: shared reusable GPU staging buffer for CPU-pinned offloaded expert layers
    so 40-layer Qwen4-35B-A3B GSQ-RCO (~14.0 GB GPU trunk) trains comfortably on a 16 GB GPU.
  - `Qwen4FusedMoEBlock`: drop-in replacement for Qwen4's routed + sigmoid-gated shared expert
    supporting all 6 GSQ-RCO quant types (IQ3_S, IQ3_XXS, IQ2_S, IQ2_XS, IQ2_XXS, IQ1_M),
    plus Q4_K, Q6_K, Q8_0, INT8_ROW, and native BF16 (for H200).
  - `ControlVectorProjector`: exact PyTorch mirror of `strata::kernels::cvec_apply` (`project` & `add`).
  - `patch_qwen4_model_with_gguf`: patches an `EnSaneQwen4` / `Qwen4MoeForCausalLM` instance in-place
    to use fused K1/K2 MoE and K3 vocab-tiled loss (248,320 vocab).
"""
from __future__ import annotations

from pathlib import Path
from typing import Dict, Iterable, Optional, Sequence, Tuple
import torch
import torch.nn as nn
import torch.nn.functional as F

from . import _ext
from .gguf_loader import load_gguf_routed_experts, load_gguf_control_vector
from .moe import ExpertsPack, pack_gguf_experts, pack_bf16_experts, fused_moe_experts
from .routing import fused_softmax_route_and_pack
from .loss import fused_lm_head_loss


class Qwen4StagingPool:
    """Reusable GPU staging buffer for streaming CPU-pinned GGUF expert layers on 16 GB cards."""

    def __init__(self, max_gate_bytes: int, max_up_bytes: int, max_dn_bytes: int, device: torch.device | str = "cuda"):
        self.device = torch.device(device)
        self.gate_buf = torch.empty((max_gate_bytes,), dtype=torch.uint8, device=self.device)
        self.up_buf = torch.empty((max_up_bytes,), dtype=torch.uint8, device=self.device) if max_up_bytes > 0 else None
        self.dn_buf = torch.empty((max_dn_bytes,), dtype=torch.uint8, device=self.device)

    @classmethod
    def from_experts(cls, experts_by_layer: Dict[int, ExpertsPack], offload_layers: Iterable[int], device="cuda"):
        off = [experts_by_layer[il] for il in offload_layers if il in experts_by_layer]
        if not off:
            return None
        mg = max(p.w_gate.numel() * p.w_gate.element_size() for p in off)
        mu = max((0 if p.w_up is None else p.w_up.numel() * p.w_up.element_size()) for p in off)
        md = max(p.w_dn.numel() * p.w_dn.element_size() for p in off)
        return cls(mg, mu, md, device=device)

    def stage(self, pack: ExpertsPack) -> ExpertsPack:
        if pack.w_gate.is_cuda and (pack.w_up is None or pack.w_up.is_cuda) and pack.w_dn.is_cuda:
            return pack
        def _stage_weight(src: torch.Tensor, buf: torch.Tensor) -> torch.Tensor:
            if src.is_cuda:
                return src
            dst = buf[: src.numel()].view(src.dtype)
            dst.copy_(src.reshape(-1), non_blocking=True)
            return dst

        def _stage_scale(src: Optional[torch.Tensor]) -> Optional[torch.Tensor]:
            if src is None or src.is_cuda:
                return src
            return src.to(self.device, non_blocking=True)

        g = _stage_weight(pack.w_gate, self.gate_buf)
        u = None if pack.w_up is None else _stage_weight(pack.w_up, self.up_buf)
        d = _stage_weight(pack.w_dn, self.dn_buf)
        return ExpertsPack(
            w_gate=g,
            w_up=u,
            s_gate=_stage_scale(pack.s_gate),
            s_up=_stage_scale(pack.s_up),
            w_dn=d,
            s_dn=_stage_scale(pack.s_dn),
            gate_fmt=pack.gate_fmt,
            up_fmt=pack.up_fmt,
            dn_fmt=pack.dn_fmt,
            H=pack.H,
            I=pack.I,
            E=pack.E,
        )


class _OffloadedFusedMoEExpertsFn(torch.autograd.Function):
    """Same as `_FusedMoEExpertsFn` but stages CPU-pinned GGUF weights on-demand during forward AND backward."""

    @staticmethod
    def forward(
        ctx,
        x2: torch.Tensor,
        w_route: torch.Tensor,
        sorted_assign: torch.Tensor,
        tile_map: torch.Tensor,
        cpu_pack: ExpertsPack,
        staging: Qwen4StagingPool,
        top_k: int,
        deterministic: bool,
    ):
        gpu_pack = staging.stage(cpu_pack)
        save_ab = bool(ctx.needs_input_grad[0] or ctx.needs_input_grad[1])
        y, ab = _ext.ops().moe_fwd(
            x2.contiguous(),
            gpu_pack.w_gate,
            gpu_pack.w_up,
            gpu_pack.s_gate,
            gpu_pack.s_up,
            gpu_pack.w_dn,
            gpu_pack.s_dn,
            gpu_pack.gate_fmt,
            gpu_pack.up_fmt,
            gpu_pack.dn_fmt,
            w_route.contiguous(),
            sorted_assign,
            tile_map,
            gpu_pack.H,
            gpu_pack.I,
            gpu_pack.E,
            top_k,
            save_ab,
            deterministic,
        )
        if save_ab:
            ctx.save_for_backward(ab, w_route, sorted_assign, tile_map)
            ctx.cpu_pack = cpu_pack
            ctx.staging = staging
            ctx.top_k = top_k
            ctx.deterministic = deterministic
        return y

    @staticmethod
    def backward(ctx, dy: torch.Tensor):
        ab, w_route, sorted_assign, tile_map = ctx.saved_tensors
        gpu_pack = ctx.staging.stage(ctx.cpu_pack)
        dx, dw = _ext.ops().moe_bwd(
            dy.contiguous(),
            ab,
            gpu_pack.w_gate,
            gpu_pack.w_up,
            gpu_pack.s_gate,
            gpu_pack.s_up,
            gpu_pack.w_dn,
            gpu_pack.s_dn,
            gpu_pack.gate_fmt,
            gpu_pack.up_fmt,
            gpu_pack.dn_fmt,
            w_route,
            sorted_assign,
            tile_map,
            gpu_pack.H,
            gpu_pack.I,
            gpu_pack.E,
            ctx.top_k,
            ctx.deterministic,
        )
        return dx, dw, None, None, None, None, None, None


class Qwen4FusedMoEBlock(nn.Module):
    """Drop-in fused Qwen4 MoE block: K2(softmax E=256, top_k=8) + K1 experts + sigmoid-gated shared expert."""

    def __init__(
        self,
        router_weight: torch.Tensor,
        experts: ExpertsPack,
        shared_expert: Optional[nn.Module] = None,
        shared_expert_gate: Optional[nn.Module] = None,
        staging: Optional[Qwen4StagingPool] = None,
        top_k: int = 8,
        norm_topk_prob: bool = True,
        route_scale: float = 1.0,
        deterministic: bool = False,
    ):
        super().__init__()
        self.register_buffer("router_weight", router_weight.detach().float().contiguous(), persistent=False)
        self.experts = experts
        self.shared_expert = shared_expert
        self.shared_expert_gate = shared_expert_gate
        self.staging = staging
        self.top_k = int(top_k)
        self.norm_topk_prob = bool(norm_topk_prob)
        self.route_scale = float(route_scale)
        self.deterministic = bool(deterministic)
        self.logit_delta = None  # optional callable(x2) -> [N, E] for router LoRA

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        orig_shape = x.shape
        H = orig_shape[-1]
        x2 = x.reshape(-1, H)
        logits = F.linear(x2.float(), self.router_weight)
        if self.logit_delta is not None:
            logits = logits + (self.logit_delta(x2) if callable(self.logit_delta) else self.logit_delta)

        _idx, w, _counts, _offsets, sorted_assign, _inv_perm, tile_map = fused_softmax_route_and_pack(
            logits,
            n_exp=self.experts.E,
            top_k=self.top_k,
            norm_topk_prob=self.norm_topk_prob,
            route_scale=self.route_scale,
            tile_bm=64,
        )
        if not self.experts.w_gate.is_cuda:
            assert self.staging is not None, "CPU-offloaded Qwen4 experts require a Qwen4StagingPool"
            y = _OffloadedFusedMoEExpertsFn.apply(
                x2.to(torch.bfloat16),
                w,
                sorted_assign,
                tile_map,
                self.experts,
                self.staging,
                self.top_k,
                self.deterministic,
            )
        else:
            y = fused_moe_experts(
                x2.to(torch.bfloat16),
                w,
                sorted_assign,
                tile_map,
                self.experts,
                top_k=self.top_k,
                deterministic=self.deterministic,
            )

        if self.shared_expert is not None:
            sh = self.shared_expert(x2)
            if self.shared_expert_gate is not None:
                sh = torch.sigmoid(self.shared_expert_gate(x2)) * sh
            y = y + sh.to(y.dtype)

        return y.view(orig_shape).to(x.dtype)


class ControlVectorProjector(nn.Module):
    """Exact PyTorch mirror of `strata::kernels::cvec_apply` (project & add modes on 4-stream HC or 1-stream)."""

    def __init__(
        self,
        dirs: torch.Tensor,
        scales: torch.Tensor,
        mode: str = "project",
        first: int = 1,
        last: int = 39,
        enabled: bool = True,
    ):
        super().__init__()
        assert mode in ("project", "add")
        self.register_buffer("dirs", dirs.float().contiguous(), persistent=False)
        self.register_buffer("scales", scales.float().contiguous(), persistent=False)
        self.mode = mode
        self.first = int(first)
        self.last = int(last)
        self.enabled = bool(enabled)

    @classmethod
    def from_gguf(
        cls,
        path: str | Path,
        n_layers: int = 40,
        n_embd: int = 2048,
        scale: float = 1.0,
        mode: str = "project",
        layer_range: Tuple[int, int] = (1, 39),
        device="cpu",
    ) -> "ControlVectorProjector":
        info = load_gguf_control_vector(
            path, n_layers=n_layers, n_embd=n_embd, scale=scale, mode=mode, layer_range=layer_range
        )
        return cls(
            dirs=info["dirs"].to(device),
            scales=info["scales"].to(device),
            mode=info["mode"],
            first=info["first"],
            last=info["last"],
        )

    def covers(self, il: int) -> bool:
        return self.enabled and self.first <= il <= self.last and float(self.scales[il].item()) != 0.0

    def apply(self, hs: torch.Tensor, il: int, hc: int = 4) -> torch.Tensor:
        """Apply layer `il` steering to `hs` of shape [..., hc * H] or [..., H] in fp32 (matching cvec.cu)."""
        if not self.covers(il):
            return hs
        orig_dtype = hs.dtype
        orig_shape = hs.shape
        H = self.dirs.shape[1]
        v = self.dirs[il]
        s = self.scales[il]
        x = hs.float().view(*orig_shape[:-1], hc, H) if orig_shape[-1] == hc * H else hs.float()
        if self.mode == "project":
            dot = (x * v).sum(dim=-1, keepdim=True) * s
            x = x - dot * v
        else:
            x = x + v
        return x.view(orig_shape).to(orig_dtype)


def estimate_qwen4_vram_plan(
    gguf_experts: Dict[int, Dict],
    vram_budget_gb: float = 13.5,
    dense_overhead_gb: float = 2.2,
    prefer_resident_range: Tuple[int, int] = (12, 28),
) -> Tuple[list[int], list[int], Dict[str, float]]:
    """Choose which Qwen4 expert layers stay resident in VRAM vs stream from pinned CPU RAM.

    Prioritizes keeping the looped core `[12, 28)` in VRAM first (run twice per step), then fills
    outward from the core up to `vram_budget_gb - dense_overhead_gb`.
    """
    layer_bytes = {
        il: int(d["gate_nbytes"]) + int(d.get("up_nbytes", 0)) + int(d["down_nbytes"])
        for il, d in gguf_experts.items()
    }
    budget_bytes = max(0, int((vram_budget_gb - dense_overhead_gb) * (1024**3)))
    c0, c1 = prefer_resident_range
    core = [il for il in sorted(layer_bytes) if c0 <= il < c1]
    outer = sorted([il for il in layer_bytes if il not in core], key=lambda il: min(abs(il - c0), abs(il - (c1 - 1))))

    resident: list[int] = []
    offload: list[int] = []
    used = 0
    # Reserve space for one staging pool if any layer spills.
    max_layer = max(layer_bytes.values()) if layer_bytes else 0
    total_all = sum(layer_bytes.values())
    eff_budget = budget_bytes if total_all <= budget_bytes else max(0, budget_bytes - max_layer)

    for il in core + outer:
        b = layer_bytes[il]
        if used + b <= eff_budget:
            resident.append(il)
            used += b
        else:
            offload.append(il)

    resident.sort()
    offload.sort()
    summary = {
        "total_experts_gb": total_all / (1024**3),
        "resident_experts_gb": used / (1024**3),
        "offload_experts_gb": (total_all - used) / (1024**3),
        "staging_gb": (max_layer / (1024**3)) if offload else 0.0,
        "n_resident": float(len(resident)),
        "n_offload": float(len(offload)),
    }
    return resident, offload, summary


def patch_qwen4_model_with_gguf(
    model: nn.Module,
    gguf_path: str | Path,
    device: str = "cuda",
    offload_layers: Optional[Sequence[int]] = None,
    vram_budget_gb: Optional[float] = None,
    deterministic: bool = False,
    cvec_path: Optional[str | Path] = None,
    cvec_mode: str = "project",
    cvec_range: Tuple[int, int] = (1, 39),
    cvec_scale: float = 1.0,
) -> Dict[str, object]:
    """Patch an `EnSaneQwen4` or `Qwen4MoeForCausalLM` instance in-place to use native GGUF K1/K2 experts + K3 loss.

    Expects `model.text.layers` (EnSaneQwen4) or `model.model.layers` (HF Qwen4MoeForCausalLM).
    """
    text = getattr(model, "text", getattr(model, "model", model))
    layers = text.layers
    n_layers = len(layers)
    raw = load_gguf_routed_experts(gguf_path, layer_indices=range(n_layers), pin_memory=True)

    if offload_layers is None:
        if vram_budget_gb is not None:
            resident, off_list, plan = estimate_qwen4_vram_plan(raw, vram_budget_gb=vram_budget_gb)
        else:
            resident, off_list = list(range(n_layers)), []
            plan = {"n_resident": float(n_layers), "n_offload": 0.0}
    else:
        off_set = set(offload_layers)
        resident = [il for il in range(n_layers) if il not in off_set]
        off_list = sorted(off_set)
        plan = {"n_resident": float(len(resident)), "n_offload": float(len(off_list))}

    off_set = set(off_list)
    packs: Dict[int, ExpertsPack] = {}
    for il in range(n_layers):
        packs[il] = pack_gguf_experts(raw[il], device="cpu" if il in off_set else device)

    staging = Qwen4StagingPool.from_experts(packs, off_list, device=device)

    for il in range(n_layers):
        mlp = layers[il].mlp
        router_w = mlp.gate.weight.detach()
        sh_exp = getattr(mlp, "shared_expert", None)
        sh_gate = getattr(mlp, "shared_expert_gate", None)
        layers[il].mlp = Qwen4FusedMoEBlock(
            router_weight=router_w.to(device),
            experts=packs[il],
            shared_expert=sh_exp,
            shared_expert_gate=sh_gate,
            staging=staging,
            top_k=8,
            norm_topk_prob=True,
            route_scale=1.0,
            deterministic=deterministic,
        )

    cvec = None
    if cvec_path is not None:
        H = packs[0].H
        cvec = ControlVectorProjector.from_gguf(
            cvec_path, n_layers=n_layers, n_embd=H, scale=cvec_scale, mode=cvec_mode, layer_range=cvec_range, device=device
        )
        model.cvec_projector = cvec

    return {"resident": resident, "offload": off_list, "plan": plan, "staging": staging, "cvec": cvec}
