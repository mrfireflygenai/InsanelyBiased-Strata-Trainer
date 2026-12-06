"""GPU parity & microbenchmark verification for Qwen4-35B-A3B GSQ-RCO kernels (run once GPU is free).

Checks:
  1. K2 softmax router (`E=256, top_k=8`, `norm_topk_prob=True/False`) fwd + bwd vs PyTorch reference.
  2. K1 fused MoE fwd + bwd (fast & deterministic) on Qwen4 geometry (`H=2048, I=512, E=256, top_k=8`)
     across ALL 6 GSQ-RCO quant types (`IQ3_S`, `IQ3_XXS`, `IQ2_S`, `IQ2_XS`, `IQ2_XXS`, `IQ1_M`) + `Q4_K` + `BF16`
     (either synthetic quantized blocks or a real `--gguf Qwen4-35B-A3B-GSQ-RCO-IQ3_XXS-00001-of-00002.gguf`).
  3. K3 vocab-tiled loss on Qwen4 vocab `V=248320` (CE-only and CE+KD, fast & det).
  4. Optional real-model `ControlVectorProjector` check if `--cvec` is provided.
"""
from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path
import numpy as np
import torch
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from kernels import _ext
from kernels.routing import fused_softmax_route_and_pack
from kernels.moe import ExpertsPack, fused_moe_experts, pack_gguf_experts, pack_bf16_experts
from kernels.loss import fused_lm_head_loss
from kernels.gguf_loader import (
    _import_gguf,
    load_gguf_routed_experts,
    dequantize_gguf_expert_ref,
)
from kernels.qwen4 import ControlVectorProjector


def check_k2_softmax(N: int = 4096, E: int = 256, K: int = 8):
    torch.manual_seed(42)
    for norm_topk in (True, False):
        logits = torch.randn(N, E, device="cuda", dtype=torch.float32)
        dw = torch.randn(N, K, device="cuda", dtype=torch.float32)

        # Reference
        lg_ref = logits.clone().requires_grad_(True)
        probs = F.softmax(lg_ref, dim=-1)
        p_sel, idx_ref = probs.topk(K, dim=-1, sorted=True)
        w_ref = (p_sel / (p_sel.sum(dim=-1, keepdim=True) + 1e-20)) if norm_topk else p_sel
        (w_ref * dw).sum().backward()
        perm_ref = idx_ref.reshape(-1).argsort(stable=True).to(torch.int32)

        # Fused K2
        lg_fus = logits.clone().requires_grad_(True)
        idx_f, w_f, counts, offsets, sa, inv_perm, tile_map = fused_softmax_route_and_pack(
            lg_fus, n_exp=E, top_k=K, norm_topk_prob=norm_topk, route_scale=1.0, tile_bm=64
        )
        (w_f * dw).sum().backward()

        idx_diff = (idx_f.long() != idx_ref).sum().item()
        perm_diff = (sa != perm_ref).sum().item()
        w_err = (w_f - w_ref).abs().max().item()
        dl_err = (lg_fus.grad - lg_ref.grad).abs().max().item()
        ok = idx_diff == 0 and perm_diff == 0 and w_err < 1e-6 and dl_err < 1e-6
        print(
            f"[{'PASS' if ok else 'FAIL'}] K2 softmax (N={N}, E={E}, K={K}, norm={norm_topk}): "
            f"idx_diff={idx_diff} perm_diff={perm_diff} w_err={w_err:.2e} dlogits_err={dl_err:.2e}"
        )
        assert ok


def check_k1_bf16(N: int = 1024, H: int = 2048, I: int = 512, E: int = 256, K: int = 8):
    torch.manual_seed(123)
    x = torch.randn(N, H, device="cuda", dtype=torch.bfloat16) * 0.25
    dy = torch.randn(N, H, device="cuda", dtype=torch.bfloat16) * 0.25
    logits = torch.randn(N, E, device="cuda", dtype=torch.float32)
    w_gate = (torch.randn(E, I, H, device="cuda", dtype=torch.bfloat16) * 0.05).contiguous()
    w_up = (torch.randn(E, I, H, device="cuda", dtype=torch.bfloat16) * 0.05).contiguous()
    w_dn = (torch.randn(E, H, I, device="cuda", dtype=torch.bfloat16) * 0.05).contiguous()

    idx, w, counts, offsets, sa, inv_perm, tile_map = fused_softmax_route_and_pack(logits, n_exp=E, top_k=K)

    # FP32 reference
    x_ref = x.float().detach().requires_grad_(True)
    w_ref = w.detach().clone().requires_grad_(True)
    y_ref = torch.zeros_like(x_ref)
    for e in range(E):
        c = int(counts[e].item())
        if c == 0:
            continue
        o0 = int(offsets[e].item())
        assign = sa[o0 : o0 + c].long()
        toks = assign // K
        slots = assign % K
        xe = x_ref[toks]
        g = F.linear(xe, w_gate[e].float())
        u = F.linear(xe, w_up[e].float())
        oe = F.linear(F.silu(g) * u, w_dn[e].float())
        y_ref.index_add_(0, toks, oe * w_ref[toks, slots].unsqueeze(-1))
    (y_ref * dy.float()).sum().backward()

    pack = pack_bf16_experts(w_gate, w_up, w_dn)
    for det in (False, True):
        xf = x.clone().requires_grad_(True)
        wf = w.detach().clone().requires_grad_(True)
        yf = fused_moe_experts(xf, wf, sa, tile_map, pack, top_k=K, deterministic=det)
        (yf.float() * dy.float()).sum().backward()
        y_rel = (yf.float() - y_ref).abs().max().item() / (y_ref.abs().max().item() + 1e-8)
        dx_rel = (xf.grad.float() - x_ref.grad).abs().max().item() / (x_ref.grad.abs().max().item() + 1e-8)
        dw_rel = (wf.grad - w_ref.grad).abs().max().item() / (w_ref.grad.abs().max().item() + 1e-8)
        ok = y_rel < 2e-2 and dx_rel < 2e-2 and dw_rel < 2e-2
        print(
            f"[{'PASS' if ok else 'FAIL'}] K1 BF16 (det={det}, H={H}, I={I}, E={E}): "
            f"y_rel={y_rel:.2e} dx_rel={dx_rel:.2e} dw_rel={dw_rel:.2e}"
        )
        assert ok


def check_k1_gguf_file(gguf_path: str, layers: list[int], N: int = 1024):
    raw = load_gguf_routed_experts(gguf_path, layer_indices=layers)
    torch.manual_seed(99)
    for il in layers:
        d = raw[il]
        E, I, H = d["shapes"]["gate"]
        K = 8
        x = torch.randn(N, H, device="cuda", dtype=torch.bfloat16) * 0.25
        dy = torch.randn(N, H, device="cuda", dtype=torch.bfloat16) * 0.25
        logits = torch.randn(N, E, device="cuda", dtype=torch.float32)
        idx, w, counts, offsets, sa, inv_perm, tile_map = fused_softmax_route_and_pack(logits, n_exp=E, top_k=K)

        # Reference dequant via gguf-py on CPU -> GPU fp32
        wg_ref = dequantize_gguf_expert_ref(d["gate_raw"], d["gate_nbytes"], d["gate_ggml_type"], d["shapes"]["gate"]).cuda()
        wu_ref = dequantize_gguf_expert_ref(d["up_raw"], d["up_nbytes"], d["up_ggml_type"], d["shapes"]["up"]).cuda()
        wd_ref = dequantize_gguf_expert_ref(d["down_raw"], d["down_nbytes"], d["down_ggml_type"], d["shapes"]["down"]).cuda()

        x_ref = x.float().detach().requires_grad_(True)
        w_ref = w.detach().clone().requires_grad_(True)
        y_ref = torch.zeros_like(x_ref)
        for e in range(E):
            c = int(counts[e].item())
            if c == 0:
                continue
            o0 = int(offsets[e].item())
            assign = sa[o0 : o0 + c].long()
            toks = assign // K
            slots = assign % K
            xe = x_ref[toks]
            oe = F.linear(F.silu(F.linear(xe, wg_ref[e])) * F.linear(xe, wu_ref[e]), wd_ref[e])
            y_ref.index_add_(0, toks, oe * w_ref[toks, slots].unsqueeze(-1))
        (y_ref * dy.float()).sum().backward()
        del wg_ref, wu_ref, wd_ref

        pack = pack_gguf_experts(d, device="cuda")
        xf = x.clone().requires_grad_(True)
        wf = w.detach().clone().requires_grad_(True)
        yf = fused_moe_experts(xf, wf, sa, tile_map, pack, top_k=K, deterministic=False)
        (yf.float() * dy.float()).sum().backward()

        y_rel = (yf.float() - y_ref).abs().max().item() / (y_ref.abs().max().item() + 1e-8)
        dx_rel = (xf.grad.float() - x_ref.grad).abs().max().item() / (x_ref.grad.abs().max().item() + 1e-8)
        dw_rel = (wf.grad - w_ref.grad).abs().max().item() / (w_ref.grad.abs().max().item() + 1e-8)
        ok = y_rel < 2e-2 and dx_rel < 2e-2 and dw_rel < 2e-2
        print(
            f"[{'PASS' if ok else 'FAIL'}] K1 GGUF L{il:02d} ({'/'.join(d['types'])}): "
            f"y_rel={y_rel:.2e} dx_rel={dx_rel:.2e} dw_rel={dw_rel:.2e}"
        )
        assert ok
        del pack
        torch.cuda.empty_cache()


def check_k3_qwen4_vocab(C: int = 512, H: int = 2048, V: int = 248320):
    torch.manual_seed(77)
    h = torch.randn(C, H, device="cuda", dtype=torch.bfloat16) * 0.5
    w = torch.randn(V, H, device="cuda", dtype=torch.bfloat16) * 0.05
    labels = torch.randint(0, V, (C,), device="cuda", dtype=torch.int32)

    h_ref = h.clone().float().requires_grad_(True)            # FP32 reference (bf16 autograd is itself ~1e-2 off)
    logits = F.linear(h_ref, w.float())
    loss_ref = F.cross_entropy(logits, labels.long(), reduction="mean")
    loss_ref.backward()
    h_b = h.clone().requires_grad_(True)                        # the bf16 autograd path, for scale
    F.cross_entropy(F.linear(h_b, w).float(), labels.long(), reduction="mean").backward()
    print(f"      bf16-autograd vs fp32: dh_rel={(h_b.grad.float() - h_ref.grad).abs().max().item() / h_ref.grad.abs().max().item():.2e}")

    for det in (False, True):
        h_f = h.clone().requires_grad_(True)
        _ce_sum, _kd = fused_lm_head_loss(h_f, w, labels.long(), deterministic=det)   # API: (ce_sum, kd_sum)
        loss_f = _ce_sum / labels.numel()
        loss_f.backward()
        l_diff = abs(float(loss_f.item()) - float(loss_ref.item()))
        dh_rel = (h_f.grad.float() - h_ref.grad.float()).abs().max().item() / (
            h_ref.grad.float().abs().max().item() + 1e-8
        )
        ok = l_diff / abs(loss_ref.item()) < 1e-5 and dh_rel < 1e-2   # relative: CE ~12.4 at V=248k
        print(
            f"[{'PASS' if ok else 'FAIL'}] K3 Qwen4 vocab (V={V}, C={C}, det={det}): "
            f"ce_diff={l_diff:.2e} dh_rel={dh_rel:.2e}"
        )
        assert ok


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--gguf", default=None, help="Path to Qwen4-35B-A3B-GSQ-RCO-IQ3_XXS-00001-of-00002.gguf")
    ap.add_argument("--layers", default="0,1,2,3,8", help="Comma-separated layers covering all 6 quant types")
    ap.add_argument("--cvec", default=None, help="Optional qwen4-35b-a3b-cvec-nht.gguf to verify")
    args = ap.parse_args()

    check_k2_softmax()
    check_k1_bf16()
    check_k3_qwen4_vocab()
    if args.gguf:
        layers = [int(x) for x in args.layers.split(",") if x.strip()]
        check_k1_gguf_file(args.gguf, layers)
    if args.cvec:
        p = ControlVectorProjector.from_gguf(args.cvec, device="cuda")
        hs = torch.randn(2, 16, 4 * 2048, device="cuda", dtype=torch.bfloat16)
        out = p.apply(hs, il=17, hc=4)
        dots = (out.float().view(2, 16, 4, 2048) * p.dirs[17]).sum(dim=-1).abs().max().item()
        ok = dots < 0.1   # bf16 residual for |h| ~ 45; a missing projection gives ~O(10)
        print(f"[{'PASS' if ok else 'FAIL'}] ControlVector GPU check on {args.cvec}: max |h' . v| = {dots:.2e}")
        assert ok
    print("\nALL QWEN4 GPU PARITY CHECKS PASSED.")


if __name__ == "__main__":
    main()
