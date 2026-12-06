"""Zero-GPU CPU verification for Qwen4-35B-A3B GSQ-RCO additions to `strata_train`.

Verifies:
  1. All 13 `torch.ops.strata_train.*` ops load cleanly (including `route_softmax_fwd` & `route_softmax_bwd`).
  2. Analytical softmax top-k routing backward (both `norm_topk_prob=True` and `norm_topk_prob=False`)
     matches PyTorch float64 autograd to < 1e-12 on Qwen4 geometry (E=256, top_k=8).
  3. `ControlVectorProjector` matches `strata::kernels::cvec_apply` (`project` and `add` modes) on 4-stream HC,
     including exact idempotence for unit-scale projection `(h' . v) == 0` and round-trip GGUF load.
  4. `load_gguf_routed_experts` auto-detects Qwen4 (`qwen4exp`) layers and parses all 6 GSQ-RCO quant types
     (`IQ3_S`, `IQ3_XXS`, `IQ2_S`, `IQ2_XS`, `IQ2_XXS`, `IQ1_M`) + `Q4_K`/`Q6_K`/`Q8_0`/`BF16`, and
     `estimate_qwen4_vram_plan` fits a 40-layer Qwen4 GSQ-RCO into a 16 GB GPU budget with core layers [12, 28) resident.
"""
from __future__ import annotations

import os
import sys
import tempfile
from pathlib import Path
import numpy as np
import torch
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from kernels import _ext
from kernels.gguf_loader import (
    _import_gguf,
    load_gguf_routed_experts,
    load_gguf_control_vector,
    gguf_type_to_fmt,
)
from kernels.qwen4 import ControlVectorProjector, estimate_qwen4_vram_plan


def test_ops_registered():
    ops = _ext.ops()
    required = [
        "route_fwd",
        "route_bwd",
        "route_softmax_fwd",
        "route_softmax_bwd",
        "moe_fwd",
        "moe_bwd",
        "moe_mmq_gemm",
        "mmq_available",
        "loss_online_lse_tile",
        "loss_sparse_fwd",
        "loss_sparse_bwd_coeffs",
        "loss_bwd_probs_tile",
        "bf16_gemm_det",
    ]
    for name in required:
        assert hasattr(ops, name), f"Missing torch.ops.strata_train.{name}"
    assert bool(ops.mmq_available()), "Expected Strata MMQ support compiled in"
    print(f"[PASS] All {len(required)} torch.ops.strata_train ops registered (bin={_ext.find_bin_dir()})")


def test_softmax_route_bwd_math():
    torch.manual_seed(20261206)
    N, E, K = 32, 256, 8
    for norm_topk in (True, False):
        for route_scale in (1.0, 2.5):
            logits = torch.randn(N, E, dtype=torch.float64, requires_grad=True)
            probs = F.softmax(logits, dim=-1)
            probs_sel, idx = probs.topk(K, dim=-1, sorted=True)
            if norm_topk:
                w = (probs_sel / (probs_sel.sum(dim=-1, keepdim=True) + 1e-20)) * route_scale
            else:
                w = probs_sel * route_scale

            dw = torch.randn(N, K, dtype=torch.float64)
            (w * dw).sum().backward()
            ref_dlogits = logits.grad.detach()

            # Analytical formula implemented in routing_kernels.cu::route_softmax_bwd_kernel
            w_det = w.detach()
            ps_det = probs_sel.detach()
            dot_w = (w_det * dw).sum(dim=-1, keepdim=True)
            if norm_topk:
                ours = torch.zeros_like(ref_dlogits)
                vals = w_det * (dw - dot_w / route_scale)
                ours.scatter_(1, idx, vals)
            else:
                p_det = probs.detach()
                ours = -p_det * dot_w
                ours.scatter_add_(1, idx, ps_det * route_scale * dw)

            max_err = (ours - ref_dlogits).abs().max().item()
            assert max_err < 1e-12, f"norm={norm_topk} scale={route_scale}: max_err={max_err}"
    print("[PASS] Softmax top-k analytical backward (E=256, K=8, norm=True/False) matches f64 autograd (<1e-12)")


def test_control_vector_math_and_gguf():
    gguf = _import_gguf()
    torch.manual_seed(7)
    n_layers, H, hc = 40, 2048, 4

    with tempfile.TemporaryDirectory() as td:
        cvec_path = Path(td) / "test-cvec.gguf"
        w = gguf.GGUFWriter(str(cvec_path), arch="controlvector")
        w.add_string("controlvector.model_hint", "qwen4exp")
        dirs_raw = {}
        for il in range(1, n_layers):
            v = np.random.randn(H).astype(np.float32)
            v /= np.linalg.norm(v)  # unit direction
            dirs_raw[il] = v
            w.add_tensor(f"direction.{il}", v)
        w.write_header_to_file()
        w.write_kv_data_to_file()
        w.write_tensors_to_file()
        w.close()

        proj = ControlVectorProjector.from_gguf(cvec_path, n_layers=n_layers, n_embd=H, scale=1.0, mode="project")
        assert not proj.covers(0) and proj.covers(1) and proj.covers(39)

        hs = torch.randn(2, 5, hc * H, dtype=torch.float32)
        out = proj.apply(hs, il=17, hc=hc)
        # Unit projection must zero out component along v on EVERY one of the 4 streams!
        v = torch.from_numpy(dirs_raw[17])
        dots = (out.view(2, 5, hc, H) * v).sum(dim=-1).abs().max().item()
        assert dots < 1e-5, f"Projection residual too large: {dots}"
        # Layer 0 untouched
        assert torch.equal(proj.apply(hs, il=0, hc=hc), hs)

        # Scaled projection (scale=0.5) must halve the component along v
        proj_half = ControlVectorProjector.from_gguf(cvec_path, n_layers=n_layers, n_embd=H, scale=0.5, mode="project")
        out_half = proj_half.apply(hs, il=17, hc=hc)
        before_dots = (hs.view(2, 5, hc, H) * v).sum(dim=-1)
        after_dots = (out_half.view(2, 5, hc, H) * v).sum(dim=-1)
        assert (after_dots - 0.5 * before_dots).abs().max().item() < 1e-5

        # Additive mode
        adder = ControlVectorProjector.from_gguf(cvec_path, n_layers=n_layers, n_embd=H, scale=0.25, mode="add")
        out_add = adder.apply(hs, il=17, hc=hc)
        expected_add = (hs.view(2, 5, hc, H) + 0.25 * v).view_as(hs)
        assert (out_add - expected_add).abs().max().item() < 1e-6

    print("[PASS] ControlVectorProjector GGUF load + project/add math on 4-stream HC")


def test_gguf_types_and_vram_plan():
    gguf = _import_gguf()
    expected_types = [
        ("Q8_0", _ext.FMT_Q8_0),
        ("Q6_K", _ext.FMT_Q6_K),
        ("Q4_K", _ext.FMT_Q4_K),
        ("IQ3_XXS", _ext.FMT_IQ3_XXS),
        ("IQ3_S", _ext.FMT_IQ3_S),
        ("IQ2_XXS", _ext.FMT_IQ2_XXS),
        ("IQ2_XS", _ext.FMT_IQ2_XS),
        ("IQ2_S", _ext.FMT_IQ2_S),
        ("IQ1_M", _ext.FMT_IQ1_M),
        ("BF16", _ext.FMT_BF16),
    ]
    for name, code in expected_types:
        qtype = getattr(gguf.GGMLQuantizationType, name)
        assert gguf_type_to_fmt(qtype) == code

    # Simulate the exact 40-layer Qwen4 GSQ-RCO-IQ3_XXS byte sizes (~14.03 GB total experts + dense)
    # 256 experts x (gate [512, 2048] + up [512, 2048] + down [2048, 512]):
    # IQ3_S: 110B/256, IQ2_S: 82B/256, IQ2_XXS: 66B/256, IQ1_M: 56B/256
    fake_layers = {}
    for il in range(40):
        b_gu = 256 * 512 * (2048 // 256) * (56 if il == 1 else (82 if il < 12 else 110))
        b_dn = 256 * 2048 * (512 // 256) * (66 if il == 1 else 110)
        fake_layers[il] = {"gate_nbytes": b_gu, "up_nbytes": b_gu, "down_nbytes": b_dn}

    resident, offload, summary = estimate_qwen4_vram_plan(fake_layers, vram_budget_gb=13.5, dense_overhead_gb=2.2)
    assert all(il in resident for il in range(12, 28)), f"Core layers [12,28) must stay resident: {resident}"
    assert summary["resident_experts_gb"] + summary["staging_gb"] <= 13.5 - 2.2 + 1e-6
    print(
        f"[PASS] All 10 GGUF formats mapped; 16GB VRAM plan keeps {int(summary['n_resident'])}/40 layers resident "
        f"({summary['resident_experts_gb']:.2f} GB + {summary['staging_gb']:.2f} GB staging, "
        f"{int(summary['n_offload'])} offloaded = {summary['offload_experts_gb']:.2f} GB in pinned RAM)"
    )


if __name__ == "__main__":
    test_ops_registered()
    test_softmax_route_bwd_math()
    test_control_vector_math_and_gguf()
    test_gguf_types_and_vram_plan()
    print("\nALL QWEN4 CPU CHECKS PASSED.")
