#!/usr/bin/env python3
"""Export a Qwen4 LoRA safetensors adapter to a llama.cpp-compatible GGUF LoRA file."""
from __future__ import annotations

import argparse
import re
import sys
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import torch
import torch.nn.functional as F
from safetensors import safe_open

from kernels.gguf_loader import _import_gguf, dequantize_gguf_tensor
from qwen4_model import LoRALinear


_KEY_RE = re.compile(r"^layers\.(\d+)\.(.+)\.(lora_a|lora_b)$")


def _kv_val(reader, key: str, default=None):
    field = reader.fields.get(key)
    if field is None:
        return default
    return field.contents() if hasattr(field, "contents") else field.data


def load_safetensors_lora(
    adapter_path: Path,
) -> Tuple[Dict[int, Dict[str, Tuple[torch.Tensor, torch.Tensor]]], dict]:
    """Load and pair all `.lora_a`/`.lora_b` tensors per layer from safetensors."""
    raw_pairs: Dict[Tuple[int, str], Dict[str, torch.Tensor]] = {}
    all_keys: List[str] = []

    with safe_open(str(adapter_path), framework="pt", device="cpu") as f:
        meta = dict(f.metadata() or {})
        for key in sorted(f.keys()):
            all_keys.append(key)
            match = _KEY_RE.match(key)
            if match is None:
                raise ValueError(f"Unexpected adapter key format: {key!r}")
            il = int(match.group(1))
            mod = match.group(2)
            kind = match.group(3)
            raw_pairs.setdefault((il, mod), {})[kind] = f.get_tensor(key).detach().to(torch.float32).cpu().contiguous()

    per_layer: Dict[int, Dict[str, Tuple[torch.Tensor, torch.Tensor]]] = {}
    for (il, mod), parts in sorted(raw_pairs.items()):
        if "lora_a" not in parts or "lora_b" not in parts:
            raise ValueError(f"Incomplete LoRA pair at layer {il} module {mod!r}: {sorted(parts)}")
        a, b = parts["lora_a"], parts["lora_b"]
        if a.ndim != 2 or b.ndim != 2 or a.shape[0] != b.shape[1]:
            raise ValueError(
                f"Invalid LoRA shapes at layer {il} {mod!r}: lora_a={tuple(a.shape)}, lora_b={tuple(b.shape)}"
            )
        per_layer.setdefault(il, {})[mod] = (a, b)

    return per_layer, meta


def _pack_fused_qkv_gate(
    qkv_pair: Optional[Tuple[torch.Tensor, torch.Tensor]],
    z_pair: Optional[Tuple[torch.Tensor, torch.Tensor]],
    base_out_f: int,
    base_in_f: int,
    il: int,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Pack split (qkv_proj, z_proj) LoRA pairs into fused `attn_qkv_gate.weight` LoRA.

    llama.cpp's `llama_adapter_lora_weight::get_scale` scales each LoRA tensor by
    `alpha / rank_of_that_tensor`. When packing two rank-r blocks block-diagonally
    into rank `r_fused = r_qkv + r_z`, we scale each block of `B_fused` by
    `r_fused / r_part` so `(alpha / r_fused) * B_fused @ A_fused` exactly equals
    `[(alpha / r_qkv) * B_qkv @ A_qkv; (alpha / r_z) * B_z @ A_z]`.
    """
    if qkv_pair is not None and z_pair is not None:
        a_qkv, b_qkv = qkv_pair
        a_z, b_z = z_pair
        if a_qkv.shape[1] != base_in_f or a_z.shape[1] != base_in_f:
            raise ValueError(
                f"Layer {il} qkv/z in_features mismatch against base ({base_in_f}): "
                f"qkv={a_qkv.shape[1]}, z={a_z.shape[1]}"
            )
        out_qkv, r_qkv = b_qkv.shape
        out_z, r_z = b_z.shape
        if out_qkv + out_z != base_out_f:
            raise ValueError(
                f"Layer {il} qkv+z out_features ({out_qkv}+{out_z}) != base attn_qkv_gate ({base_out_f})"
            )
        r_fused = r_qkv + r_z
        a_fused = torch.cat((a_qkv, a_z), dim=0).contiguous()
        b_fused = torch.zeros((base_out_f, r_fused), dtype=torch.float32)
        b_fused[:out_qkv, :r_qkv] = b_qkv * (float(r_fused) / float(r_qkv))
        b_fused[out_qkv:, r_qkv:] = b_z * (float(r_fused) / float(r_z))
        return a_fused, b_fused.contiguous()

    if qkv_pair is not None:
        a_qkv, b_qkv = qkv_pair
        out_qkv, r_qkv = b_qkv.shape
        if a_qkv.shape[1] != base_in_f or out_qkv >= base_out_f:
            raise ValueError(f"Layer {il} partial qkv shape mismatch against base ({base_in_f}, {base_out_f})")
        b_fused = torch.zeros((base_out_f, r_qkv), dtype=torch.float32)
        b_fused[:out_qkv, :] = b_qkv
        return a_qkv.contiguous(), b_fused.contiguous()

    assert z_pair is not None
    a_z, b_z = z_pair
    out_z, r_z = b_z.shape
    if a_z.shape[1] != base_in_f or out_z >= base_out_f:
        raise ValueError(f"Layer {il} partial z shape mismatch against base ({base_in_f}, {base_out_f})")
    b_fused = torch.zeros((base_out_f, r_z), dtype=torch.float32)
    b_fused[base_out_f - out_z :, :] = b_z
    return a_z.contiguous(), b_fused.contiguous()


def build_gguf_lora_tensors(
    per_layer: Dict[int, Dict[str, Tuple[torch.Tensor, torch.Tensor]]],
    base_tensors: dict,
) -> Dict[str, Tuple[torch.Tensor, torch.Tensor]]:
    """Map all adapter layers/modules to exact GGUF base tensor names and (lora_a, lora_b)."""
    mapped: Dict[str, Tuple[torch.Tensor, torch.Tensor]] = {}

    simple_shared = {
        "mlp.shared_expert.gate": "ffn_gate_shexp.weight",
        "mlp.shared_expert.up": "ffn_up_shexp.weight",
        "mlp.shared_expert.down": "ffn_down_shexp.weight",
    }
    simple_full_attn = {
        "attn.q_proj": "attn_q.weight",
        "attn.k_proj": "attn_k.weight",
        "attn.v_proj": "attn_v.weight",
        "attn.o_proj": "attn_output.weight",
    }

    for il, mods in sorted(per_layer.items()):
        prefix = f"blk.{il}."
        consumed = set()

        is_gdn = ("attn.qkv_proj" in mods) or ("attn.z_proj" in mods)
        if is_gdn:
            fused_name = prefix + "attn_qkv_gate.weight"
            qkv_pair = mods.get("attn.qkv_proj")
            z_pair = mods.get("attn.z_proj")
            if fused_name in base_tensors:
                base_in_f, base_out_f = (int(x) for x in base_tensors[fused_name].shape)
                mapped[fused_name] = _pack_fused_qkv_gate(qkv_pair, z_pair, base_out_f, base_in_f, il)
            else:
                if qkv_pair is not None:
                    mapped[prefix + "attn_qkv.weight"] = qkv_pair
                if z_pair is not None:
                    mapped[prefix + "attn_gate.weight"] = z_pair
            if "attn.qkv_proj" in mods:
                consumed.add("attn.qkv_proj")
            if "attn.z_proj" in mods:
                consumed.add("attn.z_proj")
            if "attn.o_proj" in mods:
                mapped[prefix + "ssm_out.weight"] = mods["attn.o_proj"]
                consumed.add("attn.o_proj")
        else:
            for mod_name, suf in simple_full_attn.items():
                if mod_name in mods:
                    mapped[prefix + suf] = mods[mod_name]
                    consumed.add(mod_name)

        for mod_name, suf in simple_shared.items():
            if mod_name in mods:
                mapped[prefix + suf] = mods[mod_name]
                consumed.add(mod_name)

        unmapped = sorted(set(mods.keys()) - consumed)
        if unmapped:
            raise ValueError(f"Unmapped adapter modules at layer {il}: {unmapped}")

    # Validate every emitted pair against base GGUF tensor existence & llama-adapter.cpp shape rules.
    for base_name, (a, b) in sorted(mapped.items()):
        if base_name not in base_tensors:
            raise KeyError(f"Target base tensor {base_name!r} not found in base GGUF")
        base_ne = tuple(int(x) for x in base_tensors[base_name].shape)
        if len(base_ne) != 2:
            raise ValueError(f"Expected 2D base tensor for {base_name!r}, got shape {base_ne}")
        base_in_f, base_out_f = base_ne
        # GGUFWriter reverses numpy shapes:
        #   a (rank, in_f)  -> ne = (in_f, rank)
        #   b (out_f, rank) -> ne = (rank, out_f)
        if a.shape[1] != base_in_f or b.shape[0] != base_out_f or a.shape[0] != b.shape[1]:
            raise ValueError(
                f"Shape mismatch for {base_name!r}: base ne={base_ne}, "
                f"a={tuple(a.shape)}, b={tuple(b.shape)}"
            )

    return mapped


def write_gguf_lora(
    gguf_mod,
    out_path: Path,
    arch: str,
    alpha: float,
    mapped: Dict[str, Tuple[torch.Tensor, torch.Tensor]],
    outtype: str = "f32",
) -> None:
    """Write mapped LoRA pairs to a GGUF adapter file."""
    out_path.parent.mkdir(parents=True, exist_ok=True)
    np_dtype = np.float32 if outtype == "f32" else np.float16
    ftype = (
        gguf_mod.LlamaFileType.ALL_F32
        if outtype == "f32"
        else gguf_mod.LlamaFileType.MOSTLY_F16
    )

    writer = gguf_mod.GGUFWriter(str(out_path), arch)
    writer.add_type(gguf_mod.GGUFType.ADAPTER)
    writer.add_string(gguf_mod.Keys.Adapter.TYPE, "lora")
    writer.add_float32(gguf_mod.Keys.Adapter.LORA_ALPHA, float(alpha))
    writer.add_file_type(ftype)
    writer.add_name(out_path.stem)

    for base_name in sorted(mapped.keys()):
        a, b = mapped[base_name]
        a_np = np.ascontiguousarray(a.numpy().astype(np_dtype, copy=False))
        b_np = np.ascontiguousarray(b.numpy().astype(np_dtype, copy=False))
        writer.add_tensor(f"{base_name}.lora_a", a_np)
        writer.add_tensor(f"{base_name}.lora_b", b_np)

    writer.write_header_to_file()
    writer.write_kv_data_to_file()
    writer.write_tensors_to_file()
    writer.close()


def _reader_tensor_to_f32(t) -> torch.Tensor:
    name = str(t.tensor_type.name).upper()
    shape = tuple(int(x) for x in reversed(t.shape))
    if name == "F32":
        return torch.from_numpy(np.array(t.data, dtype=np.float32, copy=True).reshape(shape))
    if name == "F16":
        return torch.from_numpy(np.array(t.data, dtype=np.float16, copy=True).reshape(shape)).float()
    return dequantize_gguf_tensor(t, torch.float32)


def verify_gguf_lora(
    gguf_mod,
    out_path: Path,
    base_reader,
    per_layer: Dict[int, Dict[str, Tuple[torch.Tensor, torch.Tensor]]],
    expected_arch: str,
    expected_alpha: float,
    outtype: str,
) -> None:
    """Re-open written GGUF LoRA, verify metadata/shapes and numerical parity vs qwen4_model.LoRALinear."""
    lora_reader = gguf_mod.GGUFReader(str(out_path))
    base_tensors = {t.name: t for t in base_reader.tensors}
    lora_tensors = {t.name: t for t in lora_reader.tensors}

    got_arch = str(_kv_val(lora_reader, "general.architecture"))
    got_type = str(_kv_val(lora_reader, "general.type"))
    got_atype = str(_kv_val(lora_reader, "adapter.type"))
    got_alpha = float(_kv_val(lora_reader, "adapter.lora.alpha"))
    if got_arch != expected_arch:
        raise AssertionError(f"general.architecture mismatch: {got_arch!r} != {expected_arch!r}")
    if got_type != "adapter":
        raise AssertionError(f"general.type mismatch: {got_type!r} != 'adapter'")
    if got_atype != "lora":
        raise AssertionError(f"adapter.type mismatch: {got_atype!r} != 'lora'")
    if abs(got_alpha - expected_alpha) > 1e-6:
        raise AssertionError(f"adapter.lora.alpha mismatch: {got_alpha} != {expected_alpha}")

    # Validate every tensor pair exactly as llama_adapter_lora_init_impl does.
    pairs: Dict[str, Tuple[object, object]] = {}
    bases = sorted({
        t.name[: -len(".lora_a")] if t.name.endswith(".lora_a") else t.name[: -len(".lora_b")]
        for t in lora_reader.tensors
    })
    for base_name in bases:
        ta = lora_tensors.get(f"{base_name}.lora_a")
        tb = lora_tensors.get(f"{base_name}.lora_b")
        if ta is None or tb is None:
            raise AssertionError(f"Missing .lora_a or .lora_b for {base_name!r}")
        bt = base_tensors[base_name]
        assert int(bt.shape[0]) == int(ta.shape[0]), f"{base_name}: base.ne[0] != a.ne[0]"
        assert int(bt.shape[1]) == int(tb.shape[1]), f"{base_name}: base.ne[1] != b.ne[1]"
        assert int(ta.shape[1]) == int(tb.shape[0]), f"{base_name}: a.ne[1] != b.ne[0]"
        pairs[base_name] = (ta, tb)

    # Numerical verification on Layer 0 (GDN + fused attn_qkv_gate) and Layer 3 (Full Attn).
    torch.manual_seed(0)
    tol = 1e-5 if outtype == "f32" else 1e-2

    def check_tensor(base_name: str, ref_parts: List[Tuple[torch.Tensor, torch.Tensor]], check_full_mm: bool = False):
        ta, tb = pairs[base_name]
        a_disk = _reader_tensor_to_f32(ta)
        b_disk = _reader_tensor_to_f32(tb)
        rank_gguf = int(tb.shape[0])  # lw->b->ne[0]
        scale_llama = got_alpha / float(rank_gguf)

        in_f = int(ta.shape[0])
        x = torch.randn((8, in_f), dtype=torch.float32)

        # llama.cpp build_lora_mm LoRA delta: scale * (b @ (a @ x))
        delta_gguf = F.linear(F.linear(x, a_disk), b_disk) * scale_llama

        # qwen4_model.LoRALinear reference delta (possibly concatenated across fused splits)
        ref_deltas = []
        for a_ref, b_ref in ref_parts:
            r_ref = int(a_ref.shape[0])
            ref_deltas.append(F.linear(F.linear(x, a_ref), b_ref) * (expected_alpha / float(r_ref)))
        delta_ref = torch.cat(ref_deltas, dim=-1)

        max_delta_err = float((delta_gguf - delta_ref).abs().max().item())
        if max_delta_err > tol:
            raise AssertionError(f"{base_name}: delta max_abs_err={max_delta_err:.3e} > tol={tol:.1e}")

        full_err = None
        if check_full_mm:
            w_full = dequantize_gguf_tensor(base_tensors[base_name], torch.float32)
            y_gguf = F.linear(x, w_full) + delta_gguf

            y_refs = []
            offset = 0
            for a_ref, b_ref in ref_parts:
                out_part = int(b_ref.shape[0])
                w_part = w_full[offset : offset + out_part]
                mod = LoRALinear(w_part, rank=int(a_ref.shape[0]), alpha=expected_alpha)
                with torch.no_grad():
                    mod.lora_a.copy_(a_ref)
                    mod.lora_b.copy_(b_ref)
                y_refs.append(mod(x))
                offset += out_part
            y_ref = torch.cat(y_refs, dim=-1)
            full_err = float((y_gguf - y_ref).abs().max().item())
            if full_err > tol:
                raise AssertionError(f"{base_name}: full mm+LoRA max_abs_err={full_err:.3e} > tol={tol:.1e}")

        return rank_gguf, max_delta_err, full_err

    print(f"[Verify] {out_path} ({len(lora_tensors)} tensors / {len(pairs)} pairs, alpha={got_alpha}, arch={got_arch})")
    check_specs = [
        (0, "blk.0.attn_qkv_gate.weight", ["attn.qkv_proj", "attn.z_proj"], True),
        (0, "blk.0.ssm_out.weight", ["attn.o_proj"], True),
        (0, "blk.0.ffn_gate_shexp.weight", ["mlp.shared_expert.gate"], False),
        (0, "blk.0.ffn_up_shexp.weight", ["mlp.shared_expert.up"], False),
        (0, "blk.0.ffn_down_shexp.weight", ["mlp.shared_expert.down"], False),
        (3, "blk.3.attn_q.weight", ["attn.q_proj"], True),
        (3, "blk.3.attn_k.weight", ["attn.k_proj"], False),
        (3, "blk.3.attn_v.weight", ["attn.v_proj"], False),
        (3, "blk.3.attn_output.weight", ["attn.o_proj"], False),
        (3, "blk.3.ffn_gate_shexp.weight", ["mlp.shared_expert.gate"], False),
        (3, "blk.3.ffn_up_shexp.weight", ["mlp.shared_expert.up"], False),
        (3, "blk.3.ffn_down_shexp.weight", ["mlp.shared_expert.down"], False),
    ]
    for il, base_name, mod_names, check_full in check_specs:
        if il not in per_layer or base_name not in pairs:
            continue
        ref_parts = [per_layer[il][m] for m in mod_names if m in per_layer[il]]
        rank_gguf, delta_err, full_err = check_tensor(base_name, ref_parts, check_full_mm=check_full)
        full_str = f", full_mm_err={full_err:.3e}" if full_err is not None else ""
        print(f"  OK  {base_name:32s} gguf_rank={rank_gguf:2d} delta_err={delta_err:.3e}{full_str}")


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Export Qwen4 safetensors LoRA to GGUF LoRA.")
    p.add_argument("--adapter", type=Path, required=True, help="Input .safetensors LoRA adapter.")
    p.add_argument("--base-gguf", type=Path, required=True, help="Base Qwen4 GGUF file.")
    p.add_argument("--out", type=Path, required=True, help="Output GGUF LoRA path.")
    p.add_argument("--outtype", choices=["f32", "f16"], default="f32", help="Output tensor dtype.")
    p.add_argument("--alpha", type=float, default=None, help="Override adapter.lora.alpha.")
    p.add_argument("--no-verify", action="store_true", help="Skip post-write verification.")
    return p.parse_args()


def main() -> int:
    args = parse_args()
    gguf_mod = _import_gguf()

    print(f"[Load] Base GGUF: {args.base_gguf}")
    base_reader = gguf_mod.GGUFReader(str(args.base_gguf))
    arch = str(_kv_val(base_reader, "general.architecture", "qwen4exp"))
    base_tensors = {t.name: t for t in base_reader.tensors}

    print(f"[Load] Adapter:   {args.adapter}")
    per_layer, meta = load_safetensors_lora(args.adapter)
    alpha = float(args.alpha) if args.alpha is not None else float(meta.get("lora_alpha", 32.0))
    print(f"[Info] arch={arch}, layers={len(per_layer)}, lora_alpha={alpha}, meta={meta}")

    mapped = build_gguf_lora_tensors(per_layer, base_tensors)
    print(f"[Pack] Mapped {len(mapped)} GGUF tensor pairs ({len(mapped) * 2} tensors)")

    write_gguf_lora(gguf_mod, args.out, arch, alpha, mapped, outtype=args.outtype)
    size_mb = args.out.stat().st_size / (1024 * 1024)
    print(f"[Write] Saved {args.out} ({size_mb:.2f} MiB)")

    if not args.no_verify:
        verify_gguf_lora(
            gguf_mod=gguf_mod,
            out_path=args.out,
            base_reader=base_reader,
            per_layer=per_layer,
            expected_arch=arch,
            expected_alpha=alpha,
            outtype=args.outtype,
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
