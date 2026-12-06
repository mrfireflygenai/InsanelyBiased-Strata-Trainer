"""Native GGUF expert block & control-vector loader (Q8_0, Q6_K, Q4_K, IQ3_*, IQ2_*, IQ1_M, BF16)."""
from __future__ import annotations

import sys
from pathlib import Path
from typing import Dict, Any, Iterable, Optional, Tuple
import numpy as np
import torch

from ._ext import (
    FMT_Q8_0,
    FMT_Q6_K,
    FMT_IQ3_XXS,
    FMT_IQ3_S,
    FMT_IQ2_XXS,
    FMT_IQ2_XS,
    FMT_IQ2_S,
    FMT_IQ1_M,
    FMT_Q4_K,
    FMT_BF16,
)

_GGUF_TRAIL_PAD = 512  # trailing zero bytes for Strata MMQ over-read safety


def _import_gguf():
    try:
        import gguf  # type: ignore
        return gguf
    except ImportError:
        pass
    here = Path(__file__).resolve()
    candidates = [
        here.parents[1] / "third_party" / "InsanelyBiasedStrata" / "third_party" / "llama.cpp" / "gguf-py",
    ]
    for c in candidates:
        if c.is_dir():
            s = str(c)
            if s not in sys.path:
                sys.path.insert(0, s)
            import gguf  # type: ignore
            return gguf
    raise ImportError("Could not import gguf-py: pip install gguf, or clone with --recurse-submodules")


def gguf_type_to_fmt(tensor_type) -> int:
    name = str(tensor_type.name).upper()
    mapping = {
        "Q8_0": FMT_Q8_0,
        "Q6_K": FMT_Q6_K,
        "Q4_K": FMT_Q4_K,
        "IQ3_XXS": FMT_IQ3_XXS,
        "IQ3_S": FMT_IQ3_S,
        "IQ2_XXS": FMT_IQ2_XXS,
        "IQ2_XS": FMT_IQ2_XS,
        "IQ2_S": FMT_IQ2_S,
        "IQ1_M": FMT_IQ1_M,
        "BF16": FMT_BF16,
    }
    if name not in mapping:
        raise ValueError(f"Unsupported GGUF expert quant type: {name} (supported: {sorted(mapping)})")
    return mapping[name]


def _gguf_arch(reader) -> str:
    f = reader.fields.get("general.architecture")
    if f is None:
        return ""
    try:
        return str(bytes(f.parts[f.data[0]]).decode("utf-8", errors="ignore"))
    except Exception:
        return ""


def load_gguf_routed_experts(
    path: str | Path,
    n_layers: Optional[int] = None,
    layer_indices: Optional[Iterable[int]] = None,
    expected_shape: Optional[Tuple[int, int, int]] = None,
    pin_memory: bool = False,
) -> Dict[int, Dict[str, Any]]:
    """Read raw GGUF blocks for blk.{il}.ffn_{gate,up,down}_exps.weight onto CPU uint8 buffers.

    Auto-detects Ling (bailingmoe3: L1..23, (128, 512, 1536)) vs Qwen4 (qwen4exp: L0..39, (256, 512, 2048))
    unless `layer_indices` / `n_layers` / `expected_shape` are passed explicitly.
    Supports both separate `ffn_gate_exps` + `ffn_up_exps` and packed `ffn_gate_up_exps`.
    """
    gguf = _import_gguf()
    reader = gguf.GGUFReader(str(path))
    tensors = {t.name: t for t in reader.tensors}
    arch = _gguf_arch(reader)

    if layer_indices is not None:
        layers = list(layer_indices)
    elif n_layers is not None:
        start = 0 if arch in ("qwen4exp", "qwen4exp_loop") else 1
        layers = list(range(start, n_layers))
    else:
        # Discover all layers that actually have ffn_down_exps.weight (excluding optional MTP blk.40 unless requested).
        found = sorted(
            int(name.split(".")[1])
            for name in tensors
            if name.startswith("blk.") and name.endswith(".ffn_down_exps.weight")
        )
        if arch in ("qwen4exp", "qwen4exp_loop") and 40 in found and len(found) == 41:
            found = [il for il in found if il < 40]
        layers = found

    if expected_shape is None and arch in ("bailingmoe3", "bailingmoe3_loop"):
        expected_shape = (128, 512, 1536)

    out: Dict[int, Dict[str, Any]] = {}
    for il in layers:
        entry: Dict[str, Any] = {"types": [], "shapes": {}, "packed_gu": False}
        has_packed = f"blk.{il}.ffn_gate_up_exps.weight" in tensors and f"blk.{il}.ffn_gate_exps.weight" not in tensors
        roles = ("gate_up", "down") if has_packed else ("gate", "up", "down")
        for role in roles:
            t = tensors[f"blk.{il}.ffn_{role}_exps.weight"]
            fmt = gguf_type_to_fmt(t.tensor_type)
            shape = tuple(int(v) for v in reversed(t.shape))  # [E, rows, cols]
            raw_np = np.array(t.data.view(np.uint8).reshape(-1), copy=True)
            buf = torch.zeros(raw_np.size + _GGUF_TRAIL_PAD, dtype=torch.uint8, pin_memory=pin_memory)
            buf[: raw_np.size].copy_(torch.from_numpy(raw_np))
            if role == "gate_up":
                E, two_I, H = shape
                entry["packed_gu"] = True
                entry["gate_raw"] = buf
                entry["gate_nbytes"] = int(raw_np.size)
                entry["gate_fmt"] = fmt
                entry["gate_ggml_type"] = t.tensor_type
                entry["up_raw"] = None
                entry["up_nbytes"] = 0
                entry["up_fmt"] = fmt
                entry["up_ggml_type"] = t.tensor_type
                entry["types"].extend([str(t.tensor_type.name), str(t.tensor_type.name)])
                entry["shapes"]["gate"] = (E, two_I // 2, H)
                entry["shapes"]["up"] = (E, two_I // 2, H)
            else:
                entry[f"{role}_raw"] = buf
                entry[f"{role}_nbytes"] = int(raw_np.size)
                entry[f"{role}_fmt"] = fmt
                entry[f"{role}_ggml_type"] = t.tensor_type
                entry["types"].append(str(t.tensor_type.name))
                entry["shapes"][role] = shape

        if expected_shape is not None:
            E, I, H = expected_shape
            assert entry["shapes"]["gate"] == (E, I, H), entry["shapes"]
            assert entry["shapes"]["up"] == (E, I, H), entry["shapes"]
            assert entry["shapes"]["down"] == (E, H, I), entry["shapes"]
        out[il] = entry
    return out


def load_gguf_control_vector(
    path: str | Path,
    n_layers: int = 40,
    n_embd: int = 2048,
    scale: float = 1.0,
    mode: str = "project",
    layer_range: Tuple[int, int] = (1, 39),
) -> Dict[str, Any]:
    """Load a llama.cpp/Strata control vector GGUF (direction.<l> f32 tensors).

    Matches `strata::kernels::cvec_upload` / `src/program/generate.cpp` exactly:
      - mode="project": dir[l] = d / ||d||, scales[l] = ||d||  -> h <- h - s_l * (h . v_l) * v_l
      - mode="add":     dir[l] = d,         scales[l] = 1.0    -> h <- h + d_l
    """
    assert mode in ("project", "add"), f"Invalid cvec mode: {mode}"
    gguf = _import_gguf()
    reader = gguf.GGUFReader(str(path))
    arch = _gguf_arch(reader)
    if arch and arch != "controlvector":
        raise ValueError(f"{path}: expected general.architecture='controlvector', got '{arch}'")

    raw_dirs: Dict[int, np.ndarray] = {}
    for t in reader.tensors:
        if not t.name.startswith("direction."):
            continue
        il = int(t.name.split(".", 1)[1])
        if il < 1 or il >= n_layers:
            continue
        arr = np.array(t.data, dtype=np.float32, copy=True).reshape(-1)
        if arr.size != n_embd:
            raise ValueError(f"{path}: {t.name} has {arr.size} elems, expected {n_embd}")
        raw_dirs[il] = arr * float(scale)

    first, last = layer_range
    if first <= 0:
        first = 1
    if last <= 0 or last >= n_layers:
        last = n_layers - 1

    dirs = torch.zeros((n_layers, n_embd), dtype=torch.float32)
    scales = torch.zeros((n_layers,), dtype=torch.float32)
    steered = []
    for il in range(first, last + 1):
        if il not in raw_dirs:
            continue
        d = raw_dirs[il]
        if mode == "project":
            nrm = float(np.linalg.norm(d.astype(np.float64)))
            if nrm <= 0.0:
                continue
            dirs[il] = torch.from_numpy((d.astype(np.float64) / nrm).astype(np.float32))
            scales[il] = nrm
        else:
            dirs[il] = torch.from_numpy(d)
            scales[il] = 1.0
        steered.append(il)

    if not steered:
        raise ValueError(f"{path}: no directions found in layers {first}..{last}")

    return {"dirs": dirs, "scales": scales, "mode": mode, "first": first, "last": last, "steered": steered}


def dequantize_gguf_expert_ref(raw_u8: torch.Tensor, nbytes: int, ggml_type, shape: tuple[int, ...]) -> torch.Tensor:
    """Reference CPU dequantization via gguf-py -> float32 tensor of logical `shape`."""
    gguf = _import_gguf()
    from gguf.quants import dequantize  # type: ignore

    arr = raw_u8[:nbytes].detach().cpu().numpy()
    dq = dequantize(arr, ggml_type)
    return torch.from_numpy(np.ascontiguousarray(dq.reshape(shape), dtype=np.float32))
