"""Loader for csrc CUDA training kernels (TORCH_LIBRARY + DLL path setup)."""
from __future__ import annotations

import ctypes
import os
import sys
from pathlib import Path
import torch

FMT_INT8_ROW = 0
FMT_Q8_0     = 1
FMT_Q6_K     = 2
FMT_IQ3_XXS  = 3
FMT_IQ3_S    = 4
FMT_IQ2_XXS  = 5
FMT_IQ2_XS   = 6
FMT_IQ2_S    = 7
FMT_IQ1_M    = 8
FMT_Q4_K     = 9
FMT_BF16     = 10

FMT_NAMES = {
    FMT_INT8_ROW: "INT8_ROW",
    FMT_Q8_0:     "Q8_0",
    FMT_Q6_K:     "Q6_K",
    FMT_IQ3_XXS:  "IQ3_XXS",
    FMT_IQ3_S:    "IQ3_S",
    FMT_IQ2_XXS:  "IQ2_XXS",
    FMT_IQ2_XS:   "IQ2_XS",
    FMT_IQ2_S:    "IQ2_S",
    FMT_IQ1_M:    "IQ1_M",
    FMT_Q4_K:     "Q4_K",
    FMT_BF16:     "BF16",
}

_LOADED = False
_DLL_HANDLES = []


def _torch_lib_names() -> tuple[str, ...]:
    if sys.platform == "win32":
        return ("strata_train_torch.dll",)
    return ("libstrata_train_torch.so", "strata_train_torch.so")


def _find_torch_lib(bin_dir: Path) -> Path | None:
    for name in _torch_lib_names():
        p = bin_dir / name
        if p.exists():
            return p
    return None


def find_bin_dir() -> Path:
    env = os.environ.get("STRATA_TRAIN_BIN")
    if env:
        p = Path(env)
        if p.is_dir():
            return p
    here = Path(__file__).resolve()
    candidates = [here.parents[1] / "csrc" / "build" / "bin"]
    for c in candidates:
        if _find_torch_lib(c) is not None:
            return c
    names = " or ".join(_torch_lib_names())
    build_hint = "csrc/build.ps1" if sys.platform == "win32" else "csrc/build.sh"
    raise FileNotFoundError(
        f"{names} not found. Build {build_hint} first, "
        "or set STRATA_TRAIN_BIN."
    )


def ensure_loaded():
    global _LOADED
    if _LOADED:
        return torch.ops.strata_train
    bin_dir = find_bin_dir()
    if hasattr(os, "add_dll_directory"):
        _DLL_HANDLES.append(os.add_dll_directory(str(bin_dir)))
    elif (bin_dir / "libstrata_train_kernels.so").exists():
        # RPATH ($ORIGIN) normally finds it; preloading also covers a copied or moved bin dir.
        _DLL_HANDLES.append(ctypes.CDLL(str(bin_dir / "libstrata_train_kernels.so"), mode=ctypes.RTLD_GLOBAL))
    torch_lib = _find_torch_lib(bin_dir)
    if torch_lib is None:
        names = " or ".join(_torch_lib_names())
        raise FileNotFoundError(f"{names} not found in {bin_dir}.")
    torch.ops.load_library(str(torch_lib))
    _LOADED = True
    return torch.ops.strata_train


def ops():
    return ensure_loaded()
