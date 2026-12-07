"""Qwen4-35B-A3B (`qwen4exp`) direct GGUF loader + LoRA training model for 24 GB GPUs.

Loads all weights directly from a single GGUF file (no BF16 HF safetensors required):
  - Non-expert weights (attention, GDN, HC, norms, shared experts, embed, lm_head) are dequantized to BF16/FP32.
  - Routed experts (`blk.0..39.ffn_*_exps.weight`) stay in native K1 GGUF blocks, or automatically fall back
    to `INT8_ROW` per-row int8 for unsupported GGUF types (e.g. `IQ4_XS`, `Q5_K`).
  - `blk.40.*` (MTP head) is ignored.
  - `per_layer_token_embd.weight` (PLE / n-gram table, ~11.5 GB IQ4_NL) stays CPU-mmapped and only the
    `16 * T` rows needed per batch are gathered and dequantized on GPU.
"""
from __future__ import annotations

import math
import os
import sys
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from safetensors.torch import load_file, save_file
from torch.utils.checkpoint import checkpoint

from kernels.gguf_loader import (
    _import_gguf,
    dequantize_gguf_tensor,
    load_gguf_routed_experts,
)
from kernels.moe import ExpertsPack, pack_gguf_experts
from kernels.qwen4 import Qwen4FusedMoEBlock, Qwen4StagingPool, estimate_qwen4_vram_plan


_CHUNK_GATED_DELTA_RULE = None


def _get_chunk_gated_delta_rule():
    """Import fla's chunk_gated_delta_rule without colliding with repo-local `kernels/`."""
    global _CHUNK_GATED_DELTA_RULE
    if _CHUNK_GATED_DELTA_RULE is not None:
        return _CHUNK_GATED_DELTA_RULE
    repo_root = str(Path(__file__).resolve().parent)
    saved_path = list(sys.path)
    saved_kernels = {k: v for k, v in sys.modules.items() if k == "kernels" or k.startswith("kernels.")}
    try:
        sys.path = [p for p in sys.path if p not in ("", repo_root)]
        for k in list(saved_kernels):
            sys.modules.pop(k, None)
        os.environ.setdefault("TRITON_CACHE_DIR", "/tmp/triton_cache")
        from fla.ops.gated_delta_rule import chunk_gated_delta_rule  # type: ignore
        _CHUNK_GATED_DELTA_RULE = chunk_gated_delta_rule
        return _CHUNK_GATED_DELTA_RULE
    finally:
        sys.path[:] = saved_path
        for k in list(sys.modules):
            if k == "kernels" or k.startswith("kernels."):
                sys.modules.pop(k, None)
        sys.modules.update(saved_kernels)


def _kv_val(reader, key: str, default=None):
    f = reader.fields.get(key)
    if f is None:
        return default
    if hasattr(f, "contents"):
        return f.contents()
    return f.data


@dataclass
class Qwen4Config:
    n_layers: int
    hidden_size: int
    vocab_size: int
    n_head: int
    n_kv_head: int
    head_dim: int
    rope_dim: int
    rope_theta: float
    rms_eps: float
    n_experts: int
    top_k: int
    moe_inter: int
    shared_inter: int
    ssm_conv_kernel: int
    ssm_state_size: int
    ssm_k_heads: int
    ssm_v_heads: int
    ssm_inner_size: int
    recurrent_layers: List[bool]
    hc_count: int
    hc_lowrank: int
    ple_layers: List[int]
    ple_ngram_size: int
    ple_heads_per_ngram: int
    ple_conv_kernel: int
    ple_eos_token_id: int
    ple_dim: int
    ple_multipliers: List[int]
    ple_head_offsets: List[int]
    ple_head_vocab_sizes: List[int]

    @classmethod
    def from_gguf(cls, reader) -> "Qwen4Config":
        arch = str(_kv_val(reader, "general.architecture", "qwen4exp"))
        p = f"{arch}."
        total_blocks = int(_kv_val(reader, f"{p}block_count"))
        nextn = int(_kv_val(reader, f"{p}nextn_predict_layers", 0) or 0)
        n_layers = total_blocks - nextn
        hidden = int(_kv_val(reader, f"{p}embedding_length"))
        recr = list(_kv_val(reader, f"{p}attention.recurrent_layers", []))
        if not recr:
            interval = int(_kv_val(reader, f"{p}full_attention_interval", 4))
            recr = [((i + 1) % interval != 0) for i in range(n_layers)]
        recr = [bool(x) for x in recr[:n_layers]]

        # Infer vocab size from token_embd.weight
        vocab_size = 248320
        for t in reader.tensors:
            if t.name == "token_embd.weight":
                vocab_size = int(t.shape[1])
                break

        return cls(
            n_layers=n_layers,
            hidden_size=hidden,
            vocab_size=vocab_size,
            n_head=int(_kv_val(reader, f"{p}attention.head_count")),
            n_kv_head=int(_kv_val(reader, f"{p}attention.head_count_kv")),
            head_dim=int(_kv_val(reader, f"{p}attention.key_length")),
            rope_dim=int(_kv_val(reader, f"{p}rope.dimension_count", 64)),
            rope_theta=float(_kv_val(reader, f"{p}rope.freq_base", 10_000_000.0)),
            rms_eps=float(_kv_val(reader, f"{p}attention.layer_norm_rms_epsilon", 1e-6)),
            n_experts=int(_kv_val(reader, f"{p}expert_count")),
            top_k=int(_kv_val(reader, f"{p}expert_used_count")),
            moe_inter=int(_kv_val(reader, f"{p}expert_feed_forward_length")),
            shared_inter=int(_kv_val(reader, f"{p}expert_shared_feed_forward_length")),
            ssm_conv_kernel=int(_kv_val(reader, f"{p}ssm.conv_kernel")),
            ssm_state_size=int(_kv_val(reader, f"{p}ssm.state_size")),
            ssm_k_heads=int(_kv_val(reader, f"{p}ssm.group_count")),
            ssm_v_heads=int(_kv_val(reader, f"{p}ssm.time_step_rank")),
            ssm_inner_size=int(_kv_val(reader, f"{p}ssm.inner_size")),
            recurrent_layers=recr,
            hc_count=int(_kv_val(reader, f"{p}hyper_connection.count", 4)),
            hc_lowrank=int(_kv_val(reader, f"{p}hyper_connection.low_rank", 256)),
            ple_layers=[int(x) for x in (_kv_val(reader, f"{p}ple.layers", []) or [])],
            ple_ngram_size=int(_kv_val(reader, f"{p}ple.ngram_size", 3)),
            ple_heads_per_ngram=int(_kv_val(reader, f"{p}ple.heads_per_ngram", 8)),
            ple_conv_kernel=int(_kv_val(reader, f"{p}ple.conv_kernel", 4)),
            ple_eos_token_id=int(_kv_val(reader, f"{p}ple.eos_token_id", 248044)),
            ple_dim=int(_kv_val(reader, f"{p}embedding_length_per_layer_input", 128)),
            ple_multipliers=[int(x) for x in (_kv_val(reader, f"{p}ple.layer_multipliers", []) or [])],
            ple_head_offsets=[int(x) for x in (_kv_val(reader, f"{p}ple.head_offsets", []) or [])],
            ple_head_vocab_sizes=[int(x) for x in (_kv_val(reader, f"{p}ple.head_vocab_sizes", []) or [])],
        )


def _rms(x: torch.Tensor, eps: float = 1e-6) -> torch.Tensor:
    xf = x.float()
    return xf * torch.rsqrt(xf.pow(2).mean(-1, keepdim=True) + eps)


def _rms_w(x: torch.Tensor, w: torch.Tensor, eps: float = 1e-6) -> torch.Tensor:
    return (_rms(x, eps) * w.float()).to(x.dtype)


def grouped_rms_norm(x: torch.Tensor, w: torch.Tensor, hc: int = 4, eps: float = 1e-6) -> torch.Tensor:
    """Apply RMSNorm independently on each of the `hc` residual streams, scaled by `w` [hc * H]."""
    H = x.shape[-1] // hc
    xr = x.float().view(*x.shape[:-1], hc, H)
    normed = xr * torch.rsqrt(xr.pow(2).mean(-1, keepdim=True) + eps)
    return (normed * w.float().view(hc, H)).reshape_as(x).to(x.dtype)


def _rotate_half(x: torch.Tensor) -> torch.Tensor:
    d = x.shape[-1] // 2
    return torch.cat((-x[..., d:], x[..., :d]), dim=-1)


def _apply_partial_rope(x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
    """x: [B_or_H, T, head_dim], cos/sin: [1, T, rope_dim]. NeoX split-half rotation on first `rope_dim` dims."""
    r = cos.shape[-1]
    xr, xp = x[..., :r], x[..., r:]
    xr = (xr * cos) + (_rotate_half(xr) * sin)
    return torch.cat((xr, xp), dim=-1)


class Qwen4Ctx:
    """Per-batch geometry for packed sequences (B=1): segment lengths, cu_seqlens, partial RoPE cos/sin."""

    def __init__(self, seg_lens: Sequence[int], device, rope_dim: int = 64, rope_theta: float = 10_000_000.0):
        self.seg_lens = [int(s) for s in seg_lens]
        self.T = sum(self.seg_lens)
        cu = [0]
        for s in self.seg_lens:
            cu.append(cu[-1] + s)
        self.cu = torch.tensor(cu, dtype=torch.long, device=device)
        pos = torch.cat([torch.arange(s, device=device) for s in self.seg_lens]).float()
        inv = 1.0 / (rope_theta ** (torch.arange(0, rope_dim, 2, device=device).float() / rope_dim))
        fr = torch.outer(pos, inv)
        emb = torch.cat((fr, fr), dim=-1)
        self.cos = emb.cos().to(torch.bfloat16)  # [T, rope_dim]
        self.sin = emb.sin().to(torch.bfloat16)  # [T, rope_dim]


class LoRALinear(nn.Module):
    """Frozen BF16 linear layer with optional FP32 zero-init LoRA adapter."""

    def __init__(self, weight: torch.Tensor, rank: int = 0, alpha: float = 32.0):
        super().__init__()
        self.register_buffer("weight", weight.contiguous(), persistent=False)
        self.rank = int(rank)
        self.scale = float(alpha) / float(rank) if rank > 0 else 0.0
        if self.rank > 0:
            out_f, in_f = weight.shape
            dev = weight.device
            self.lora_a = nn.Parameter(torch.randn(self.rank, in_f, device=dev, dtype=torch.float32) / math.sqrt(in_f))
            self.lora_b = nn.Parameter(torch.zeros(out_f, self.rank, device=dev, dtype=torch.float32))
        else:
            self.lora_a = None
            self.lora_b = None

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        y = F.linear(x, self.weight)
        if self.rank > 0:
            delta = F.linear(F.linear(x.float(), self.lora_a), self.lora_b) * self.scale
            y = y + delta.to(y.dtype)
        return y


class Qwen4PLETable:
    """CPU-mmapped IQ4_NL per-layer token embedding table with fast on-GPU row dequantization."""

    _IQ4_NL_LUT = (-127, -104, -83, -65, -49, -35, -22, -10, 1, 13, 25, 38, 53, 69, 89, 113)

    def __init__(self, reader, ple_tensor, cfg: Qwen4Config, device: torch.device | str = "cuda"):
        self._reader = reader  # keep underlying memmap alive
        self.raw_rows = ple_tensor.data  # [n_rows, 72] uint8 memmap for IQ4_NL, dim=128
        self._ttype = ple_tensor.tensor_type
        self.ttype_name = str(ple_tensor.tensor_type.name).upper()
        self.cfg = cfg
        self.device = torch.device(device)
        self.n_heads = (cfg.ple_ngram_size - 1) * cfg.ple_heads_per_ngram
        self.head_dim = cfg.ple_dim
        self.per_gram = cfg.ple_heads_per_ngram
        self.mults = [int(m) for m in cfg.ple_multipliers]
        self.offsets = np.array(cfg.ple_head_offsets, dtype=np.uint64)
        self.vocabs = np.array(cfg.ple_head_vocab_sizes, dtype=np.uint64)
        self.lut = torch.tensor(self._IQ4_NL_LUT, dtype=torch.float32, device=self.device)

    def compute_row_indices(self, ids_np: np.ndarray, seg_lens: Sequence[int]) -> np.ndarray:
        """Exact host-side n-gram hash matching `llama_model_qwen4exp::llm_graph_input_ple::set_input`."""
        T = int(ids_np.shape[0])
        ngram = self.cfg.ple_ngram_size
        eos = int(self.cfg.ple_eos_token_id)
        idx = np.empty((T, self.n_heads), dtype=np.int64)

        off = 0
        for sl in seg_lens:
            seg = ids_np[off : off + sl].astype(np.int64, copy=False)
            ctx = np.full((sl, ngram), eos, dtype=np.uint64)
            ctx[:, 0] = seg.astype(np.uint64)
            cut = np.zeros(sl, dtype=bool)
            for s in range(1, ngram):
                prev = np.empty(sl, dtype=np.int64)
                prev[:s] = -1
                prev[s:] = seg[:-s]
                cut |= (prev < 0) | (prev == eos)
                ctx[:, s] = np.where(cut, eos, prev).astype(np.uint64)

            for n in range(2, ngram + 1):
                mixed = ctx[:, 0] * np.uint64(self.mults[0])
                for j in range(1, n):
                    mixed ^= ctx[:, j] * np.uint64(self.mults[j])
                b = (n - 2) * self.per_gram
                e = b + self.per_gram
                idx[off : off + sl, b:e] = (
                    mixed[:, None] % self.vocabs[None, b:e] + self.offsets[None, b:e]
                ).astype(np.int64)
            off += sl
        return idx

    @torch.no_grad()
    def lookup(self, ids_1d: torch.Tensor, seg_lens: Sequence[int]) -> torch.Tensor:
        """Gather & dequantize PLE embeddings -> [1, T, n_heads * head_dim] bf16 on GPU."""
        ids_np = ids_1d.detach().cpu().numpy().reshape(-1)
        row_idx = self.compute_row_indices(ids_np, seg_lens)  # [T, 16]
        T = row_idx.shape[0]
        raw_np = np.ascontiguousarray(self.raw_rows[row_idx.reshape(-1)])  # [T * 16, row_bytes]
        if self.ttype_name != "IQ4_NL":
            from gguf.quants import dequantize  # type: ignore

            dq = dequantize(raw_np, self._ttype)
            return torch.from_numpy(dq.astype(np.float32)).to(self.device, torch.bfloat16).view(1, T, -1)

        raw_gpu = torch.from_numpy(raw_np).to(self.device, non_blocking=True)
        # IQ4_NL: 32 elems per 18-byte block (2B f16 scale + 16B nibbles: low16 then high16).
        n_blocks = self.head_dim // 32
        blk = raw_gpu.view(T * self.n_heads, n_blocks, 18)
        d = blk[..., :2].contiguous().view(torch.float16).float()  # [N, nb, 1]
        qs = blk[..., 2:].to(torch.int64)  # [N, nb, 16]
        q_lo = qs & 0x0F
        q_hi = (qs >> 4) & 0x0F
        nib = torch.cat((q_lo, q_hi), dim=-1)  # [N, nb, 32]
        vals = self.lut[nib] * d
        return vals.to(torch.bfloat16).view(1, T, self.n_heads * self.head_dim)


class Qwen4HCMix(nn.Module):
    """4-stream Hyper-Connection mixer + optional scatter-injection weights."""

    def __init__(self, norm: torch.Tensor, down: torch.Tensor, up: torch.Tensor, inject: Optional[torch.Tensor], hc: int, eps: float):
        super().__init__()
        self.hc = hc
        self.eps = eps
        self.register_buffer("norm", norm.float().contiguous(), persistent=False)
        self.register_buffer("down", down.contiguous(), persistent=False)
        self.register_buffer("up", up.contiguous(), persistent=False)
        if inject is not None:
            self.register_buffer("inject", inject.contiguous(), persistent=False)
        else:
            self.inject = None

    def forward(self, res_hc: torch.Tensor) -> Tuple[torch.Tensor, Optional[torch.Tensor]]:
        xn = grouped_rms_norm(res_hc, self.norm, hc=self.hc, eps=self.eps)
        lo = F.silu(F.linear(xn, self.down).float() / float(self.hc))
        gate = torch.sigmoid(F.linear(lo.to(self.up.dtype), self.up).float())
        H = res_hc.shape[-1] // self.hc
        mixed = (xn.float() * gate).view(*res_hc.shape[:-1], self.hc, H).mean(dim=-2).to(res_hc.dtype)
        if self.inject is None:
            return mixed, None
        inj = 2.0 * torch.sigmoid(F.linear(xn, self.inject).float() / float(self.hc))
        return mixed, inj


class Qwen4PLELayer(nn.Module):
    """Per-Layer Embedding gated fusion + dilated depthwise causal conv1d (per segment)."""

    def __init__(self, tmap: dict, il: int, cfg: Qwen4Config):
        super().__init__()
        p = f"blk.{il}."
        self.hc = cfg.hc_count
        self.H = cfg.hidden_size
        self.eps = cfg.rms_eps
        self.kern = cfg.ple_conv_kernel
        self.dil = cfg.ple_ngram_size
        self.register_buffer("key_w", dequantize_gguf_tensor(tmap[p + "ple_key.weight"], torch.bfloat16).cuda(), persistent=False)
        self.register_buffer("val_w", dequantize_gguf_tensor(tmap[p + "ple_value.weight"], torch.bfloat16).cuda(), persistent=False)
        self.register_buffer("norm_key", dequantize_gguf_tensor(tmap[p + "ple_norm_key.weight"], torch.float32).cuda(), persistent=False)
        self.register_buffer("norm_query", dequantize_gguf_tensor(tmap[p + "ple_norm_query.weight"], torch.float32).cuda(), persistent=False)
        self.register_buffer("norm_conv", dequantize_gguf_tensor(tmap[p + "ple_norm_conv.weight"], torch.float32).cuda(), persistent=False)
        conv_w = dequantize_gguf_tensor(tmap[p + "ple_conv1d.weight"], torch.bfloat16).cuda()  # [8192, 4]
        self.register_buffer("conv_w", conv_w.unsqueeze(1).contiguous(), persistent=False)

    def forward(self, res_hc: torch.Tensor, ple_emb: torch.Tensor, ctx: Qwen4Ctx) -> torch.Tensor:
        k = grouped_rms_norm(F.linear(ple_emb, self.key_w), self.norm_key, self.hc, self.eps)
        q = grouped_rms_norm(res_hc, self.norm_query, self.hc, self.eps)
        kr = k.float().view(*res_hc.shape[:-1], self.hc, self.H)
        qr = q.float().view(*res_hc.shape[:-1], self.hc, self.H)
        s = (kr * qr).sum(dim=-1, keepdim=True) / math.sqrt(float(self.H))
        gate = torch.sigmoid(s.abs().clamp_min(1e-6).sqrt() * s.sign())
        v = F.linear(ple_emb, self.val_w).float().unsqueeze(-2)
        gated = (v * gate).reshape_as(res_hc)
        normed = grouped_rms_norm(gated, self.norm_conv, self.hc, self.eps).to(self.conv_w.dtype)

        # Dilated causal depthwise conv1d independently per packed segment
        pad = (self.kern - 1) * self.dil
        outs = []
        for a, b in zip(ctx.cu[:-1].tolist(), ctx.cu[1:].tolist()):
            seg = normed[:, a:b].transpose(1, 2)  # [1, 8192, L]
            seg_pad = F.pad(seg, (pad, 0))
            c = F.conv1d(seg_pad, self.conv_w, bias=None, dilation=self.dil, groups=self.hc * self.H)
            outs.append(F.silu(c.float()).transpose(1, 2))
        conv_out = torch.cat(outs, dim=1)
        return (res_hc.float() + gated + conv_out).to(res_hc.dtype)


class Qwen4GatedDeltaNet(nn.Module):
    """Linear-attention Gated Delta Net layer using fla `chunk_gated_delta_rule`."""

    def __init__(self, tmap: dict, il: int, cfg: Qwen4Config, lora_rank: int, lora_alpha: float):
        super().__init__()
        p = f"blk.{il}."
        self.k_heads = cfg.ssm_k_heads
        self.v_heads = cfg.ssm_v_heads
        self.s_dim = cfg.ssm_state_size
        self.key_dim = self.k_heads * self.s_dim
        self.val_dim = self.v_heads * self.s_dim
        self.conv_dim = 2 * self.key_dim + self.val_dim
        self.conv_k = cfg.ssm_conv_kernel
        self.eps = cfg.rms_eps

        if p + "attn_qkv_gate.weight" in tmap:
            w = dequantize_gguf_tensor(tmap[p + "attn_qkv_gate.weight"], torch.bfloat16)
            w_qkv, w_z = w[: self.conv_dim], w[self.conv_dim :]
        else:
            w_qkv = dequantize_gguf_tensor(tmap[p + "attn_qkv.weight"], torch.bfloat16)
            w_z = dequantize_gguf_tensor(tmap[p + "attn_gate.weight"], torch.bfloat16)

        if p + "ssm_beta_alpha.weight" in tmap:
            ba = dequantize_gguf_tensor(tmap[p + "ssm_beta_alpha.weight"], torch.bfloat16)
            w_beta, w_alpha = ba[: self.v_heads], ba[self.v_heads :]
        else:
            w_beta = dequantize_gguf_tensor(tmap[p + "ssm_beta.weight"], torch.bfloat16)
            w_alpha = dequantize_gguf_tensor(tmap[p + "ssm_alpha.weight"], torch.bfloat16)

        w_out = dequantize_gguf_tensor(tmap[p + "ssm_out.weight"], torch.bfloat16)
        self.qkv_proj = LoRALinear(w_qkv.cuda(), rank=lora_rank, alpha=lora_alpha)
        self.z_proj = LoRALinear(w_z.cuda(), rank=lora_rank, alpha=lora_alpha)
        self.o_proj = LoRALinear(w_out.cuda(), rank=lora_rank, alpha=lora_alpha)
        self.register_buffer("beta_w", w_beta.cuda(), persistent=False)
        self.register_buffer("alpha_w", w_alpha.cuda(), persistent=False)

        conv_w = dequantize_gguf_tensor(tmap[p + "ssm_conv1d.weight"], torch.bfloat16).cuda()  # [8192, 4]
        self.register_buffer("conv_w", conv_w.unsqueeze(1).contiguous(), persistent=False)
        self.register_buffer("dt_bias", dequantize_gguf_tensor(tmap[p + "ssm_dt.bias"], torch.float32).cuda(), persistent=False)
        self.register_buffer("ssm_a", dequantize_gguf_tensor(tmap[p + "ssm_a"], torch.float32).cuda(), persistent=False)
        self.register_buffer("o_norm", dequantize_gguf_tensor(tmap[p + "ssm_norm.weight"], torch.float32).cuda(), persistent=False)

    def forward(self, x: torch.Tensor, ctx: Qwen4Ctx) -> torch.Tensor:
        T = ctx.T
        qkv_in = self.qkv_proj(x)  # [1, T, 8192]
        z = self.z_proj(x).view(1, T, self.v_heads, self.s_dim)
        beta = torch.sigmoid(F.linear(x, self.beta_w).float())
        alpha = F.linear(x, self.alpha_w).float()
        g = F.softplus(alpha + self.dt_bias) * self.ssm_a  # ssm_a already = -exp(A_log)

        # Per-segment causal depthwise conv1d + SiLU (segments never leak across boundaries)
        conv_outs = []
        for a, b in zip(ctx.cu[:-1].tolist(), ctx.cu[1:].tolist()):
            seg = qkv_in[:, a:b].transpose(1, 2)  # [1, 8192, L]
            seg_pad = F.pad(seg, (self.conv_k - 1, 0))
            c = F.conv1d(seg_pad, self.conv_w, bias=None, groups=self.conv_dim)
            conv_outs.append(F.silu(c).transpose(1, 2))
        conv_qkv = torch.cat(conv_outs, dim=1)

        q, k, v = torch.split(conv_qkv, [self.key_dim, self.key_dim, self.val_dim], dim=-1)
        q = q.view(1, T, self.k_heads, self.s_dim)
        k = k.view(1, T, self.k_heads, self.s_dim)
        v = v.view(1, T, self.v_heads, self.s_dim)
        rep = self.v_heads // self.k_heads
        if rep > 1:
            q = q.repeat(1, 1, rep, 1)
            k = k.repeat(1, 1, rep, 1)

        chunk_gdn = _get_chunk_gated_delta_rule()
        o, _ = chunk_gdn(
            q=q,
            k=k,
            v=v,
            g=g,
            beta=beta,
            initial_state=None,
            output_final_state=False,
            use_qk_l2norm_in_kernel=True,
            cu_seqlens=ctx.cu,
        )
        o = _rms_w(o, self.o_norm, self.eps) * torch.sigmoid(z.float()).to(o.dtype)
        return self.o_proj(o.reshape(1, T, self.val_dim))


class Qwen4FullAttn(nn.Module):
    """Full GQA attention with interleaved [q|gate], q/k RMSNorm, partial NeoX RoPE, and sigmoid output gate."""

    def __init__(self, tmap: dict, il: int, cfg: Qwen4Config, lora_rank: int, lora_alpha: float):
        super().__init__()
        p = f"blk.{il}."
        self.n_head = cfg.n_head
        self.n_kv = cfg.n_kv_head
        self.head_dim = cfg.head_dim
        self.eps = cfg.rms_eps

        wq = dequantize_gguf_tensor(tmap[p + "attn_q.weight"], torch.bfloat16).cuda()
        wk = dequantize_gguf_tensor(tmap[p + "attn_k.weight"], torch.bfloat16).cuda()
        wv = dequantize_gguf_tensor(tmap[p + "attn_v.weight"], torch.bfloat16).cuda()
        wo = dequantize_gguf_tensor(tmap[p + "attn_output.weight"], torch.bfloat16).cuda()

        self.q_proj = LoRALinear(wq, rank=lora_rank, alpha=lora_alpha)
        self.k_proj = LoRALinear(wk, rank=lora_rank, alpha=lora_alpha)
        self.v_proj = LoRALinear(wv, rank=lora_rank, alpha=lora_alpha)
        self.o_proj = LoRALinear(wo, rank=lora_rank, alpha=lora_alpha)
        self.register_buffer("q_norm", dequantize_gguf_tensor(tmap[p + "attn_q_norm.weight"], torch.float32).cuda(), persistent=False)
        self.register_buffer("k_norm", dequantize_gguf_tensor(tmap[p + "attn_k_norm.weight"], torch.float32).cuda(), persistent=False)

    def forward(self, x: torch.Tensor, ctx: Qwen4Ctx) -> torch.Tensor:
        T = ctx.T
        qg = self.q_proj(x).view(T, self.n_head, 2 * self.head_dim)
        q, gate = qg.split([self.head_dim, self.head_dim], dim=-1)
        q = _rms_w(q, self.q_norm, self.eps).transpose(0, 1)  # [H, T, D]
        k = _rms_w(self.k_proj(x).view(T, self.n_kv, self.head_dim), self.k_norm, self.eps).transpose(0, 1)
        v = self.v_proj(x).view(T, self.n_kv, self.head_dim).transpose(0, 1)

        cos = ctx.cos.unsqueeze(0)
        sin = ctx.sin.unsqueeze(0)
        q = _apply_partial_rope(q, cos, sin)
        k = _apply_partial_rope(k, cos, sin)

        rep = self.n_head // self.n_kv
        if rep > 1:
            k = k.repeat_interleave(rep, dim=0)
            v = v.repeat_interleave(rep, dim=0)

        outs = []
        scale = self.head_dim ** -0.5
        for a, b in zip(ctx.cu[:-1].tolist(), ctx.cu[1:].tolist()):
            outs.append(
                F.scaled_dot_product_attention(
                    q[None, :, a:b], k[None, :, a:b], v[None, :, a:b], is_causal=True, scale=scale
                )[0]
            )
        o = torch.cat(outs, dim=1).transpose(0, 1)  # [T, H, D]
        o = o * torch.sigmoid(gate.float()).to(o.dtype)
        return self.o_proj(o.reshape(1, T, self.n_head * self.head_dim))


class Qwen4SharedExpert(nn.Module):
    def __init__(self, tmap: dict, il: int, lora_rank: int, lora_alpha: float):
        super().__init__()
        p = f"blk.{il}."
        wg = dequantize_gguf_tensor(tmap[p + "ffn_gate_shexp.weight"], torch.bfloat16).cuda()
        wu = dequantize_gguf_tensor(tmap[p + "ffn_up_shexp.weight"], torch.bfloat16).cuda()
        wd = dequantize_gguf_tensor(tmap[p + "ffn_down_shexp.weight"], torch.bfloat16).cuda()
        self.gate = LoRALinear(wg, rank=lora_rank, alpha=lora_alpha)
        self.up = LoRALinear(wu, rank=lora_rank, alpha=lora_alpha)
        self.down = LoRALinear(wd, rank=lora_rank, alpha=lora_alpha)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.down(F.silu(self.gate(x)) * self.up(x))


class Qwen4SharedGate(nn.Module):
    def __init__(self, w: torch.Tensor):
        super().__init__()
        self.register_buffer("weight", w.float().contiguous(), persistent=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return F.linear(x.float(), self.weight) if self.weight.ndim == 2 else (x.float() * self.weight).sum(-1, keepdim=True)


class Qwen4Layer(nn.Module):
    def __init__(
        self,
        tmap: dict,
        il: int,
        cfg: Qwen4Config,
        expert_pack: ExpertsPack,
        staging: Optional[Qwen4StagingPool],
        lora_rank: int,
        lora_alpha: float,
        lora_targets: set[str],
        deterministic: bool,
    ):
        super().__init__()
        self.il = il
        p = f"blk.{il}."
        self.ple = Qwen4PLELayer(tmap, il, cfg) if il in cfg.ple_layers else None

        def _make_hc(kind: str) -> Qwen4HCMix:
            norm = dequantize_gguf_tensor(tmap[f"{p}hc_{kind}_norm.weight"], torch.float32).cuda()
            up = dequantize_gguf_tensor(tmap[f"{p}hc_{kind}_up.weight"], torch.bfloat16).cuda()
            if f"{p}hc_{kind}_down_inject.weight" in tmap:
                di = dequantize_gguf_tensor(tmap[f"{p}hc_{kind}_down_inject.weight"], torch.bfloat16).cuda()
                down, inj = di[: cfg.hc_lowrank], di[cfg.hc_lowrank :]
            else:
                down = dequantize_gguf_tensor(tmap[f"{p}hc_{kind}_down.weight"], torch.bfloat16).cuda()
                inj = dequantize_gguf_tensor(tmap[f"{p}hc_{kind}_inject.weight"], torch.bfloat16).cuda()
            return Qwen4HCMix(norm, down, up, inj, cfg.hc_count, cfg.rms_eps)

        self.hc_attn = _make_hc("attn")
        self.hc_ffn = _make_hc("ffn")

        attn_rank = lora_rank if "attn" in lora_targets else 0
        self.attn = (
            Qwen4GatedDeltaNet(tmap, il, cfg, attn_rank, lora_alpha)
            if cfg.recurrent_layers[il]
            else Qwen4FullAttn(tmap, il, cfg, attn_rank, lora_alpha)
        )

        router_w = dequantize_gguf_tensor(tmap[p + "ffn_gate_inp.weight"], torch.float32).cuda()
        sh_rank = lora_rank if "shared" in lora_targets else 0
        sh_exp = Qwen4SharedExpert(tmap, il, sh_rank, lora_alpha)
        sh_gate_w = dequantize_gguf_tensor(tmap[p + "ffn_gate_inp_shexp.weight"], torch.float32).cuda()
        sh_gate = Qwen4SharedGate(sh_gate_w)
        self.mlp = Qwen4FusedMoEBlock(
            router_weight=router_w,
            experts=expert_pack,
            shared_expert=sh_exp,
            shared_expert_gate=sh_gate,
            staging=staging,
            top_k=cfg.top_k,
            norm_topk_prob=True,
            route_scale=1.0,
            deterministic=deterministic,
        )

    def forward(self, res_hc: torch.Tensor, ctx: Qwen4Ctx, ple_emb: Optional[torch.Tensor] = None) -> torch.Tensor:
        if self.ple is not None and ple_emb is not None:
            res_hc = self.ple(res_hc, ple_emb, ctx)
        hc = self.hc_attn.hc
        H = res_hc.shape[-1] // hc
        mixed_a, inj_a = self.hc_attn(res_hc)
        ao = self.attn(mixed_a, ctx)
        res_hc = (res_hc.float() + (ao.float().unsqueeze(-2) * inj_a.unsqueeze(-1)).reshape(*res_hc.shape[:-1], hc * H)).to(res_hc.dtype)
        mixed_f, inj_f = self.hc_ffn(res_hc)
        fo = self.mlp(mixed_f)
        res_hc = (res_hc.float() + (fo.float().unsqueeze(-2) * inj_f.unsqueeze(-1)).reshape(*res_hc.shape[:-1], hc * H)).to(res_hc.dtype)
        return res_hc


class Qwen4LoRA(nn.Module):
    """Qwen4-35B-A3B direct-GGUF LoRA model compatible with `train.py` & K3 `fused_pack_loss`."""

    def __init__(
        self,
        gguf_path: str | Path,
        lora_rank: int = 16,
        lora_alpha: float = 32.0,
        lora_targets: str = "attn,shared",
        vram_budget_gb: float = 19.0,
        deterministic: bool = False,
        log=print,
    ):
        super().__init__()
        gguf = _import_gguf()
        t0 = time.time()
        reader = gguf.GGUFReader(str(gguf_path))
        tmap = {t.name: t for t in reader.tensors}
        self.cfg = Qwen4Config.from_gguf(reader)
        cfg = self.cfg
        self.lora_rank = int(lora_rank)
        self.lora_alpha = float(lora_alpha)
        self.lora_targets = {s.strip().lower() for s in lora_targets.split(",") if s.strip()}

        log(
            f"[Qwen4] arch=qwen4exp layers={cfg.n_layers} (ignoring blk.{cfg.n_layers}+ MTP), "
            f"H={cfg.hidden_size}, E={cfg.n_experts}, top_k={cfg.top_k}, vocab={cfg.vocab_size}, "
            f"lora_rank={self.lora_rank}, targets={sorted(self.lora_targets)}"
        )

        # Keep PLE table CPU-mmapped (11.52 GB IQ4_NL -> 0 GB VRAM)
        self.ple_table: Optional[Qwen4PLETable] = None
        if "per_layer_token_embd.weight" in tmap and cfg.ple_layers:
            self.ple_table = Qwen4PLETable(reader, tmap["per_layer_token_embd.weight"], cfg, device="cuda")
            ple_gb = tmap["per_layer_token_embd.weight"].n_bytes / 1e9
            log(f"[Qwen4] PLE table kept on CPU mmap ({ple_gb:.2f} GB, 0.00 GB VRAM)")

        # Load routed experts (native K1 formats kept intact; unsupported formats repacked to INT8_ROW)
        raw_experts = load_gguf_routed_experts(
            gguf_path,
            layer_indices=range(cfg.n_layers),
            pin_memory=True,
            fallback_int8=True,
            reader=reader,
            log=log,
        )
        resident, offload, plan = estimate_qwen4_vram_plan(
            raw_experts,
            vram_budget_gb=vram_budget_gb,
            dense_overhead_gb=6.3,
            prefer_resident_range=(10, 30),
        )
        off_set = set(offload)
        log(
            f"[Qwen4] Expert VRAM plan (budget={vram_budget_gb:.1f} GB): "
            f"{int(plan['n_resident'])}/{cfg.n_layers} layers resident ({plan['resident_experts_gb']:.2f} GB + "
            f"{plan['staging_gb']:.2f} GB staging), {int(plan['n_offload'])} offloaded ({plan['offload_experts_gb']:.2f} GB CPU pinned)"
        )

        packs: Dict[int, ExpertsPack] = {}
        for il in range(cfg.n_layers):
            dev = "cpu" if il in off_set else "cuda"
            packs[il] = pack_gguf_experts(raw_experts[il], device=dev, scale_device="cuda")
            raw_experts[il] = None
        self.staging = Qwen4StagingPool.from_experts(packs, offload, device="cuda")

        # Global non-expert weights -> BF16/FP32 on CUDA
        self.register_buffer("embed", dequantize_gguf_tensor(tmap["token_embd.weight"], torch.bfloat16).cuda(), persistent=False)
        out_t = tmap.get("output.weight", tmap["token_embd.weight"])
        self.register_buffer("lm_head", dequantize_gguf_tensor(out_t, torch.bfloat16).cuda(), persistent=False)
        hc_head_norm = dequantize_gguf_tensor(tmap["output_hc_norm.weight"], torch.float32).cuda()
        hc_head_down = dequantize_gguf_tensor(tmap["output_hc_down.weight"], torch.bfloat16).cuda()
        hc_head_up = dequantize_gguf_tensor(tmap["output_hc_up.weight"], torch.bfloat16).cuda()
        self.hc_head = Qwen4HCMix(hc_head_norm, hc_head_down, hc_head_up, None, cfg.hc_count, cfg.rms_eps)

        self.layers = nn.ModuleList()
        for il in range(cfg.n_layers):
            self.layers.append(
                Qwen4Layer(
                    tmap=tmap,
                    il=il,
                    cfg=cfg,
                    expert_pack=packs[il],
                    staging=self.staging,
                    lora_rank=self.lora_rank,
                    lora_alpha=self.lora_alpha,
                    lora_targets=self.lora_targets,
                    deterministic=deterministic,
                )
            )
            if il % 8 == 7 or il == cfg.n_layers - 1:
                log(f"  loaded L0..{il}  {time.time() - t0:4.1f}s  cuda {torch.cuda.memory_allocated() / 1e9:.2f} GB")

        # Freeze everything except LoRA parameters
        for name, p in self.named_parameters():
            p.requires_grad_("lora_" in name)

    def make_ctx(self, seg_lens: Sequence[int], device) -> Qwen4Ctx:
        return Qwen4Ctx(seg_lens, device, rope_dim=self.cfg.rope_dim, rope_theta=self.cfg.rope_theta)

    def trainable(self) -> List[nn.Parameter]:
        return [p for p in self.parameters() if p.requires_grad]

    def n_trainable(self) -> int:
        return sum(p.numel() for p in self.trainable())

    def adapter_state(self) -> Dict[str, torch.Tensor]:
        return {
            k: p.detach().float().cpu().contiguous()
            for k, p in self.named_parameters()
            if p.requires_grad
        }

    def save_adapter(self, path: str | Path, meta: Optional[dict] = None) -> None:
        m = {
            "model": "qwen4",
            "arm": "lora",
            "lora_rank": str(self.lora_rank),
            "lora_alpha": str(self.lora_alpha),
            "lora_targets": ",".join(sorted(self.lora_targets)),
        }
        m.update({k: str(v) for k, v in (meta or {}).items()})
        save_file(self.adapter_state(), str(path), metadata=m)

    def load_adapter(self, path: str | Path) -> None:
        sd = load_file(str(path))
        named = dict(self.named_parameters())
        with torch.no_grad():
            for k, v in sd.items():
                named[k].copy_(v.to(named[k].device, dtype=named[k].dtype))

    def hidden(self, ids: torch.Tensor, ctx: Qwen4Ctx, T=None, grad: bool = False, ckpt: bool = True, zero_msg: bool = False) -> torch.Tensor:
        use_grad = grad and torch.is_grad_enabled()
        ple_emb = self.ple_table.lookup(ids[0], ctx.seg_lens) if self.ple_table is not None else None
        with torch.set_grad_enabled(use_grad):
            x = F.embedding(ids, self.embed)  # [1, T, H] bf16
            res_hc = x.repeat(1, 1, self.cfg.hc_count)  # [1, T, 4*H]
            # Anchor gradient checkpointing at the first trainable layer (if input has no grad, checkpoint needs a tensor with grad or non-reentrant)
            if use_grad and not res_hc.requires_grad:
                res_hc = res_hc.detach().requires_grad_(True)
            for il, layer in enumerate(self.layers):
                p_arg = ple_emb if il in self.cfg.ple_layers else None
                if use_grad and ckpt:
                    res_hc = checkpoint(layer, res_hc, ctx, p_arg, use_reentrant=False)
                else:
                    res_hc = layer(res_hc, ctx, p_arg)
            out, _ = self.hc_head(res_hc)
            return out

    @torch.no_grad()
    def logits(self, ids: torch.Tensor, ctx: Qwen4Ctx, **kw) -> torch.Tensor:
        return F.linear(self.hidden(ids, ctx, **kw), self.lm_head).float()
