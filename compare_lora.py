#!/usr/bin/env python3
"""Standalone side-by-side Base vs LoRA inference comparison for Qwen4-35B-A3B."""
from __future__ import annotations

import argparse
import math
import os
import shutil
import sys
import textwrap
import time
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Set, Tuple

import torch
import torch.nn.functional as F
from safetensors import safe_open
from tokenizers import Tokenizer

ROOT = Path(__file__).resolve().parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from qwen4_model import (  # noqa: E402
    LoRALinear,
    Qwen4Config,
    Qwen4LoRA,
    _apply_partial_rope,
    _rms_w,
    grouped_rms_norm,
)

DEFAULT_PROMPTS = [
    "Describe an autumn evening in a small coastal town.",
    "Explain how a hash table works in three concise sentences.",
]

_FLA_GDN_OPS = None


def _get_fla_gdn_ops():
    """Import fla GDN kernels without colliding with repo-local `kernels/`."""
    global _FLA_GDN_OPS
    if _FLA_GDN_OPS is not None:
        return _FLA_GDN_OPS

    repo_root = str(ROOT)
    saved_path = list(sys.path)
    saved_kernels = {
        k: v for k, v in sys.modules.items() if k == "kernels" or k.startswith("kernels.")
    }
    try:
        sys.path = [p for p in sys.path if p not in ("", repo_root)]
        for k in list(saved_kernels):
            sys.modules.pop(k, None)
        os.environ.setdefault("TRITON_CACHE_DIR", "/tmp/triton_cache")
        os.environ.setdefault("TRITON_DEFAULT_FP_FUSION", "1")
        from fla.ops.gated_delta_rule import (  # type: ignore
            chunk_gated_delta_rule,
            fused_recurrent_gated_delta_rule,
        )

        _FLA_GDN_OPS = (chunk_gated_delta_rule, fused_recurrent_gated_delta_rule)
        return _FLA_GDN_OPS
    finally:
        sys.path[:] = saved_path
        for k in list(sys.modules):
            if k == "kernels" or k.startswith("kernels."):
                sys.modules.pop(k, None)
        sys.modules.update(saved_kernels)


def read_adapter_meta(adapter_path: Path) -> Tuple[int, float, str]:
    """Read LoRA hyperparameters from adapter safetensors metadata."""
    with safe_open(str(adapter_path), framework="pt") as f:
        meta = f.metadata() or {}
    rank = int(meta.get("lora_rank", 16))
    alpha = float(meta.get("lora_alpha", 32.0))
    targets = str(meta.get("lora_targets", "attn,shared"))
    return rank, alpha, targets


def prepare_lora_scaling(model: Qwen4LoRA) -> int:
    """Record original LoRA rank and base scale on every LoRALinear module."""
    count = 0
    for mod in model.modules():
        if isinstance(mod, LoRALinear) and mod.rank > 0:
            mod._orig_rank = mod.rank
            mod._base_scale = mod.scale
            count += 1
    return count


def set_lora_scale(model: Qwen4LoRA, scale: float) -> None:
    """Enable/disable or rescale LoRA adapters dynamically without reloading weights."""
    s = float(scale)
    for mod in model.modules():
        if isinstance(mod, LoRALinear) and hasattr(mod, "_orig_rank"):
            if s == 0.0:
                mod.rank = 0
                mod.scale = 0.0
            else:
                mod.rank = mod._orig_rank
                mod.scale = mod._base_scale * s


def encode_prompt(
    tk: Tokenizer,
    prompt: str,
    raw: bool = False,
    thinking: bool = False,
) -> Tuple[List[int], Set[int]]:
    """Encode prompt with Qwen4 chat template (or raw text) and return (ids, stop_ids)."""
    im_start = tk.token_to_id("<|im_start|>")
    im_end = tk.token_to_id("<|im_end|>")
    think_id = tk.token_to_id("<think>")
    end_think_id = tk.token_to_id("</think>")
    eot_id = tk.token_to_id("<|endoftext|>")

    im_start = 248045 if im_start is None else int(im_start)
    im_end = 248046 if im_end is None else int(im_end)
    think_id = 248068 if think_id is None else int(think_id)
    end_think_id = 248069 if end_think_id is None else int(end_think_id)
    eot_id = 248044 if eot_id is None else int(eot_id)
    stop_ids = {im_end, eot_id}

    if raw:
        return tk.encode(prompt, add_special_tokens=False).ids, stop_ids

    effort = "high" if thinking else "off"
    nl = tk.encode("\n", add_special_tokens=False).ids
    sys_ids = (
        [im_start]
        + tk.encode(f"system\nReasoning effort is set to {effort}.", add_special_tokens=False).ids
        + [im_end]
        + nl
    )
    user_ids = (
        [im_start]
        + tk.encode(f"user\n{prompt}", add_special_tokens=False).ids
        + [im_end]
        + nl
    )
    asst_ids = (
        [im_start]
        + tk.encode("assistant\n", add_special_tokens=False).ids
        + [think_id]
        + ([] if thinking else [end_think_id])
    )
    return sys_ids + user_ids + asst_ids, stop_ids


class Qwen4InferenceCache:
    """KV, GDN recurrent/conv, and PLE conv caches for single-stream autoregressive decoding."""

    def __init__(self, cfg: Qwen4Config, max_seq_len: int, device: torch.device | str = "cuda"):
        self.cfg = cfg
        self.device = torch.device(device)
        self.max_seq_len = int(max_seq_len)
        self.pos = 0

        self.ple_conv_state: Dict[int, Optional[torch.Tensor]] = {
            il: None for il in cfg.ple_layers
        }
        self.gdn_conv_state: List[Optional[torch.Tensor]] = [None] * cfg.n_layers
        self.gdn_ssm_state: List[Optional[torch.Tensor]] = [None] * cfg.n_layers
        self.kv_cache: Dict[int, Tuple[torch.Tensor, torch.Tensor]] = {}
        for il in range(cfg.n_layers):
            if not cfg.recurrent_layers[il]:
                k_buf = torch.empty(
                    (cfg.n_kv_head, self.max_seq_len, cfg.head_dim),
                    dtype=torch.bfloat16,
                    device=self.device,
                )
                v_buf = torch.empty(
                    (cfg.n_kv_head, self.max_seq_len, cfg.head_dim),
                    dtype=torch.bfloat16,
                    device=self.device,
                )
                self.kv_cache[il] = (k_buf, v_buf)

        pos_t = torch.arange(self.max_seq_len, device=self.device, dtype=torch.float32)
        inv = 1.0 / (
            cfg.rope_theta
            ** (torch.arange(0, cfg.rope_dim, 2, device=self.device, dtype=torch.float32) / cfg.rope_dim)
        )
        fr = torch.outer(pos_t, inv)
        emb = torch.cat((fr, fr), dim=-1)
        self.cos = emb.cos().to(torch.bfloat16)
        self.sin = emb.sin().to(torch.bfloat16)


@torch.no_grad()
def forward_cached(
    model: Qwen4LoRA,
    step_ids: torch.Tensor,
    history_ids: torch.Tensor,
    cache: Qwen4InferenceCache,
) -> torch.Tensor:
    """Run one prefill (T >= 1, pos == 0) or decode (T == 1, pos > 0) step and return last-token logits."""
    cfg = model.cfg
    T = int(step_ids.shape[1])
    if cache.pos != 0 and T != 1:
        raise ValueError(f"Incremental decode requires T=1 when pos>0, got pos={cache.pos}, T={T}")
    if cache.pos + T > cache.max_seq_len:
        raise ValueError(f"Sequence length {cache.pos + T} exceeds cache max_seq_len={cache.max_seq_len}")

    chunk_gdn, recurrent_gdn = _get_fla_gdn_ops()

    if model.ple_table is not None:
        if cache.pos == 0:
            ple_emb = model.ple_table.lookup(step_ids[0], [T])
        else:
            tail = history_ids[-cfg.ple_ngram_size :]
            ple_emb = model.ple_table.lookup(tail, [int(tail.shape[0])])[:, -1:, :]
    else:
        ple_emb = None

    x = F.embedding(step_ids, model.embed)
    res_hc = x.repeat(1, 1, cfg.hc_count)
    cos = cache.cos[cache.pos : cache.pos + T].unsqueeze(0)
    sin = cache.sin[cache.pos : cache.pos + T].unsqueeze(0)

    for il, layer in enumerate(model.layers):
        if layer.ple is not None and ple_emb is not None:
            ple = layer.ple
            k = grouped_rms_norm(F.linear(ple_emb, ple.key_w), ple.norm_key, ple.hc, ple.eps)
            q = grouped_rms_norm(res_hc, ple.norm_query, ple.hc, ple.eps)
            kr = k.float().view(*res_hc.shape[:-1], ple.hc, ple.H)
            qr = q.float().view(*res_hc.shape[:-1], ple.hc, ple.H)
            s = (kr * qr).sum(dim=-1, keepdim=True) / math.sqrt(float(ple.H))
            gate = torch.sigmoid(s.abs().clamp_min(1e-6).sqrt() * s.sign())
            v = F.linear(ple_emb, ple.val_w).float().unsqueeze(-2)
            gated = (v * gate).reshape_as(res_hc)
            normed = grouped_rms_norm(gated, ple.norm_conv, ple.hc, ple.eps).to(ple.conv_w.dtype)

            pad = (ple.kern - 1) * ple.dil
            seg = normed.transpose(1, 2)
            prev = cache.ple_conv_state[il]
            seg_pad = F.pad(seg, (pad, 0)) if prev is None else torch.cat((prev, seg), dim=-1)
            cache.ple_conv_state[il] = seg_pad[:, :, -pad:].contiguous()
            c = F.conv1d(seg_pad, ple.conv_w, bias=None, dilation=ple.dil, groups=ple.hc * ple.H)
            conv_out = F.silu(c.float()).transpose(1, 2)
            res_hc = (res_hc.float() + gated + conv_out).to(res_hc.dtype)

        hc = layer.hc_attn.hc
        H = res_hc.shape[-1] // hc
        mixed_a, inj_a = layer.hc_attn(res_hc)

        attn = layer.attn
        if cfg.recurrent_layers[il]:
            qkv_in = attn.qkv_proj(mixed_a)
            z = attn.z_proj(mixed_a).view(1, T, attn.v_heads, attn.s_dim)
            beta = torch.sigmoid(F.linear(mixed_a, attn.beta_w).float())
            alpha = F.linear(mixed_a, attn.alpha_w).float()
            g = F.softplus(alpha + attn.dt_bias) * attn.ssm_a

            pad = attn.conv_k - 1
            seg = qkv_in.transpose(1, 2)
            prev = cache.gdn_conv_state[il]
            seg_pad = F.pad(seg, (pad, 0)) if prev is None else torch.cat((prev, seg), dim=-1)
            cache.gdn_conv_state[il] = seg_pad[:, :, -pad:].contiguous()
            c = F.conv1d(seg_pad, attn.conv_w, bias=None, groups=attn.conv_dim)
            conv_qkv = F.silu(c).transpose(1, 2)

            q, k, v = torch.split(conv_qkv, [attn.key_dim, attn.key_dim, attn.val_dim], dim=-1)
            q = q.view(1, T, attn.k_heads, attn.s_dim)
            k = k.view(1, T, attn.k_heads, attn.s_dim)
            v = v.view(1, T, attn.v_heads, attn.s_dim)
            rep = attn.v_heads // attn.k_heads
            if rep > 1:
                q = q.repeat(1, 1, rep, 1)
                k = k.repeat(1, 1, rep, 1)

            gdn_fn = chunk_gdn if T > 1 else recurrent_gdn
            o, final_state = gdn_fn(
                q=q,
                k=k,
                v=v,
                g=g,
                beta=beta,
                initial_state=cache.gdn_ssm_state[il],
                output_final_state=True,
                use_qk_l2norm_in_kernel=True,
            )
            cache.gdn_ssm_state[il] = final_state
            o = _rms_w(o, attn.o_norm, attn.eps) * torch.sigmoid(z.float()).to(o.dtype)
            ao = attn.o_proj(o.reshape(1, T, attn.val_dim))
        else:
            qg = attn.q_proj(mixed_a).view(T, attn.n_head, 2 * attn.head_dim)
            q, gate = qg.split([attn.head_dim, attn.head_dim], dim=-1)
            q = _rms_w(q, attn.q_norm, attn.eps).transpose(0, 1)
            k = _rms_w(attn.k_proj(mixed_a).view(T, attn.n_kv, attn.head_dim), attn.k_norm, attn.eps).transpose(0, 1)
            v = attn.v_proj(mixed_a).view(T, attn.n_kv, attn.head_dim).transpose(0, 1)

            q = _apply_partial_rope(q, cos, sin)
            k = _apply_partial_rope(k, cos, sin)

            k_buf, v_buf = cache.kv_cache[il]
            k_buf[:, cache.pos : cache.pos + T, :] = k
            v_buf[:, cache.pos : cache.pos + T, :] = v
            k_all = k_buf[:, : cache.pos + T, :]
            v_all = v_buf[:, : cache.pos + T, :]

            rep = attn.n_head // attn.n_kv
            if rep > 1:
                k_all = k_all.repeat_interleave(rep, dim=0)
                v_all = v_all.repeat_interleave(rep, dim=0)

            o = F.scaled_dot_product_attention(
                q.unsqueeze(0),
                k_all.unsqueeze(0),
                v_all.unsqueeze(0),
                is_causal=(T > 1),
                scale=attn.head_dim**-0.5,
            )[0].transpose(0, 1)
            o = o * torch.sigmoid(gate.float()).to(o.dtype)
            ao = attn.o_proj(o.reshape(1, T, attn.n_head * attn.head_dim))

        res_hc = (
            res_hc.float()
            + (ao.float().unsqueeze(-2) * inj_a.unsqueeze(-1)).reshape(*res_hc.shape[:-1], hc * H)
        ).to(res_hc.dtype)
        mixed_f, inj_f = layer.hc_ffn(res_hc)
        fo = layer.mlp(mixed_f)
        res_hc = (
            res_hc.float()
            + (fo.float().unsqueeze(-2) * inj_f.unsqueeze(-1)).reshape(*res_hc.shape[:-1], hc * H)
        ).to(res_hc.dtype)

    cache.pos += T
    out, _ = model.hc_head(res_hc)
    return F.linear(out[:, -1, :], model.lm_head).float()


def sample_next_token(
    logits_1d: torch.Tensor,
    temperature: float,
    top_p: float,
    generator: torch.Generator,
) -> int:
    """Sample next token ID with temperature and nucleus (top-p) filtering."""
    if temperature <= 0.0:
        return int(logits_1d.argmax(dim=-1).item())

    scaled = logits_1d / float(temperature)
    if 0.0 < top_p < 1.0:
        sorted_logits, sorted_idx = torch.sort(scaled, descending=True)
        probs = F.softmax(sorted_logits, dim=-1)
        cum_probs = torch.cumsum(probs, dim=-1)
        remove_mask = (cum_probs - probs) > float(top_p)
        remove_mask[0] = False
        sorted_logits = sorted_logits.masked_fill(remove_mask, float("-inf"))
        probs = F.softmax(sorted_logits, dim=-1)
        choice = torch.multinomial(probs, num_samples=1, generator=generator)
        return int(sorted_idx.gather(-1, choice).item())

    probs = F.softmax(scaled, dim=-1)
    return int(torch.multinomial(probs, num_samples=1, generator=generator).item())


@torch.no_grad()
def generate(
    model: Qwen4LoRA,
    tk: Tokenizer,
    prompt_ids: Sequence[int],
    max_tokens: int,
    temperature: float,
    top_p: float,
    stop_ids: Set[int],
    seed: int,
) -> Tuple[str, int, float]:
    """Generate up to `max_tokens` using incremental cache and return (text, n_tokens, tok_s)."""
    cache = Qwen4InferenceCache(model.cfg, max_seq_len=len(prompt_ids) + max_tokens + 4, device="cuda")
    gen = torch.Generator(device="cuda").manual_seed(seed)

    history = list(prompt_ids)
    history_t = torch.tensor(history, dtype=torch.long, device="cpu")
    step_ids = torch.tensor([history], dtype=torch.long, device="cuda")

    torch.cuda.synchronize()
    t0 = time.perf_counter()

    logits = forward_cached(model, step_ids, history_t, cache)
    gen_ids: List[int] = []
    for step in range(max_tokens):
        tok_id = sample_next_token(logits[0], temperature=temperature, top_p=top_p, generator=gen)
        if tok_id in stop_ids:
            break
        gen_ids.append(tok_id)
        if step + 1 >= max_tokens:
            break
        history.append(tok_id)
        history_t = torch.tensor(history, dtype=torch.long, device="cpu")
        step_ids = torch.tensor([[tok_id]], dtype=torch.long, device="cuda")
        logits = forward_cached(model, step_ids, history_t, cache)

    torch.cuda.synchronize()
    elapsed = max(time.perf_counter() - t0, 1e-6)
    del cache
    text = tk.decode(gen_ids, skip_special_tokens=False)
    n_tok = len(gen_ids)
    return text, n_tok, n_tok / elapsed


@torch.no_grad()
def verify_cache_parity(model: Qwen4LoRA, prompt_ids: Sequence[int], n_decode: int = 4) -> None:
    """Verify cached prefill+decode logits match uncached `model.logits()`."""
    saved_det = [layer.mlp.deterministic for layer in model.layers]
    for layer in model.layers:
        layer.mlp.deterministic = True
    try:
        cache = Qwen4InferenceCache(model.cfg, max_seq_len=len(prompt_ids) + n_decode + 2, device="cuda")
        history = list(prompt_ids)
        history_t = torch.tensor(history, dtype=torch.long, device="cpu")
        cached_logits: List[torch.Tensor] = []

        lg = forward_cached(model, torch.tensor([history], dtype=torch.long, device="cuda"), history_t, cache)
        cached_logits.append(lg[0].cpu())
        for _ in range(n_decode):
            nxt = int(lg[0].argmax(dim=-1).item())
            history.append(nxt)
            history_t = torch.tensor(history, dtype=torch.long, device="cpu")
            lg = forward_cached(model, torch.tensor([[nxt]], dtype=torch.long, device="cuda"), history_t, cache)
            cached_logits.append(lg[0].cpu())
        del cache

        full_ids = torch.tensor([history], dtype=torch.long, device="cuda")
        ref_all = model.logits(full_ids, model.make_ctx([len(history)], "cuda"))[0].cpu()
    finally:
        for layer, det in zip(model.layers, saved_det):
            layer.mlp.deterministic = det

    start = len(prompt_ids) - 1
    max_diff = 0.0
    max_mean_diff = 0.0
    min_cos_sim = 1.0
    all_argmax_match = True
    print("[VerifyCache] Comparing cached prefill + 4 decode steps vs uncached model.logits():")
    for idx, c_lg in enumerate(cached_logits):
        r_lg = ref_all[start + idx]
        abs_err = (c_lg - r_lg).abs()
        diff = float(abs_err.max().item())
        mean_diff = float(abs_err.mean().item())
        cos_sim = float(F.cosine_similarity(c_lg.unsqueeze(0), r_lg.unsqueeze(0)).item())
        max_diff = max(max_diff, diff)
        max_mean_diff = max(max_mean_diff, mean_diff)
        min_cos_sim = min(min_cos_sim, cos_sim)
        c_top = int(c_lg.argmax().item())
        r_top = int(r_lg.argmax().item())
        match = c_top == r_top
        all_argmax_match = all_argmax_match and match
        print(
            f"  step={idx} ({'prefill' if idx == 0 else 'decode '}) "
            f"max_abs_diff={diff:.4f} mean_abs_diff={mean_diff:.5f} cos_sim={cos_sim:.6f} "
            f"argmax_match={match} ({c_top} vs {r_top})"
        )

    if not all_argmax_match or min_cos_sim <= 0.99 or max_diff >= 2.5:
        raise RuntimeError(
            f"Cache parity check failed: all_argmax_match={all_argmax_match}, "
            f"max_diff={max_diff:.4f}, max_mean_diff={max_mean_diff:.5f}, min_cos_sim={min_cos_sim:.6f}"
        )
    print(
        f"[VerifyCache] PASS (max_abs_diff={max_diff:.4f}, max_mean_diff={max_mean_diff:.5f}, "
        f"min_cos_sim={min_cos_sim:.6f}, all argmax matched)"
    )


def _wrap_column(text: str, col_w: int) -> List[str]:
    cleaned = text.replace("\r\n", "\n").replace("\r", "\n").expandtabs(4)
    lines: List[str] = []
    for para in cleaned.split("\n"):
        if not para:
            lines.append("")
        else:
            lines.extend(
                textwrap.wrap(
                    para,
                    width=col_w,
                    replace_whitespace=False,
                    drop_whitespace=True,
                    break_long_words=True,
                    break_on_hyphens=False,
                )
                or [""]
            )
    return lines or [""]


def print_side_by_side(
    prompt_idx: int,
    total_prompts: int,
    prompt: str,
    base_text: str,
    base_stats: Tuple[int, float],
    lora_text: str,
    lora_stats: Tuple[int, float],
    scale: float,
    width: int,
) -> None:
    """Print [BASE] and [LORA] generations side by side in two wrapped columns."""
    col_w = max(36, (width - 3) // 2)
    sep = "=" * (col_w * 2 + 3)
    mid_sep = "-" * col_w + "-+-" + "-" * col_w

    base_hdr = f"[BASE] ({base_stats[0]} tok, {base_stats[1]:.1f} tok/s)"
    lora_hdr = f"[LORA] (scale={scale:g}, {lora_stats[0]} tok, {lora_stats[1]:.1f} tok/s)"
    left_lines = _wrap_column(base_text.strip(), col_w)
    right_lines = _wrap_column(lora_text.strip(), col_w)
    n_rows = max(len(left_lines), len(right_lines))
    left_lines += [""] * (n_rows - len(left_lines))
    right_lines += [""] * (n_rows - len(right_lines))

    print()
    print(sep)
    print(f"PROMPT {prompt_idx}/{total_prompts}: {prompt}")
    print(sep)
    print(f"{base_hdr:<{col_w}} | {lora_hdr}")
    print(mid_sep)
    for l_line, r_line in zip(left_lines, right_lines):
        print(f"{l_line:<{col_w}} | {r_line}")
    print(sep)


def parse_args() -> argparse.Namespace:
    ap = argparse.ArgumentParser(description="Side-by-side Base vs LoRA inference for Qwen4-35B-A3B")
    ap.add_argument("--gguf", required=True, help="Path to Qwen4 GGUF model file")
    ap.add_argument("--tokenizer", default=None, help="Path to tokenizer.json (defaults to <gguf_dir>/tokenizer.json)")
    ap.add_argument("--adapter", required=True, help="Path to LoRA adapter .safetensors")
    ap.add_argument("--scale", type=float, default=1.0, help="LoRA adapter scale multiplier")
    ap.add_argument("--vram-budget", type=float, default=19.0, help="VRAM budget in GB for expert residency")
    ap.add_argument("--prompt", action="append", default=None, help="Prompt string (can be passed multiple times)")
    ap.add_argument("--max-tokens", type=int, default=200, help="Maximum tokens to generate per side")
    ap.add_argument("--temperature", type=float, default=0.7, help="Sampling temperature")
    ap.add_argument("--top-p", type=float, default=0.9, help="Nucleus sampling top-p")
    ap.add_argument("--seed", type=int, default=42, help="Base RNG seed for paired sampling")
    ap.add_argument("--raw", action="store_true", help="Pass prompts without chat template wrapping")
    ap.add_argument("--thinking", action="store_true", help="Enable <think> reasoning in Qwen4 chat template")
    ap.add_argument("--width", type=int, default=0, help="Total table width (0 = auto terminal width)")
    ap.add_argument("--deterministic", action="store_true", help="Use K4 deterministic MoE kernels")
    ap.add_argument("--verify-cache", action="store_true", help="Check cached forward parity against model.logits()")
    return ap.parse_args()


def main() -> None:
    args = parse_args()
    gguf_path = Path(args.gguf)
    adapter_path = Path(args.adapter)
    tok_path = Path(args.tokenizer) if args.tokenizer else (gguf_path.parent / "tokenizer.json")

    if not gguf_path.exists():
        raise FileNotFoundError(f"GGUF file not found: {gguf_path}")
    if not adapter_path.exists():
        raise FileNotFoundError(f"Adapter file not found: {adapter_path}")
    if not tok_path.exists():
        raise FileNotFoundError(f"Tokenizer file not found: {tok_path}")

    if args.width > 0:
        width = args.width
    else:
        term_w = shutil.get_terminal_size(fallback=(120, 40)).columns
        width = max(80, min(160, term_w))

    prompts = args.prompt if args.prompt else list(DEFAULT_PROMPTS)
    lora_rank, lora_alpha, lora_targets = read_adapter_meta(adapter_path)
    print(
        f"[CompareLoRA] Loading tokenizer={tok_path} | adapter={adapter_path} "
        f"(rank={lora_rank}, alpha={lora_alpha}, targets={lora_targets}, scale={args.scale})"
    )
    tk = Tokenizer.from_file(str(tok_path))

    model = Qwen4LoRA(
        gguf_path=gguf_path,
        lora_rank=lora_rank,
        lora_alpha=lora_alpha,
        lora_targets=lora_targets,
        vram_budget_gb=args.vram_budget,
        deterministic=args.deterministic,
        log=print,
    )
    model.load_adapter(adapter_path)
    model.eval()
    n_lora_mods = prepare_lora_scaling(model)
    print(
        f"[CompareLoRA] Model ready ({n_lora_mods} LoRA linears, "
        f"cuda={torch.cuda.memory_allocated() / 1e9:.2f} GB)"
    )

    if args.verify_cache:
        check_ids, _ = encode_prompt(tk, prompts[0], raw=args.raw, thinking=args.thinking)
        set_lora_scale(model, args.scale)
        verify_cache_parity(model, check_ids)

    for idx, prompt in enumerate(prompts, start=1):
        prompt_ids, stop_ids = encode_prompt(tk, prompt, raw=args.raw, thinking=args.thinking)
        seed = args.seed + idx - 1

        set_lora_scale(model, 0.0)
        base_text, base_n, base_tps = generate(
            model,
            tk,
            prompt_ids,
            max_tokens=args.max_tokens,
            temperature=args.temperature,
            top_p=args.top_p,
            stop_ids=stop_ids,
            seed=seed,
        )

        set_lora_scale(model, args.scale)
        lora_text, lora_n, lora_tps = generate(
            model,
            tk,
            prompt_ids,
            max_tokens=args.max_tokens,
            temperature=args.temperature,
            top_p=args.top_p,
            stop_ids=stop_ids,
            seed=seed,
        )

        print_side_by_side(
            prompt_idx=idx,
            total_prompts=len(prompts),
            prompt=prompt,
            base_text=base_text,
            base_stats=(base_n, base_tps),
            lora_text=lora_text,
            lora_stats=(lora_n, lora_tps),
            scale=args.scale,
            width=width,
        )


if __name__ == "__main__":
    main()
