"""Ling-3.0-tiny (BailingMoeV3, 8B-A1.3B) for loop-adapter training on one 16 GB GPU. 2026-12-06.

Our own implementation, not the HF modeling file, because independent reviews found (and we confirmed) that the HF code
  * lets MLA see future tokens (SDPA mask is None for unpadded batches, MLA then calls eager attention unmasked),
  * runs routed experts under @torch.no_grad() in eval mode, and
  * disables the KDA padding mask.
Here: MLA = SDPA is_causal per packed segment; experts are a differentiable sorted dispatch; KDA uses fla's chunk_kda
with cu_seqlens (packed segments never see each other). tests/ checks causality, isolation and identity.

Semantics follow the llama.cpp bailingmoe3 loop runtime used by InsanelyBiased Strata so an adapter exports
to GGUF with no train/serve mismatch:
  prelude L0..3 once -> core L4..19 pass 0 (no adapter) -> core pass 1 restarts from the prelude output, each core
  layer reads the 16 pass-0 core outputs through a depth-attention reader (one query per site) and gates its
  sub-layer INPUT:  a = ctrl_attn(h, m_attn);  h1 = h + attn(norm(a));  f = ctrl_ffn(h1, m_ffn);  out = h1 + ffn(norm(f))
  -> coda L20..23 -> norm -> lm_head.
  ctrl(x, m) = x - tanh(F r) * x + tanh(G r) * m,  r = D [rms(x); rms(m)]   (FP32, weightless rms, eps 1e-6)
Arms: 'loop' (above, T=2), 'onepass' (a single core pass with a zero-init low-rank residual at the same two input
sites per core layer: the matched 1-pass control), 'base' (no adapter).

Storage: routed experts int8 (per-row absmax), everything else BF16 (A_log, dt_bias, router FP32). ~9.4 GB.
"""
from __future__ import annotations

import json
import os
import math
import time
from pathlib import Path

import torch
import torch.nn as nn
import torch.nn.functional as F
from safetensors import safe_open
from safetensors.torch import load_file, save_file
from torch.utils.checkpoint import checkpoint

def _import_fla():
    import sys
    repo_root = str(Path(__file__).resolve().parent)
    saved_path = list(sys.path)
    saved_kernels = {k: v for k, v in sys.modules.items() if k == "kernels" or k.startswith("kernels.")}
    try:
        sys.path = [p for p in sys.path if p not in ("", repo_root)]
        for k in list(saved_kernels):
            sys.modules.pop(k, None)
        from fla.modules import FusedRMSNormGated, ShortConvolution
        from fla.ops.kda import chunk_kda
        return FusedRMSNormGated, ShortConvolution, chunk_kda
    finally:
        sys.path[:] = saved_path
        for k in list(sys.modules):
            if k == "kernels" or k.startswith("kernels."):
                sys.modules.pop(k, None)
        sys.modules.update(saved_kernels)


FusedRMSNormGated, ShortConvolution, chunk_kda = _import_fla()

N_LAYERS, HIDDEN, VOCAB = 24, 1536, 157184
CORE_START, CORE_END = 4, 20
N_CORE = CORE_END - CORE_START
N_HEAD, HEAD_DIM = 16, 128                      # KDA heads
QK_NOPE, QK_ROPE, V_DIM, KV_RANK, Q_RANK = 128, 64, 128, 512, 256
N_EXP, TOP_K, N_GROUP, TOPK_GROUP, ROUTE_SCALE = 128, 8, 8, 4, 2.5
EPS = 1e-6
ROPE_THETA = 6_000_000.0
KDA_LOWER = -5.0
DEFAULT_PATH = os.environ.get("LING_MODEL_DIR", str(Path(__file__).resolve().parent / "models" / "Ling-3.0-tiny"))


def is_mla(il: int) -> bool:
    return (il + 1) % 4 == 0


def rms(x: torch.Tensor, eps: float = EPS) -> torch.Tensor:
    """Weightless RMS norm in FP32 (ggml_rms_norm)."""
    x = x.float()
    return x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + eps)


def rms_w(x: torch.Tensor, w: torch.Tensor, eps: float = EPS) -> torch.Tensor:
    """BailingMoeV3RMSNorm: normalize in FP32, cast back, scale by the weight."""
    return w * rms(x, eps).to(x.dtype)


# ------------------------------------------------------------------------------------------------------------------
# frozen storage
# ------------------------------------------------------------------------------------------------------------------
def q8(w: torch.Tensor):
    """Per-row absmax int8 over the last dim. w [..., rows, cols] -> (int8, scale [..., rows, 1] bf16)."""
    w = w.float()
    s = w.abs().amax(-1, keepdim=True).clamp_min(1e-8) / 127.0
    return torch.round(w / s).clamp(-127, 127).to(torch.int8), s.to(torch.bfloat16)


def dq8(q: torch.Tensor, s: torch.Tensor) -> torch.Tensor:
    return q.to(torch.bfloat16) * s


class Ctx:
    """Per-batch geometry of a packed sequence (B=1): segment bounds, RoPE tables."""

    def __init__(self, seg_lens: list[int], device):
        self.seg_lens = seg_lens
        self.T = sum(seg_lens)
        self.cu = torch.tensor([0] + list(_cumsum(seg_lens)), dtype=torch.long, device=device)
        pos = torch.cat([torch.arange(n, device=device) for n in seg_lens]).float()
        inv = 1.0 / (ROPE_THETA ** (torch.arange(0, QK_ROPE, 2, device=device).float() / QK_ROPE))
        fr = torch.outer(pos, inv)
        emb = torch.cat([fr, fr], -1)
        self.cos, self.sin = emb.cos().to(torch.bfloat16), emb.sin().to(torch.bfloat16)   # [T, 64]


def _cumsum(xs):
    t = 0
    for x in xs:
        t += x
        yield t


def _rope_interleave(x, cos, sin):
    """x [..., T, 64] interleaved pairs -> HF apply_rotary_pos_emb_interleave."""
    *lead, d = x.shape
    x = x.view(*lead, d // 2, 2).transpose(-1, -2).reshape(*lead, d)
    x1, x2 = x[..., : d // 2], x[..., d // 2:]
    rot = torch.cat([-x2, x1], -1)
    return x * cos + rot * sin


# ------------------------------------------------------------------------------------------------------------------
# layers
# ------------------------------------------------------------------------------------------------------------------
class KDA(nn.Module):
    def __init__(self, g):
        super().__init__()
        D = N_HEAD * HEAD_DIM
        self.q_proj, self.k_proj, self.v_proj = g("q_proj.weight"), g("k_proj.weight"), g("v_proj.weight")
        self.f_proj, self.g_proj, self.b_proj = g("f_proj.weight"), g("g_proj.weight"), g("b_proj.weight")
        self.o_proj = g("o_proj.weight")
        self.A_log = g("A_log", torch.float32)
        self.dt_bias = g("dt_bias", torch.float32)
        self.convs = nn.ModuleList()
        for n in ("q", "k", "v"):
            c = ShortConvolution(D, 4, bias=False, activation="silu", device="cuda", dtype=torch.bfloat16)
            with torch.no_grad():
                c.weight.copy_(g(f"{n}_conv1d.weight"))
            self.convs.append(c)
        self.o_norm = FusedRMSNormGated(HEAD_DIM, eps=EPS, activation="sigmoid", device="cuda", dtype=torch.bfloat16)
        with torch.no_grad():
            self.o_norm.weight.copy_(g("o_norm.weight"))

    def forward(self, x, ctx: Ctx):
        cu = ctx.cu
        q, _ = self.convs[0](F.linear(x, self.q_proj), cu_seqlens=cu)
        k, _ = self.convs[1](F.linear(x, self.k_proj), cu_seqlens=cu)
        v, _ = self.convs[2](F.linear(x, self.v_proj), cu_seqlens=cu)
        gate = F.linear(x, self.f_proj)
        beta = F.linear(x, self.b_proj).float().sigmoid()
        sh = lambda t: t.view(1, ctx.T, N_HEAD, HEAD_DIM)
        o, _ = chunk_kda(q=sh(q), k=sh(k), v=sh(v), g=sh(gate), beta=beta.view(1, ctx.T, N_HEAD),
                         A_log=self.A_log, dt_bias=self.dt_bias, initial_state=None, output_final_state=False,
                         use_qk_l2norm_in_kernel=True, use_gate_in_kernel=True, safe_gate=True,
                         lower_bound=KDA_LOWER, cu_seqlens=cu)
        og = sh(F.linear(x, self.g_proj))
        o = self.o_norm(o, og).reshape(1, ctx.T, N_HEAD * HEAD_DIM)
        return F.linear(o, self.o_proj)


class MLA(nn.Module):
    def __init__(self, g):
        super().__init__()
        self.q_a, self.q_a_norm, self.q_b = g("q_a_proj.weight"), g("q_a_layernorm.weight"), g("q_b_proj.weight")
        self.kv_a, self.kv_a_norm, self.kv_b = (g("kv_a_proj_with_mqa.weight"), g("kv_a_layernorm.weight"),
                                                g("kv_b_proj.weight"))
        self.g_proj, self.dense = g("g_proj.weight"), g("dense.weight")

    def forward(self, x, ctx: Ctx):
        T = ctx.T
        q = F.linear(rms_w(F.linear(x, self.q_a), self.q_a_norm), self.q_b).view(T, N_HEAD, QK_NOPE + QK_ROPE)
        q_pass, q_rot = q.split([QK_NOPE, QK_ROPE], -1)
        ckv = F.linear(x, self.kv_a).view(T, KV_RANK + QK_ROPE)
        k_pass, k_rot = ckv.split([KV_RANK, QK_ROPE], -1)
        kv = F.linear(rms_w(k_pass, self.kv_a_norm), self.kv_b).view(T, N_HEAD, QK_NOPE + V_DIM)
        k_pass, v = kv.split([QK_NOPE, V_DIM], -1)
        cos, sin = ctx.cos, ctx.sin
        q_rot = _rope_interleave(q_rot.transpose(0, 1), cos, sin)              # [H, T, 64]
        k_rot = _rope_interleave(k_rot.unsqueeze(0), cos, sin)                  # [1, T, 64]
        qh = torch.cat([q_pass.transpose(0, 1), q_rot], -1)                     # [H, T, 192]
        kh = torch.cat([k_pass.transpose(0, 1), k_rot.expand(N_HEAD, -1, -1)], -1)
        vh = v.transpose(0, 1)                                                  # [H, T, 128]
        outs = []
        for a, b in zip(ctx.cu[:-1].tolist(), ctx.cu[1:].tolist()):           # causal within each segment only
            outs.append(F.scaled_dot_product_attention(qh[None, :, a:b], kh[None, :, a:b], vh[None, :, a:b],
                                                       is_causal=True, scale=(QK_NOPE + QK_ROPE) ** -0.5)[0])
        o = torch.cat(outs, 1).transpose(0, 1)                                  # [T, H, 128]
        gate = torch.sigmoid(F.linear(x, self.g_proj).float()).to(o.dtype).view(T, N_HEAD, 1)
        return F.linear((o * gate).reshape(1, T, N_HEAD * V_DIM), self.dense)


class DenseMLP(nn.Module):
    def __init__(self, g):
        super().__init__()
        self.gate, self.up, self.down = g("gate_proj.weight"), g("up_proj.weight"), g("down_proj.weight")

    def forward(self, x):
        return F.linear(F.silu(F.linear(x, self.gate)) * F.linear(x, self.up), self.down)


class MoE(nn.Module):
    """Sigmoid router + expert_bias for selection (group-limited top-k), unbiased normalized weights x 2.5,
    int8 experts in a sorted dispatch (differentiable w.r.t. the input and the routing weights), + shared expert."""

    def __init__(self, g, il, sh):
        super().__init__()
        self.router = g("gate.weight", torch.float32)
        self.expert_bias = g("gate.expert_bias", torch.float32)
        self.is_native_gguf = False
        self.experts_pack = None
        I = 512
        if _EXPERTS is not None:
            e = _EXPERTS[il]
            if "gate_raw" in e:                  # native GGUF blocks (Q8_0 / Q6_K / IQ3_XXS / IQ3_S)
                from kernels.moe import pack_gguf_experts
                self.is_native_gguf = True
                self.experts_pack = pack_gguf_experts(e, device="cuda")
                self.gu_q = self.experts_pack.w_gate   # alias for frozen-base probe compatibility
                self.gu_s = None
                self.dn_q = self.experts_pack.w_dn
                self.dn_s = None
            else:                                # int8 per-row format from tools/gguf_experts_to_q8.py
                self.gu_q, self.gu_s, self.dn_q, self.dn_s = (e["gu_q"].cuda(), e["gu_s"].cuda(), e["dn_q"].cuda(),
                                                              e["dn_s"].cuda())
            self.sh_gate, self.sh_up, self.sh_down = (g("shared_experts.gate_proj.weight"),
                                                      g("shared_experts.up_proj.weight"),
                                                      g("shared_experts.down_proj.weight"))
            return
        P = f"model.layers.{il}.mlp.experts."
        gu = torch.empty(N_EXP, 2 * I, HIDDEN, dtype=torch.bfloat16)
        dn = torch.empty(N_EXP, HIDDEN, I, dtype=torch.bfloat16)
        for e in range(N_EXP):
            gu[e, :I] = sh.get(f"{P}{e}.gate_proj.weight")
            gu[e, I:] = sh.get(f"{P}{e}.up_proj.weight")
            dn[e] = sh.get(f"{P}{e}.down_proj.weight")
        self.gu_q, self.gu_s = q8(gu.cuda())
        self.dn_q, self.dn_s = q8(dn.cuda())
        self.sh_gate, self.sh_up, self.sh_down = (g("shared_experts.gate_proj.weight"), g("shared_experts.up_proj.weight"),
                                                  g("shared_experts.down_proj.weight"))

    def route(self, x2, logit_delta=None):
        logits = F.linear(x2.float(), self.router)
        if logit_delta is not None:
            logits = logits + (logit_delta(x2) if callable(logit_delta) else logit_delta)
        scores = logits.sigmoid()
        sel = (scores + self.expert_bias).detach()
        gs = sel.view(-1, N_GROUP, N_EXP // N_GROUP).topk(2, -1)[0].sum(-1)
        gidx = gs.topk(TOPK_GROUP, -1, sorted=False)[1]
        gmask = torch.zeros_like(gs).scatter_(1, gidx, 1.0).bool()
        smask = gmask.unsqueeze(-1).expand(-1, N_GROUP, N_EXP // N_GROUP).reshape(-1, N_EXP)
        idx = sel.masked_fill(~smask, float("-inf")).topk(TOP_K, -1)[1]
        w = scores.gather(1, idx)
        w = w / (w.sum(-1, keepdim=True) + 1e-20) * ROUTE_SCALE
        return idx, w

    batch_invariant = False   # tests only: every expert runs on all tokens, so matmul shapes never depend on routing
    kernel_mode = "ref"       # "ref" (PyTorch reference) or "fused" (Strata CUDA K1+K2 kernels)
    deterministic = False     # K4: batch-invariant fused kernels (fixed k=0..7 reduction order, no atomics)

    def _get_experts_pack(self):
        if self.experts_pack is None:
            from kernels.moe import pack_int8_experts
            self.experts_pack = pack_int8_experts(self.gu_q, self.gu_s, self.dn_q, self.dn_s)
        return self.experts_pack

    def forward(self, x, logit_delta=None):
        if MoE.kernel_mode == "fused" or self.is_native_gguf:
            from kernels.moe import fused_moe_forward
            y = fused_moe_forward(
                x,
                self.router,
                self.expert_bias,
                self._get_experts_pack(),
                logit_delta=logit_delta,
                top_k=TOP_K,
                n_group=N_GROUP,
                topk_group=TOPK_GROUP,
                route_scale=ROUTE_SCALE,
                deterministic=(MoE.deterministic or MoE.batch_invariant),
            )
            shared = F.linear(F.silu(F.linear(x, self.sh_gate)) * F.linear(x, self.sh_up), self.sh_down)
            return y + shared
        B, T, H = x.shape
        x2 = x.reshape(-1, H)
        idx, w = self.route(x2, logit_delta)
        if MoE.batch_invariant:
            gu, dn = dq8(self.gu_q, self.gu_s), dq8(self.dn_q, self.dn_s)
            y = torch.zeros(x2.shape[0], H, device=x.device, dtype=torch.float32)
            for e in range(N_EXP):
                hit = (idx == e)
                if hit.any():
                    a, b = F.linear(x2, gu[e]).chunk(2, -1)
                    ye = F.linear(F.silu(a) * b, dn[e]).float()
                    y = y + ye * (w * hit).sum(-1, keepdim=True)
            shared = F.linear(F.silu(F.linear(x, self.sh_gate)) * F.linear(x, self.sh_up), self.sh_down)
            return y.to(x.dtype).view(B, T, H) + shared
        flat = idx.reshape(-1)
        order = torch.argsort(flat, stable=True)
        counts = torch.bincount(flat, minlength=N_EXP).tolist()
        xs = x2[order // TOP_K]
        gu, dn = dq8(self.gu_q, self.gu_s), dq8(self.dn_q, self.dn_s)
        outs, s = [], 0
        for e, c in enumerate(counts):
            if c:
                a, b = F.linear(xs[s:s + c], gu[e]).chunk(2, -1)
                outs.append(F.linear(F.silu(a) * b, dn[e]))
                s += c
        y = torch.cat(outs, 0).float() * w.reshape(-1)[order].unsqueeze(-1)
        inv = torch.empty_like(order)
        inv[order] = torch.arange(order.numel(), device=order.device)
        y = y[inv].view(-1, TOP_K, H).sum(1).to(x.dtype).view(B, T, H)
        shared = F.linear(F.silu(F.linear(x, self.sh_gate)) * F.linear(x, self.sh_up), self.sh_down)
        return y + shared


class Layer(nn.Module):
    def __init__(self, il, sh: "_Shards"):
        super().__init__()
        self.il = il
        P = f"model.layers.{il}."

        def g_attn(name, dtype=torch.bfloat16):
            return sh.get(P + "attention." + name).to("cuda", dtype)

        def g_mlp(name, dtype=torch.bfloat16):
            return sh.get(P + "mlp." + name).to("cuda", dtype)

        self.in_norm = sh.get(P + "input_layernorm.weight").to("cuda", torch.bfloat16)
        self.post_norm = sh.get(P + "post_attention_layernorm.weight").to("cuda", torch.bfloat16)
        self.attn = MLA(g_attn) if is_mla(il) else KDA(g_attn)
        self.mlp = DenseMLP(g_mlp) if il == 0 else MoE(g_mlp, il, sh)

    def forward(self, h, ctx, ctrl=None, router_delta=None):
        """ctrl: None, or a callable (site, x) -> gated x for sites 'attn' / 'ffn' (loop gate or 1-pass residual)."""
        a = h if ctrl is None else ctrl("attn", h)
        h1 = h + self.attn(rms_w(a, self.in_norm), ctx)
        f = h1 if ctrl is None else ctrl("ffn", h1)
        x = rms_w(f, self.post_norm)
        if isinstance(self.mlp, MoE):
            return h1 + self.mlp(x, router_delta)
        return h1 + self.mlp(x)


# ------------------------------------------------------------------------------------------------------------------
# adapters
# ------------------------------------------------------------------------------------------------------------------
class CrossPassGate(nn.Module):
    """llama.cpp-loop graph::control. forget/gain zero-init -> identity at step 0."""

    def __init__(self, rank=64, down_std=None):
        super().__init__()
        self.down = nn.Linear(2 * HIDDEN, rank, bias=False)
        self.forget = nn.Linear(rank, HIDDEN, bias=False)
        self.gain = nn.Linear(rank, HIDDEN, bias=False)
        nn.init.normal_(self.down.weight, std=down_std if down_std else 1.0 / math.sqrt(2 * HIDDEN))
        nn.init.zeros_(self.forget.weight)
        nn.init.zeros_(self.gain.weight)

    def forward(self, x, m):
        xf, mf = x.float(), m.float()
        r = self.down(torch.cat([rms(xf), rms(mf)], -1))
        return (xf - torch.tanh(self.forget(r)) * xf + torch.tanh(self.gain(r)) * mf).to(x.dtype)


class Bridge(nn.Module):
    """One core layer's loop adapter: depth-attention reader (query per site) + attention / FFN gates."""

    def __init__(self, rank=64, down_std=None):
        super().__init__()
        self.msg_query = nn.Parameter(torch.zeros(2, HIDDEN))
        self.attn_ctrl = CrossPassGate(rank, down_std)
        self.ffn_ctrl = CrossPassGate(rank, down_std)

    def messages(self, key_stack, raw_stack):
        """key_stack fp32 / raw_stack [T, n_core, D] -> m [T, 2, D] fp32 (graph::mix)."""
        sc = torch.einsum("cd,tnd->tcn", self.msg_query.float(), key_stack) / math.sqrt(HIDDEN)
        return torch.einsum("tcn,tnd->tcd", F.softmax(sc, -1), raw_stack.float())


class OnePassSite(nn.Module):
    """Matched 1-pass control at the loop's two input sites, same parameter count as a Bridge (msg_query aside).
    kind 'lowrank': x + U(D(rms x))              (absolute-scale residual, U zero-init)
    kind 'rel':     x + |x|_rms * U(D(rms x))    (residual scaled like the hidden state, as the loop gate's delta is)
    kind 'gate':    CrossPassGate(x, m=x)        (the loop's exact gate form, rank 64, message = the site's own input)"""

    def __init__(self, rank=128, kind="lowrank"):
        super().__init__()
        self.kind = kind
        if kind == "gate":
            self.g = CrossPassGate(rank // 2)
            return
        self.down = nn.Linear(HIDDEN, rank, bias=False)
        self.up = nn.Linear(rank, HIDDEN, bias=False)
        nn.init.normal_(self.down.weight, std=1.0 / math.sqrt(HIDDEN))
        nn.init.zeros_(self.up.weight)

    def forward(self, x):
        if self.kind == "gate":
            return self.g(x, x)
        d = self.up(self.down(rms(x)))
        if self.kind == "rel":
            d = d * x.float().pow(2).mean(-1, keepdim=True).add(EPS).sqrt()
        return (x.float() + d).to(x.dtype)

    def named_weights(self):
        if self.kind == "gate":
            return {f"ctrl_{p}": getattr(self.g, p).weight for p in ("down", "forget", "gain")}
        return {"down": self.down.weight, "up": self.up.weight}


# ------------------------------------------------------------------------------------------------------------------
# the model
# ------------------------------------------------------------------------------------------------------------------
class _Shards:
    def __init__(self, path: Path):
        self.path = path
        self.map = json.load(open(path / "model.safetensors.index.json"))["weight_map"]
        self.h = {}

    def get(self, key):
        s = self.map[key]
        if s not in self.h:
            self.h[s] = safe_open(str(self.path / s), framework="pt", device="cpu")
        return self.h[s].get_tensor(key)


_EXPERTS = None


class LingLoop(nn.Module):
    def __init__(self, path=DEFAULT_PATH, arm="loop", rank=64, ctl_rank=128, router_rank=0, site_kind="lowrank",
                 experts=None, moe_kernel="ref", deterministic=False, log=print):
        """experts: optional .pt from tools/gguf_experts_to_q8.py OR native .gguf file (Q8_0/Q6_K/IQ3_XXS/IQ3_S);
        routed experts then come from that quantized file. Everything else still comes from HF BF16 weights."""
        super().__init__()
        global _EXPERTS
        if experts and str(experts).lower().endswith(".gguf"):
            if moe_kernel != "fused":
                raise ValueError("Native .gguf experts require --moe-kernel fused")
            from kernels.gguf_loader import load_gguf_routed_experts
            _EXPERTS = load_gguf_routed_experts(experts, N_LAYERS)
        else:
            _EXPERTS = torch.load(experts, weights_only=False) if experts else None
        MoE.kernel_mode = moe_kernel
        MoE.deterministic = deterministic
        assert arm in ("loop", "onepass", "base")
        self.arm = arm
        path = Path(path)
        sh = _Shards(path)
        t0 = time.time()
        self.embed = sh.get("model.word_embeddings.weight").to("cuda", torch.bfloat16)
        self.norm = sh.get("model.norm.weight").to("cuda", torch.bfloat16)
        self.lm_head = sh.get("lm_head.weight").to("cuda", torch.bfloat16)
        self.layers = nn.ModuleList()
        for il in range(N_LAYERS):
            self.layers.append(Layer(il, sh))
            if _EXPERTS is not None and il > 0:
                _EXPERTS[il] = None
            if il % 6 == 5:
                log(f"  loaded L0..{il}  {time.time() - t0:4.0f}s  cuda {torch.cuda.memory_allocated() / 1e9:.2f} GB")
        for p in self.parameters():
            p.requires_grad_(False)
        self.rank, self.ctl_rank, self.router_rank = rank, ctl_rank, router_rank
        self.bridges = nn.ModuleList([Bridge(rank) for _ in range(N_CORE)]).cuda() if arm == "loop" else None
        self.site_kind = site_kind
        self.sites = (nn.ModuleList([nn.ModuleList([OnePassSite(ctl_rank, site_kind), OnePassSite(ctl_rank, site_kind)])
                                     for _ in range(N_CORE)]).cuda() if arm == "onepass" else None)
        # optional pass-1 router LoRA (loop arm): logits += B A x, B zero-init
        self.router_lora = None
        if router_rank and arm == "loop":
            self.router_lora = nn.ParameterList()
            for _ in range(N_CORE):
                self.router_lora.append(nn.Parameter(torch.randn(router_rank, HIDDEN, device="cuda") / math.sqrt(HIDDEN)))
                self.router_lora.append(nn.Parameter(torch.zeros(N_EXP, router_rank, device="cuda")))

    # ----- adapter params / io
    def trainable(self):
        mods = [m for m in (self.bridges, self.sites, self.router_lora) if m is not None]
        return [p for m in mods for p in m.parameters()]

    def n_trainable(self):
        return sum(p.numel() for p in self.trainable())

    def adapter_state(self):
        sd = {}
        if self.bridges is not None:
            for k, b in enumerate(self.bridges):
                il = CORE_START + k
                sd[f"blk.{il}.loop_msg_query.weight"] = b.msg_query.detach().float().cpu().contiguous()
                for nm, gt in (("attn", b.attn_ctrl), ("ffn", b.ffn_ctrl)):
                    for part in ("down", "forget", "gain"):
                        sd[f"blk.{il}.loop_{nm}_ctrl_{part}.weight"] = getattr(gt, part).weight.detach().float().cpu().contiguous()
        if self.sites is not None:
            for k, pair in enumerate(self.sites):
                for nm, s in zip(("attn", "ffn"), pair):
                    for part, w in s.named_weights().items():
                        sd[f"blk.{CORE_START + k}.onepass_{nm}_{part}.weight"] = w.detach().float().cpu().contiguous()
        if self.router_lora is not None:
            for k in range(N_CORE):
                sd[f"blk.{CORE_START + k}.loop_router_lora_a.weight"] = self.router_lora[2 * k].detach().float().cpu()
                sd[f"blk.{CORE_START + k}.loop_router_lora_b.weight"] = self.router_lora[2 * k + 1].detach().float().cpu()
        return sd

    def save_adapter(self, path, meta=None):
        m = {"arm": self.arm, "loop.start": str(CORE_START), "loop.end": str(CORE_END), "loop.count": "2",
             "loop.gate_rank": str(self.rank), "ctl_rank": str(self.ctl_rank), "router_rank": str(self.router_rank),
             "site_kind": self.site_kind}
        m.update({k: str(v) for k, v in (meta or {}).items()})
        save_file(self.adapter_state(), str(path), metadata=m)

    def load_adapter(self, path):
        sd = load_file(str(path))
        if any(k.startswith("loop_adapter.") for k in sd):
            sd = _lingloop_to_ours(sd)
        with torch.no_grad():
            for name, t in self.adapter_state().items():
                self._param_by_key(name).copy_(sd[name].to("cuda"))

    def _param_by_key(self, key):
        il = int(key.split(".")[1]); k = il - CORE_START
        if "loop_msg_query" in key:
            return self.bridges[k].msg_query
        if "loop_router_lora" in key:
            return self.router_lora[2 * k + (0 if key.endswith("_a.weight") else 1)]
        if "onepass" in key:
            s = self.sites[k][0 if "onepass_attn" in key else 1]
            return s.named_weights()[key.split(".")[2].split("_", 2)[2]]
        nm = "attn_ctrl" if "loop_attn_ctrl" in key else "ffn_ctrl"
        part = key.split("_ctrl_")[1].split(".")[0]
        return getattr(getattr(self.bridges[k], nm), part).weight

    # ----- forward
    def _run(self, il, h, ctx, ctrl=None, router_delta=None):
        return self.layers[il](h, ctx, ctrl, router_delta)

    def _loop_step(self, k, h, ctx, key_stack, raw_stack):
        b = self.bridges[k]
        m = b.messages(key_stack, raw_stack)                  # [T, 2, D]
        m_attn, m_ffn = m[:, 0].unsqueeze(0), m[:, 1].unsqueeze(0)

        def ctrl(site, x):
            return b.attn_ctrl(x, m_attn) if site == "attn" else b.ffn_ctrl(x, m_ffn)

        rd = None
        if self.router_lora is not None:
            A, Bm = self.router_lora[2 * k], self.router_lora[2 * k + 1]
            rd = lambda x2: F.linear(F.linear(x2.float(), A), Bm)
        return self._run(CORE_START + k, h, ctx, ctrl, rd)

    def _onepass_step(self, k, h, ctx):
        sa, sf = self.sites[k]
        return self._run(CORE_START + k, h, ctx, lambda site, x: sa(x) if site == "attn" else sf(x))

    def hidden(self, ids, ctx: Ctx, T=None, grad=False, ckpt=True, zero_msg=False):
        """ids [1, T] -> final normed hidden [1, T, D]. T=1: base. T=2: loop (arm 'loop'). The onepass arm uses its
        sites in its single pass. zero_msg: loop arm with the cross-pass message replaced by zeros (ablation)."""
        T = T or (2 if self.arm == "loop" else 1)
        use_grad = grad and torch.is_grad_enabled()
        run = (lambda f, *a: checkpoint(f, *a, use_reentrant=False)) if (use_grad and ckpt) else (lambda f, *a: f(*a))
        with torch.no_grad():
            h = F.embedding(ids, self.embed)
            for il in range(CORE_START):
                h = self._run(il, h, ctx)
            h_pre = h
            states = []
            if not (self.arm == "onepass"):
                for il in range(CORE_START, CORE_END):
                    h = self._run(il, h, ctx)
                    if T == 2:
                        states.append(h[0])
            if T == 2:
                raw = torch.stack(states, 1)                    # [T, 16, D] bf16
                key = rms(raw)
                if zero_msg:
                    raw = torch.zeros_like(raw)
                del states
        with torch.set_grad_enabled(use_grad):
            if self.arm == "onepass":
                h = h_pre
                for k in range(N_CORE):
                    h = run(self._onepass_step, k, h, ctx)
            elif T == 2:
                h = h_pre
                for k in range(N_CORE):
                    h = run(self._loop_step, k, h, ctx, key, raw)
            if self.arm == "base" or (self.arm == "loop" and T == 1):
                with torch.no_grad():
                    for il in range(CORE_END, N_LAYERS):
                        h = self._run(il, h, ctx)
            else:
                for il in range(CORE_END, N_LAYERS):
                    h = run(self._run, il, h, ctx)
            return rms_w(h, self.norm)

    def logits(self, ids, ctx, **kw):
        with torch.no_grad():
            return F.linear(self.hidden(ids, ctx, **kw), self.lm_head).float()


def _lingloop_to_ours(sd):
    """WebBrain LingLoop model-loop_adapter.safetensors -> our GGUF-style names."""
    out = {}
    for k in range(N_CORE):
        il = CORE_START + k
        out[f"blk.{il}.loop_msg_query.weight"] = torch.stack([sd[f"loop_adapter.attn_readers.{k}.q"],
                                                              sd[f"loop_adapter.mlp_readers.{k}.q"]])
        for ours, theirs in (("attn", "attn_gates"), ("ffn", "mlp_gates")):
            for part in ("down", "forget", "gain"):
                out[f"blk.{il}.loop_{ours}_ctrl_{part}.weight"] = sd[f"loop_adapter.{theirs}.{k}.w_{part}.weight"]
    return out
