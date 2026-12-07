"""Ling V2 loop-adapter trainer (one 16 GB GPU). 2026-12-06.

  python train.py --arm loop    --budget 2e6 --out runs/loop-r64-kd
  python train.py --arm onepass --budget 2e6 --out runs/onepass-r128-kd

Review fixes built in (from independent model reviews):
  * fixed budget in LABELLED tokens; LR schedule (warmup + cosine to 10%) is a function of labelled tokens, never of
    wall-clock time, so matched arms see the same schedule
  * gate init seed and data-order seed are separate (--init-seed / --data-seed)
  * full-state checkpoints (adapter, optimizer, step, tokens, pack cursor, RNG) and exact resume
  * loss = CE over all labelled tokens / labelled count  +  kd_w * KL(teacher top-20 + "other" || student) / kd count
  * w_down gets an LR multiplier (zero gradient at step 0 while the gates are closed)
  * evals on the held-out runs/ling-gap items at fixed labelled-token checkpoints (same items for every arm)
"""
import argparse, json, math, os, random, sys, time
from pathlib import Path
import torch
import torch.nn.functional as F
from torch.utils.checkpoint import checkpoint

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))
import model as M  # noqa: E402
from data import packs, collate, load_plain_text_examples  # noqa: E402

GAP_ITEMS = Path(os.environ.get("LING_EVAL_ITEMS", ROOT / "data" / "eval" / "items.jsonl"))
CACHE_DIR = Path(os.environ.get("LING_CACHE_DIR", ROOT / "cache"))


def lr_at(tok, budget, lr, warm_frac):
    w = warm_frac * budget
    if tok < w:
        return lr * (tok + 1) / w
    t = min(1.0, (tok - w) / max(1.0, budget - w))
    return lr * (0.1 + 0.9 * 0.5 * (1.0 + math.cos(math.pi * t)))


def chunk_loss(m, h, labels, kd, s, e):
    """CE sum over labelled positions in [s, e) and KD sum over kd positions in [s, e)."""
    lg = F.linear(h, m.lm_head).float()                      # [e-s, V]
    ce = F.cross_entropy(lg, labels, ignore_index=-100, reduction="sum")
    kl = lg.new_zeros(())
    if kd is not None:
        pos, ids, lps = kd
        sel = (pos >= s) & (pos < e)
        if sel.any():
            lq = F.log_softmax(lg[pos[sel] - s], -1)
            lqi = lq.gather(1, ids[sel])                       # [K, 20]
            lp = lps[sel]
            valid = torch.isfinite(lp)
            p = torch.where(valid, lp.exp(), torch.zeros_like(lp))
            q = torch.where(valid, lqi.exp(), torch.zeros_like(lqi))
            term = torch.where(valid, p * (lp - lqi), torch.zeros_like(lp)).sum(-1)
            po = (1 - p.sum(-1)).clamp_min(0)
            qo = (1 - q.sum(-1)).clamp_min(1e-6)
            term = term + torch.where(po > 1e-6, po * (po.clamp_min(1e-12).log() - qo.log()), torch.zeros_like(po))
            kl = term.sum()
    return ce, kl


def pack_loss(m, ids, labels, kd, seg, grad=True, chunk=1024, zero_msg=False, T=None,
              loss_kernel="ref", deterministic=False, anchor=None):
    if loss_kernel == "fused":
        from kernels.loss import fused_pack_loss
        return fused_pack_loss(m, ids, labels, kd, seg, grad=grad, zero_msg=zero_msg, T=T,
                               anchor=anchor, deterministic=deterministic)
    ctx = m.make_ctx(seg, "cuda") if hasattr(m, "make_ctx") else M.Ctx(seg, "cuda")
    h = m.hidden(ids, ctx, T=T, grad=grad, zero_msg=zero_msg)[0]
    ce_t, kl_t = 0.0, 0.0
    for s in range(0, h.shape[0], chunk):
        e = min(h.shape[0], s + chunk)
        ys = labels[s:e]
        has_kd = kd is not None and bool(((kd[0] >= s) & (kd[0] < e)).any())
        if not (ys != -100).any() and not has_kd:
            continue
        if grad and torch.is_grad_enabled():
            ce, kl = checkpoint(chunk_loss, m, h[s:e], ys, kd, s, e, use_reentrant=False)
        else:
            with torch.no_grad():
                ce, kl = chunk_loss(m, h[s:e], ys, kd, s, e)
        ce_t, kl_t = ce_t + ce, kl_t + kl
    return ce_t, kl_t


# ------------------------------------------------------------------------------------------------------------------
# held-out eval on the runs/ling-gap items (same metric as tools/tf_score/tf_score_ids.cpp)
# ------------------------------------------------------------------------------------------------------------------
def load_eval(n_per_group):
    items = [json.loads(l) for l in open(GAP_ITEMS, encoding="utf-8")]
    if n_per_group:
        by = {}
        for it in items:
            by.setdefault((it["domain"], it["mode"]), []).append(it)
        items = [x for k in sorted(by) for x in by[k][:n_per_group]]
    return items


@torch.no_grad()
def evaluate(m, items, T=None, zero_msg=False, pack_len=8192):
    tot = {"nll_t": 0.0, "n_t": 0, "kl": 0.0, "n_kd": 0, "top1": 0}
    groups = {}
    batch, n = [], 0

    def flush(batch):
        seqs = [it["pre"] + it["tgt"] for it in batch]
        ids = torch.tensor([sum(seqs, [])], device="cuda")
        ctx = M.Ctx([len(s) for s in seqs], "cuda")
        h = m.hidden(ids, ctx, T=T, zero_msg=zero_msg)[0]
        off = 0
        for it, sq in zip(batch, seqs):
            P, tg = len(it["pre"]), torch.tensor(it["tgt"], device="cuda")
            lq = F.log_softmax(F.linear(h[off + P - 1: off + len(sq) - 1], m.lm_head).float(), -1)
            nl = -lq.gather(1, tg[:, None])[:, 0]
            mask = torch.tensor([x is not None for x in it["tlp"]], device="cuda")
            r = {"nll_t": nl[mask].sum().item(), "n_t": int(mask.sum())}
            if it["kd"]:
                pos = torch.tensor([k[0] for k in it["kd"]], device="cuda")
                kid = torch.tensor([(k[1] + [0] * 20)[:20] for k in it["kd"]], device="cuda")
                klp = torch.tensor([(k[2] + [float("-inf")] * 20)[:20] for k in it["kd"]], device="cuda", dtype=torch.float32)
                li = lq[pos].gather(1, kid)
                v = torch.isfinite(klp)
                p = torch.where(v, klp.exp(), torch.zeros_like(klp))
                q = torch.where(v, li.exp(), torch.zeros_like(li))
                ko = torch.where(v, p * (klp - li), torch.zeros_like(klp)).sum(-1)
                po, qo = (1 - p.sum(-1)).clamp_min(0), (1 - q.sum(-1)).clamp_min(1e-6)
                ko = ko + torch.where(po > 1e-6, po * (po.clamp_min(1e-12).log() - qo.log()), torch.zeros_like(po))
                r.update(kl=ko.sum().item(), n_kd=len(pos), top1=int((lq[pos].argmax(-1) == kid[:, 0]).sum()))
            g = groups.setdefault(f"{it['domain']}-{it['mode']}", {"nll_t": 0.0, "n_t": 0})
            g["nll_t"] += r["nll_t"]; g["n_t"] += r["n_t"]
            for k in tot:
                tot[k] += r.get(k, 0)
            off += len(sq)

    for it in items:
        L = len(it["pre"]) + len(it["tgt"])
        if batch and n + L > pack_len:
            flush(batch); batch, n = [], 0
        batch.append(it); n += L
    if batch:
        flush(batch)
    out = {"nll": tot["nll_t"] / tot["n_t"], "kl": tot["kl"] / max(1, tot["n_kd"]),
           "top1": tot["top1"] / max(1, tot["n_kd"]), "items": len(items)}
    out["groups"] = {k: round(v["nll_t"] / v["n_t"], 4) for k, v in sorted(groups.items())}
    return out


@torch.no_grad()
def evaluate_text(m, eval_examples, pack_len, loss_kernel="fused", deterministic=False):
    """Evaluate pure Cross-Entropy NLL over plain-text examples."""
    tot_nll, tot_tok = 0.0, 0
    cur, n = [], 0

    def _run_pack(idx_list):
        nonlocal tot_nll, tot_tok
        ids, labels, seg, _kd = collate(eval_examples, idx_list)
        ids, labels = ids.cuda(), labels.cuda()
        ce, _ = pack_loss(m, ids, labels, None, seg, grad=False,
                          loss_kernel=loss_kernel, deterministic=deterministic)
        tot_nll += float(ce)
        tot_tok += int((labels != -100).sum())

    for i, ex in enumerate(eval_examples):
        L = len(ex["ids"])
        if cur and n + L > pack_len:
            _run_pack(cur)
            cur, n = [], 0
        cur.append(i)
        n += L
    if cur:
        _run_pack(cur)
    nll = tot_nll / max(1, tot_tok)
    return {"nll": round(nll, 6), "ppl": round(math.exp(min(nll, 20.0)), 4), "tokens": tot_tok}


# ------------------------------------------------------------------------------------------------------------------
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", choices=["ling", "qwen4"], default=None)
    ap.add_argument("--arm", choices=["loop", "onepass", "lora"], default=None)
    ap.add_argument("--gguf", default=None, help="Path to Qwen4 GGUF file (direct GGUF loading)")
    ap.add_argument("--tokenizer", default=None, help="Path to tokenizer.json (defaults to <gguf_dir>/tokenizer.json)")
    ap.add_argument("--train-txt", default=None, help="Plain-text training file (Cross-Entropy only)")
    ap.add_argument("--eval-txt", default=None, help="Plain-text evaluation file (Cross-Entropy only)")
    ap.add_argument("--epochs", type=float, default=0.0, help="Override --budget using N epochs of --train-txt")
    ap.add_argument("--lora-rank", type=int, default=16)
    ap.add_argument("--lora-alpha", type=float, default=32.0)
    ap.add_argument("--lora-targets", default="attn,shared", help="Comma list: attn, shared")
    ap.add_argument("--vram-budget", type=float, default=19.0, help="Target VRAM budget (GB) for Qwen4 expert residency")
    ap.add_argument("--rank", type=int, default=64)
    ap.add_argument("--ctl-rank", type=int, default=128)
    ap.add_argument("--router-rank", type=int, default=0)
    ap.add_argument("--site-kind", choices=["lowrank", "rel", "gate"], default="lowrank", help="onepass control form")
    ap.add_argument("--budget", type=float, default=2e6, help="labelled tokens")
    ap.add_argument("--lr", type=float, default=2e-4)
    ap.add_argument("--down-lr-mult", type=float, default=4.0)
    ap.add_argument("--q-lr-mult", type=float, default=1.0, help="LR multiplier for the depth-reader queries")
    ap.add_argument("--warm", type=float, default=0.05)
    ap.add_argument("--kd-w", type=float, default=1.0)
    ap.add_argument("--ce-w", type=float, default=1.0)
    ap.add_argument("--pack-len", type=int, default=4096)
    ap.add_argument("--experts", default=None, help="routed experts (.pt int8 or native .gguf for quant healing)")
    ap.add_argument("--moe-kernel", choices=["ref", "fused"], default="ref", help="MoE routing + expert kernel")
    ap.add_argument("--loss-kernel", choices=["ref", "fused"], default="ref", help="lm_head + CE/KD loss kernel")
    ap.add_argument("--deterministic", action="store_true", help="K4 batch-invariant deterministic kernel mode")
    ap.add_argument("--caches", default="train.pt", help="comma list of files in cache/ (concatenated, then shuffled)")
    ap.add_argument("--accum", type=int, default=2, help="packs per optimizer step")
    ap.add_argument("--init-seed", type=int, default=1)
    ap.add_argument("--data-seed", type=int, default=1)
    ap.add_argument("--eval-at", default="0,250000,1000000,2000000")
    ap.add_argument("--eval-per-group", type=int, default=40)
    ap.add_argument("--ckpt-every", type=int, default=50, help="optimizer steps")
    ap.add_argument("--max-steps", type=int, default=0, help="stop after N steps (smoke tests)")
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    if a.model is None:
        a.model = "qwen4" if a.gguf else "ling"
    if a.arm is None:
        if a.model == "qwen4":
            a.arm = "lora"
        else:
            ap.error("--arm is required for --model ling")
    if a.model == "qwen4" and not a.gguf:
        ap.error("--gguf is required when --model qwen4")

    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    logf = open(out / "log.jsonl", "a", encoding="utf-8")

    def log(d):
        d["time"] = time.strftime("%H:%M:%S")
        logf.write(json.dumps(d) + "\n"); logf.flush()
        print(json.dumps(d), flush=True)

    torch.manual_seed(a.init_seed)
    if a.model == "qwen4":
        from qwen4_model import Qwen4LoRA
        m = Qwen4LoRA(
            gguf_path=a.gguf,
            lora_rank=a.lora_rank,
            lora_alpha=a.lora_alpha,
            lora_targets=a.lora_targets,
            vram_budget_gb=a.vram_budget,
            deterministic=a.deterministic,
            log=print,
        )
    else:
        m = M.LingLoop(arm=a.arm, rank=a.rank, ctl_rank=a.ctl_rank, router_rank=a.router_rank,
                        site_kind=a.site_kind, experts=a.experts, moe_kernel=a.moe_kernel,
                        deterministic=a.deterministic, log=print)
    params = m.trainable()
    if a.model == "qwen4":
        opt = torch.optim.AdamW([{"params": params, "mult": 1.0}], lr=a.lr, betas=(0.9, 0.95), weight_decay=0.0)
    else:
        down = [p for n, p in m.named_parameters() if p.requires_grad and (".down." in n)
                and (a.arm == "loop" or a.site_kind == "gate")]
        did = {id(p) for p in down}
        groups = [{"params": down, "mult": a.down_lr_mult}]
        if a.q_lr_mult != 1.0 and a.arm == "loop":          # reader queries start at 0 and stay small at the base LR
            qs = [b.msg_query for b in m.bridges]
            did |= {id(p) for p in qs}
            groups.append({"params": qs, "mult": a.q_lr_mult})
        rest = [p for p in params if id(p) not in did]
        opt = torch.optim.AdamW([{"params": rest, "mult": 1.0}] + groups, lr=a.lr, betas=(0.9, 0.95), weight_decay=0.0)

    plain_text = a.train_txt is not None
    eval_examples = None
    if plain_text:
        tok_path = Path(a.tokenizer) if a.tokenizer else (Path(a.gguf).parent / "tokenizer.json")
        examples = load_plain_text_examples(a.train_txt, tok_path, seq_len=a.pack_len)
        total_lab = sum(len(e["ids"]) - e["lab_start"] for e in examples)
        if a.epochs > 0:
            a.budget = float(a.epochs * total_lab)
        a.kd_w = 0.0
        if a.eval_txt:
            eval_examples = load_plain_text_examples(a.eval_txt, tok_path, seq_len=a.pack_len)
        eval_items = None
    else:
        examples = []
        for c in a.caches.split(","):
            examples += torch.load(CACHE_DIR / c, weights_only=False)
        eval_items = load_eval(a.eval_per_group)
    eval_at = sorted(float(x) for x in a.eval_at.split(",")) if a.eval_at else []

    st = {"step": 0, "tok": 0, "epoch": 0, "cursor": 0, "evals_done": []}
    ck = out / "state.pt"
    if ck.exists():
        s = torch.load(ck, weights_only=False)
        m.load_adapter(out / "adapter.safetensors")
        opt.load_state_dict(s["opt"])
        st = s["st"]
        torch.set_rng_state(s["rng_cpu"]); torch.cuda.set_rng_state(s["rng_cuda"])
        log({"event": "resume", **{k: st[k] for k in ("step", "tok", "epoch", "cursor")}})
    log({"event": "start", "args": vars(a), "trainable": m.n_trainable(), "examples": len(examples),
         "cuda_gb": round(torch.cuda.memory_allocated() / 1e9, 2)})

    def save():
        m.save_adapter(out / "adapter.safetensors", {"step": st["step"], "tok": st["tok"]})
        torch.save({"opt": opt.state_dict(), "st": st, "rng_cpu": torch.get_rng_state(),
                    "rng_cuda": torch.cuda.get_rng_state(), "args": vars(a)}, out / "state.pt")

    def maybe_eval(force=False):
        for x in eval_at:
            if x not in st["evals_done"] and (st["tok"] >= x or force and x >= st["tok"]):
                m.eval()
                t0 = time.time()
                if plain_text:
                    if eval_examples is None:
                        st["evals_done"].append(x)
                        break
                    r = evaluate_text(m, eval_examples, a.pack_len, loss_kernel=a.loss_kernel, deterministic=a.deterministic)
                else:
                    r = evaluate(m, eval_items)
                rec = {"event": "eval", "at": x, "tok": st["tok"], "step": st["step"], **r, "secs": round(time.time() - t0, 2)}
                if a.arm == "loop" and x == 0 and not plain_text:
                    rec["T1"] = evaluate(m, eval_items, T=1)
                log(rec)
                st["evals_done"].append(x)
                if not force:
                    m.save_adapter(out / f"adapter-{int(x)}.safetensors", {"step": st["step"], "tok": st["tok"]})
                m.train()
                break

    def pack_stream():
        while True:
            rng = random.Random(a.data_seed * 1000 + st["epoch"])
            plist = list(packs(examples, a.pack_len, rng))
            while st["cursor"] < len(plist):
                st["cursor"] += 1                 # advance first: a checkpoint never replays a consumed pack
                yield plist[st["cursor"] - 1]
            st["epoch"] += 1
            st["cursor"] = 0

    stream = pack_stream()
    maybe_eval()
    torch.cuda.reset_peak_memory_stats()
    t_start = time.time()
    tok_start = st["tok"]
    t_last, tok_last = t_start, st["tok"]
    while st["tok"] < a.budget:
        batch = [collate(examples, next(stream)) for _ in range(a.accum)]
        n_lab = sum(int((b[1] != -100).sum()) for b in batch)
        n_kd = sum(len(b[3][0]) if b[3] is not None else 0 for b in batch)
        lr = lr_at(st["tok"], a.budget, a.lr, a.warm)
        for g in opt.param_groups:
            g["lr"] = lr * g["mult"]
        ce_s, kl_s = 0.0, 0.0
        for ids, labels, seg, kd in batch:
            ids, labels = ids.cuda(), labels.cuda()
            kd = tuple(t.cuda() for t in kd) if kd is not None else None
            ce, kl = pack_loss(m, ids, labels, kd, seg, grad=True,
                               loss_kernel=a.loss_kernel, deterministic=a.deterministic)
            loss = a.ce_w * ce / n_lab + (a.kd_w * kl / max(1, n_kd) if n_kd else 0.0)
            loss.backward()
            ce_s += float(ce.detach()); kl_s += float(kl.detach())
        gn = torch.nn.utils.clip_grad_norm_(params, 1.0).item()
        opt.step(); opt.zero_grad(set_to_none=True)
        st["step"] += 1; st["tok"] += n_lab
        if st["step"] % 10 == 0 or st["step"] <= 3:
            dt = time.time() - t_last
            rec = {"step": st["step"], "tok": st["tok"], "ce": round(ce_s / n_lab, 4), "kl": round(kl_s / max(1, n_kd), 4),
                   "lr": f"{lr:.2e}", "gn": round(gn, 3), "lab_tok_s": round((st["tok"] - tok_last) / max(dt, 1e-6)),
                   "epoch": st["epoch"], "mem_gb": round(torch.cuda.max_memory_allocated() / 1e9, 2)}
            if a.arm == "loop":
                with torch.no_grad():
                    rec["gain_w"] = round(sum(b.attn_ctrl.gain.weight.norm().item() + b.ffn_ctrl.gain.weight.norm().item()
                                              for b in m.bridges) / (2 * M.N_CORE), 4)
            log(rec)
            t_last, tok_last = time.time(), st["tok"]
        if st["step"] % a.ckpt_every == 0:
            save()
        maybe_eval()
        if a.max_steps and st["step"] >= a.max_steps:
            break
    train_secs = max(time.time() - t_start, 1e-6)
    avg_tok_s = round((st["tok"] - tok_start) / train_secs)
    peak_mem_gb = round(torch.cuda.max_memory_allocated() / 1e9, 2)
    save()
    m.save_adapter(out / "adapter-final.safetensors", {"step": st["step"], "tok": st["tok"]})
    if plain_text and eval_examples is not None:
        m.eval()
        t0 = time.time()
        r = evaluate_text(m, eval_examples, a.pack_len, loss_kernel=a.loss_kernel, deterministic=a.deterministic)
        log({"event": "final", "eval": r, "secs": round(time.time() - t0, 2),
             "avg_tok_s": avg_tok_s, "peak_mem_gb": peak_mem_gb})
    elif not a.max_steps and not plain_text:
        m.eval()
        full = load_eval(0)
        r = {"event": "final", "full": evaluate(m, full)}
        if a.arm == "loop":
            r["zero_msg"] = evaluate(m, full, zero_msg=True)
        log(r)
    log({"event": "done", "step": st["step"], "tok": st["tok"],
         "avg_tok_s": avg_tok_s, "peak_mem_gb": peak_mem_gb})


if __name__ == "__main__":
    main()
