"""Training data from Ling-3.0-flash teacher traces (format: README "Data"). 2026-12-06.

One example = Ling chat template (prompt, thinking on/off) + [reasoning text] + answer region, as Ling token ids.
Labels: every token after the prompt (reasoning = hard labels only; the answer = hard labels, plus the teacher's
top-20 soft targets where the provider returned a real list). The answer is re-tokenized with Ling's tokenizer and the
teacher tokens are aligned onto it (the provider's logprob stream drops whitespace-only tokens: ling_flash_align.py).

Held out: numeric id % 10 == 7 (the runs/ling-gap eval items come from there). Kept: finish_reason == stop, aligned,
no non-whitespace gaps, length <= max_len.

  python -I data.py            -> cache/train.pt  (list of examples; built once, ~minutes)
"""
import gzip, json, os, re, sys, time
from pathlib import Path
import torch

ROOT = Path(__file__).resolve().parent
DATA_DIR = Path(os.environ.get("LING_DATA_DIR", ROOT / "data"))
sys.path.insert(0, str(ROOT))
from ling_flash_align import align  # noqa: E402

LING = os.environ.get("LING_MODEL_DIR", str(ROOT / "models" / "Ling-3.0-tiny"))
TRACES = DATA_DIR / "ling-flash" / "traces.jsonl.gz"


def renderer():
    import jinja2
    env = jinja2.Environment()
    env.globals["raise_exception"] = lambda m: (_ for _ in ()).throw(RuntimeError(m))
    env.filters["tojson"] = lambda v, ensure_ascii=True, indent=None: json.dumps(v, ensure_ascii=ensure_ascii, indent=indent)
    t = env.from_string(Path(f"{LING}/chat_template.jinja").read_text(encoding="utf-8"))
    return lambda msgs, on: t.render(messages=msgs, add_generation_prompt=True, enable_thinking=on)


def build(max_len=4096, heldout_rem=7, out=ROOT / "cache/train.pt"):
    from tokenizers import Tokenizer
    tk = Tokenizer.from_file(f"{LING}/tokenizer.json")
    render = renderer()
    ex, skip = [], {"heldout": 0, "finish": 0, "noalign": 0, "long": 0, "empty": 0}
    t0 = time.time()
    for n, l in enumerate(gzip.open(TRACES, "rt", encoding="utf-8")):
        r = json.loads(l)
        if int(re.sub(r"\D", "", r["id"])) % 10 == heldout_rem:
            skip["heldout"] += 1; continue
        if r["finish_reason"] != "stop":
            skip["finish"] += 1; continue
        if not r["content"].strip() or not r["lp_ids"]:
            skip["empty"] += 1; continue
        al = align(r, tk)
        if al is None or al["stats"]["gap_nonws"] > 0:
            skip["noalign"] += 1; continue
        on = r["mode"] == "on"
        gen = render(r["messages"], on)
        P = tk.encode(gen, add_special_tokens=False).ids
        R = tk.encode(gen + r["reasoning"], add_special_tokens=False).ids[len(P):] if on else []
        if on and tk.encode(gen + r["reasoning"], add_special_tokens=False).ids[:len(P)] != P:
            skip["noalign"] += 1; continue
        region = ("</think>" if on else "") + r["content"] + "<|role_end|>"
        C = tk.encode(region, add_special_tokens=False).ids
        start = len(al["head_ids"])
        ids = P + R + C
        if len(ids) > max_len:
            skip["long"] += 1; continue
        base = len(P) + len(R) + start        # index in ids of the first aligned answer token
        # lists can be shorter than 20 (19/18 seen): pad with id 0 and logprob -inf (masked in the loss)
        kd = [(base + p, (li + [0] * 20)[:20], (lp + [float("-inf")] * 20)[:20]) for p, li, lp in al["kd"]]
        ex.append({"id": r["id"], "domain": r["domain"], "mode": r["mode"],
                   "ids": torch.tensor(ids, dtype=torch.int32), "lab_start": len(P),
                   "kd_pos": torch.tensor([k[0] for k in kd], dtype=torch.int32),
                   "kd_ids": torch.tensor([k[1] for k in kd], dtype=torch.int32).view(-1, 20),
                   "kd_lp": torch.tensor([k[2] for k in kd], dtype=torch.float16).view(-1, 20)})
        if n % 2000 == 0:
            print(f"  {n} rows, {len(ex)} kept, {time.time() - t0:.0f}s", flush=True)
    out.parent.mkdir(parents=True, exist_ok=True)
    torch.save(ex, out)
    lab = sum(len(e["ids"]) - e["lab_start"] for e in ex)
    kdn = sum(len(e["kd_pos"]) for e in ex)
    print(f"kept {len(ex)} examples, {sum(len(e['ids']) for e in ex):,} tokens, {lab:,} labelled, {kdn:,} kd positions;"
          f" skipped {skip}", flush=True)


def load_plain_text_examples(text_path, tokenizer_path, seq_len=2048, min_tail=64):
    """Tokenize a plain UTF-8 text file into fixed-length chunks for pure Cross-Entropy training."""
    from tokenizers import Tokenizer

    tk = Tokenizer.from_file(str(tokenizer_path))
    text = Path(text_path).read_text(encoding="utf-8")
    ids = tk.encode(text, add_special_tokens=False).ids
    if len(ids) < 2:
        raise ValueError(f"{text_path} produced too few tokens ({len(ids)})")
    empty_kp = torch.empty(0, dtype=torch.int32)
    empty_ki = torch.empty((0, 20), dtype=torch.int32)
    empty_kl = torch.empty((0, 20), dtype=torch.float16)
    ex = []
    for s in range(0, len(ids), seq_len):
        chunk = ids[s : s + seq_len]
        if len(chunk) < min_tail and ex:
            break
        ex.append({
            "ids": torch.tensor(chunk, dtype=torch.int32),
            "lab_start": 1,
            "kd_pos": empty_kp,
            "kd_ids": empty_ki,
            "kd_lp": empty_kl,
        })
    return ex


def packs(examples, pack_len, rng):
    """Shuffle, then greedily pack whole examples into sequences of at most pack_len tokens."""
    order = list(range(len(examples)))
    rng.shuffle(order)
    cur, n = [], 0
    for i in order:
        L = len(examples[i]["ids"])
        if cur and n + L > pack_len:
            yield cur
            cur, n = [], 0
        cur.append(i)
        n += L
    if cur:
        yield cur


def collate(examples, idx):
    """-> ids [1,T], labels [T] (-100 = no loss; labels[t] is the token predicted at position t), seg_lens,
    kd (positions of the predicting logits, teacher ids [K,20], teacher logprobs [K,20])."""
    ids, labels, seg, kp, ki, kl = [], [], [], [], [], []
    off = 0
    for i in idx:
        e = examples[i]
        x = e["ids"].long()
        n = len(x)
        y = torch.full((n,), -100, dtype=torch.long)
        y[e["lab_start"] - 1: n - 1] = x[e["lab_start"]:]            # predict token t+1 from position t
        ids.append(x); labels.append(y); seg.append(n)
        if len(e["kd_pos"]):
            kp.append(e["kd_pos"].long() - 1 + off); ki.append(e["kd_ids"].long()); kl.append(e["kd_lp"].float())
        off += n
    kd = (torch.cat(kp), torch.cat(ki), torch.cat(kl)) if kp else None
    return torch.cat(ids)[None], torch.cat(labels), seg, kd


if __name__ == "__main__":
    build()
