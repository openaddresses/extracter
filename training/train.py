"""Train the character tagger.

Usage: uv run python training/train.py --run v1 [--steps 200000] [--batch 256]
Writes checkpoints/<run>/{model.pt,vocab.json}
"""

import argparse
import collections
import glob
import json
import math
import os
import random
import sys
import time

import pyarrow as pa
import pyarrow.parquet as pq
import torch
from torch import nn

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))

from addressparser.encoding import Vocab, fold  # noqa: E402
from addressparser.labels import begin_tag, inside_tag  # noqa: E402
from addressparser.model import Tagger  # noqa: E402

ROOT = os.path.join(os.path.dirname(__file__), "..")
DATA = os.path.join(ROOT, "data", "dataset")
MAX_LEN = 200


def tag_ids(tags):
    out = []
    for c in tags:
        if c == ".":
            out.append(0)
        elif c.isupper():
            out.append(begin_tag(ord(c.lower()) - 97))
        else:
            out.append(inside_tag(ord(c) - 97))
    return out


class ArrowColumn:
    """List-like view of a string column that stays in Arrow memory (a Python
    list of 20M+ strings costs several times more RAM)."""

    def __init__(self, chunks):
        self.arr = pa.concat_arrays(chunks) if chunks else pa.array([], pa.large_string())

    def __len__(self):
        return len(self.arr)

    def __getitem__(self, i):
        if isinstance(i, slice):
            return self.arr[i].to_pylist()
        return self.arr[i].as_py()

    def __iter__(self):
        for chunk_start in range(0, len(self.arr), 65536):
            yield from self.arr[chunk_start: chunk_start + 65536].to_pylist()


def load_split(split, limit=None, columns=("text", "tags", "country"), data=None):
    files = sorted(glob.glob(os.path.join(data or os.environ.get("ADDRESSPARSER_DATA", DATA), split, "*.parquet")))
    chunks = {c: [] for c in columns}
    n = 0
    for f in files:
        t = pq.read_table(f, columns=list(columns))
        for c in columns:
            chunks[c].extend(t.column(c).cast(pa.large_string()).chunks)
        n += len(t)
        if limit and n >= limit:
            break
    rows = {c: ArrowColumn(v) for c, v in chunks.items()}
    if limit:
        rows = {c: v[:limit] for c, v in rows.items()}
    return rows


def load_stratified(split, per_country=300, seed=0, data=None):
    """Up to `per_country` random rows per country, so evals cover every country."""
    rows = load_split(split, data=data)
    by = collections.defaultdict(list)
    for i, cc in enumerate(rows["country"]):  # streams; fine for the test split
        by[cc].append(i)
    rng = random.Random(seed)
    keep = []
    for cc in sorted(by):
        idx = by[cc]
        keep.extend(rng.sample(idx, min(per_country, len(idx))))
    return {c: [v[i] for i in keep] for c, v in rows.items()}


def build_vocab(texts, min_count=10, max_size=12000):
    cnt = collections.Counter()
    for t in texts:
        cnt.update(fold(c) for c in t)
    chars = [c for c, n in cnt.most_common(max_size) if n >= min_count]
    return Vocab(chars)


def make_batch(vocab, texts, tags, device):
    texts = [t[:MAX_LEN] for t in texts]
    n = max(len(t) for t in texts)
    ids = torch.zeros(len(texts), n, dtype=torch.long)
    cases = torch.zeros(len(texts), n, dtype=torch.long)
    y = torch.full((len(texts), n), -100, dtype=torch.long)
    lengths = torch.tensor([len(t) for t in texts])
    for i, t in enumerate(texts):
        a, c = vocab.encode(t)
        ids[i, : len(a)] = torch.tensor(a)
        cases[i, : len(c)] = torch.tensor(c)
        if tags is not None:
            y[i, : len(t)] = torch.tensor(tag_ids(tags[i][: len(t)]))
    return ids.to(device), cases.to(device), lengths, y.to(device)


def batches(rows, batch_size, rng, bucket=50):
    """Shuffled batches, length-bucketed within groups to cut padding."""
    idx = list(range(len(rows["text"])))
    while True:
        rng.shuffle(idx)
        group = batch_size * bucket
        for g in range(0, len(idx), group):
            chunk = sorted(idx[g: g + group], key=lambda i: len(rows["text"][i]))
            bs = [chunk[i: i + batch_size] for i in range(0, len(chunk), batch_size)]
            rng.shuffle(bs)
            yield from bs


@torch.no_grad()
def evaluate(model, vocab, rows, device, batch_size=512):
    model.eval()
    correct_chars = total_chars = exact = 0
    per_cc = collections.defaultdict(lambda: [0, 0])
    for s in range(0, len(rows["text"]), batch_size):
        texts = rows["text"][s: s + batch_size]
        tags = rows["tags"][s: s + batch_size]
        ids, cases, lengths, y = make_batch(vocab, texts, tags, device)
        pred = model(ids, cases).argmax(-1)
        mask = y != -100
        ok = (pred == y) | ~mask
        correct_chars += ((pred == y) & mask).sum().item()
        total_chars += mask.sum().item()
        seq_ok = ok.all(dim=1).cpu().tolist()
        exact += sum(seq_ok)
        for cc, k in zip(rows["country"][s: s + batch_size], seq_ok):
            per_cc[cc][0] += k
            per_cc[cc][1] += 1
    model.train()
    n = len(rows["text"])
    return correct_chars / max(total_chars, 1), exact / max(n, 1), per_cc


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", default="v1")
    ap.add_argument("--steps", type=int, default=150_000)
    ap.add_argument("--batch", type=int, default=256)
    ap.add_argument("--lr", type=float, default=2e-3)
    ap.add_argument("--hidden", type=int, default=192)
    ap.add_argument("--emb", type=int, default=96)
    ap.add_argument("--conv", type=int, default=192)
    ap.add_argument("--arch", default="transformer", choices=["lstm", "transformer"])
    ap.add_argument("--layers", type=int, help="default: 2 for lstm, 4 for transformer")
    ap.add_argument("--pack", action="store_true", help="pack sequences for the LSTM (slow on MPS)")
    ap.add_argument("--no-amp", action="store_true", help="disable bf16 autocast")
    ap.add_argument("--train-limit", type=int)
    ap.add_argument("--real-weight", type=float, default=0.05,
                    help="fraction of batches drawn from aligned real ATP strings")
    ap.add_argument("--eval-every", type=int, default=5000)
    ap.add_argument("--device", default="mps" if torch.backends.mps.is_available() else "cpu")
    ap.add_argument("--seed", type=int, default=1)
    args = ap.parse_args()

    out = os.path.join(ROOT, "checkpoints", args.run)
    os.makedirs(out, exist_ok=True)
    rng = random.Random(args.seed)
    torch.manual_seed(args.seed)

    t0 = time.time()
    train = load_split("train", args.train_limit)
    real = load_split("atp_real_train")
    test = load_stratified("test", 300)
    real_test = load_split("atp_real_test", 30000)
    print(f"loaded train={len(train['text']):,} real={len(real['text']):,} test={len(test['text']):,} "
          f"real_test={len(real_test['text']):,} in {time.time() - t0:.0f}s", flush=True)

    sample = rng.sample(range(len(train["text"])), min(3_000_000, len(train["text"])))
    vocab = build_vocab([train["text"][i] for i in sample] + list(real["text"]), min_count=5)
    with open(os.path.join(out, "vocab.json"), "w", encoding="utf-8") as f:
        f.write(vocab.to_json())
    print(f"vocab {len(vocab)}", flush=True)

    if args.layers is None:
        args.layers = 2 if args.arch == "lstm" else 4
    model = Tagger(len(vocab), emb=args.emb, conv=args.conv, hidden=args.hidden, arch=args.arch,
                   layers=args.layers).to(args.device)
    nparams = sum(p.numel() for p in model.parameters())
    print(f"params {nparams:,}", flush=True)
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=0.01)
    warm = 2000
    sched = torch.optim.lr_scheduler.LambdaLR(
        opt, lambda s: min(1, (s + 1) / warm) * 0.5 * (1 + math.cos(math.pi * min(1, s / args.steps))))
    loss_fn = nn.CrossEntropyLoss(ignore_index=-100)

    main_it = batches(train, args.batch, rng)
    real_it = batches(real, args.batch, rng) if real["text"] else None
    best = -1
    log = open(os.path.join(out, "log.jsonl"), "a")
    t0 = time.time()
    running = 0.0
    for step in range(1, args.steps + 1):
        use_real = real_it is not None and rng.random() < args.real_weight
        rows, b = (real, next(real_it)) if use_real else (train, next(main_it))
        ids, cases, lengths, y = make_batch(vocab, [rows["text"][i] for i in b], [rows["tags"][i] for i in b], args.device)
        with torch.autocast(args.device, dtype=torch.bfloat16, enabled=not args.no_amp and args.device != "cpu"):
            logits = model(ids, cases, lengths if args.pack else None)
        loss = loss_fn(logits.float().reshape(-1, logits.shape[-1]), y.reshape(-1))
        opt.zero_grad(set_to_none=True)
        loss.backward()
        nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        sched.step()
        running = 0.98 * running + 0.02 * loss.item() if step > 1 else loss.item()
        if step % 500 == 0:
            print(f"step {step} loss {running:.4f} lr {sched.get_last_lr()[0]:.2e} "
                  f"{step * args.batch / (time.time() - t0):.0f} ex/s", flush=True)
        if step % args.eval_every == 0 or step == args.steps:
            ca, ex, _ = evaluate(model, vocab, test, args.device)
            rca, rex, _ = evaluate(model, vocab, real_test, args.device)
            rec = dict(step=step, loss=running, test_char=ca, test_exact=ex, real_char=rca, real_exact=rex)
            print(json.dumps(rec), flush=True)
            log.write(json.dumps(rec) + "\n")
            log.flush()
            score = ex + rex
            if score > best:
                best = score
                torch.save({"config": model.config, "state_dict": model.state_dict(), "step": step, "eval": rec},
                           os.path.join(out, "model.pt"))


if __name__ == "__main__":
    main()
