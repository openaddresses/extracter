"""Train the fast token-level tagger.

Usage: uv run python training/train_tok.py --run tok-v1 [--steps 60000]
Writes checkpoints/<run>/model.pt
"""

import argparse
import glob
import json
import math
import os
import random
import sys
import time

import pyarrow.parquet as pq
import torch
from torch import nn
from torch.utils.data import DataLoader, IterableDataset, get_worker_info

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))
sys.path.insert(0, os.path.dirname(__file__))

from addressparser.labels import LABELS, begin_tag, inside_tag  # noqa: E402
from addressparser.model import TokenTagger  # noqa: E402
from addressparser.tokens import token_features, token_tags, tokenize  # noqa: E402
from train import DATA, load_split, load_stratified  # noqa: E402

ROOT = os.path.join(os.path.dirname(__file__), "..")
# tags from the "phone" label on are not address components (the address score ignores them)
PHONE_TAG = 1 + 2 * LABELS.index("phone")
MAX_TOKENS = 48
MAX_FEATS = 40  # must cover every feature a token can have (6 + 4 + MAX_NGRAMS)


def encode(text, tags, table_size):
    toks = tokenize(text)[:MAX_TOKENS]
    if not toks:
        return None
    feats = token_features(text, toks, table_size)
    ys = []
    for label, begin in token_tags(toks, tags):
        if label == ".":
            ys.append(0)
        else:
            lid = ord(label) - 97
            ys.append(begin_tag(lid) if begin else inside_tag(lid))
    return [f[:MAX_FEATS] for f in feats], ys


def truncate(rng, text, tags):
    """Cut an address short, as an autocomplete box sees it: at a word end, after the separator
    following a word, or part-way into a word. The tags are cut with it."""
    toks = tokenize(text)
    if len(toks) < 2 or all(c == "." for c in tags):
        return text, tags
    a, b = toks[rng.randrange(len(toks) - 1)] if rng.random() < 0.9 else toks[-1]
    r = rng.random()
    if r < 0.45 and b - a >= 2:
        k = a + rng.randint(1, b - a - 1)   # part-way into a word
    elif r < 0.75:
        k = b                               # right after a word
    else:
        k = b + 1                           # with the separator after it
        while k < len(text) and text[k] in " ,;" and rng.random() < 0.5:
            k += 1
    k = min(k, len(text))
    return text[:k], tags[:k]


def collate(examples, table_size):
    examples = [e for e in examples if e is not None]
    T = max(len(f) for f, _ in examples)
    F = max(len(x) for f, _ in examples for x in f)
    feats = torch.full((len(examples), T, F), table_size, dtype=torch.long)
    mask = torch.zeros(len(examples), T, dtype=torch.bool)
    y = torch.full((len(examples), T), -100, dtype=torch.long)
    for i, (f, ys) in enumerate(examples):
        for j, x in enumerate(f):
            feats[i, j, : len(x)] = torch.tensor(x)
        mask[i, : len(f)] = True
        y[i, : len(ys)] = torch.tensor(ys)
    return feats, mask, y


class Shards(IterableDataset):
    def __init__(self, split, table_size, batch, seed, real_weight=0.0, hard_frac=0.0, hard_embed_frac=0.0,
                 jobs_frac=0.0, prefix_frac=0.0):
        self.hard_frac, self.hard_embed_frac, self.jobs_frac = hard_frac, hard_embed_frac, jobs_frac
        self.prefix_frac = prefix_frac
        self.files = sorted(glob.glob(os.path.join(os.environ.get("ADDRESSPARSER_DATA", DATA), split, "*.parquet")))
        self.real = load_split("atp_real_train") if real_weight else None
        self.real_weight = real_weight
        self.table_size, self.batch, self.seed = table_size, batch, seed

    def __iter__(self):
        info = get_worker_info()
        wid, nw = (info.id, info.num_workers) if info else (0, 1)
        rng = random.Random(self.seed * 1000 + wid)
        files = self.files[wid::nw] or self.files
        sentences = ()
        if self.hard_frac or self.hard_embed_frac:
            from negatives import SEPARATORS, ShapeFilter, hard_negative, load_pools
            sentences = load_pools()["train"].get("sentence", [])
            shapes = ShapeFilter()

            def hard_negative_ok():
                # skip negatives with address-only token shapes ("CB8", "18.", "3/7")
                for _ in range(8):
                    h = hard_negative(rng, sentences)
                    if shapes.ok(h):
                        return h
                return h
        jobs = None
        if self.jobs_frac:
            from jobs import JobText
            from pages import load_names
            jobs = JobText("train", seed=self.seed * 1000 + wid, names=load_names("train", 20_000))
        while True:
            rng.shuffle(files)
            for f in files:
                t = pq.read_table(f, columns=["text", "tags"])
                texts, tags = t.column("text").to_pylist(), t.column("tags").to_pylist()
                order = list(range(len(texts)))
                rng.shuffle(order)
                for s in range(0, len(order), self.batch):
                    if self.real and rng.random() < self.real_weight:
                        idx = rng.sample(range(len(self.real["text"])), self.batch)
                        ex = [encode(self.real["text"][i], self.real["tags"][i], self.table_size) for i in idx]
                    else:
                        idx = order[s: s + self.batch]
                        pairs = [(texts[i], tags[i]) for i in idx]
                        if self.hard_frac or self.hard_embed_frac:
                            out = []
                            for t, g in pairs:
                                r = rng.random()
                                if r < self.hard_frac:           # replace with a hard negative
                                    t = hard_negative_ok()
                                    g = "." * len(t)
                                elif r < self.hard_frac + self.hard_embed_frac and any(c != "." for c in g):
                                    h = hard_negative_ok()  # address followed or preceded by one
                                    sep = rng.choice(SEPARATORS)
                                    if rng.random() < 0.7:
                                        t, g = t + sep + h, g + "." * (len(sep) + len(h))
                                    else:
                                        t, g = h + sep + t, "." * (len(h) + len(sep)) + g
                                out.append((t, g))
                            pairs = out
                        if jobs:   # job-posting and store-listing text (training/jobs.py)
                            pairs = [jobs.example() if rng.random() < self.jobs_frac else p for p in pairs]
                        if self.prefix_frac:   # addresses cut short, for autocomplete
                            pairs = [truncate(rng, *p) if rng.random() < self.prefix_frac else p for p in pairs]
                        ex = [encode(t, g, self.table_size) for t, g in pairs]
                    yield collate(ex, self.table_size)


@torch.no_grad()
def evaluate(model, rows, table_size, device):
    model.eval()
    exact = n = 0
    for s in range(0, len(rows["text"]), 512):
        ex = [encode(t, g, table_size) for t, g in zip(rows["text"][s: s + 512], rows["tags"][s: s + 512])]
        feats, mask, y = collate(ex, table_size)
        pred = model(feats.to(device), mask.to(device)).argmax(-1).cpu()
        ok = ((pred == y) | (y == -100)).all(1)
        exact += ok.sum().item()
        n += len(ok)
    model.train()
    return exact / max(n, 1)


@torch.no_grad()
def evaluate_score(model, rows, table_size, device):
    """Address score on score_test: AUC, accuracy at 0.5, and exact tagging (incl. outside tokens)."""
    model.eval()
    scores, labels, exact = [], [], 0
    for s in range(0, len(rows["text"]), 512):
        ex = [encode(t, g, table_size) for t, g in zip(rows["text"][s: s + 512], rows["tags"][s: s + 512])]
        feats, mask, y = collate(ex, table_size)
        logits, sc = model(feats.to(device), mask.to(device), with_score=True)
        pred = logits.argmax(-1).cpu()
        exact += ((pred == y) | (y == -100)).all(1).sum().item()
        scores += torch.sigmoid(sc.float()).cpu().tolist()
        labels += ((y > 0) & (y < PHONE_TAG)).any(1).tolist()
    model.train()
    pos = [s for s, l in zip(scores, labels) if l]
    neg = [s for s, l in zip(scores, labels) if not l]
    # AUC by ranking (fine at these sizes)
    order = sorted([(s, 1) for s in pos] + [(s, 0) for s in neg])
    rank_sum = sum(i + 1 for i, (_, l) in enumerate(order) if l)
    auc = (rank_sum - len(pos) * (len(pos) + 1) / 2) / max(1, len(pos) * len(neg))
    acc = sum((s > 0.5) == l for s, l in zip(scores, labels)) / max(1, len(labels))
    out = dict(score_auc=round(auc, 4), score_acc=round(acc, 4), score_exact=round(exact / max(1, len(labels)), 4))
    # generated hard negatives (fixed seed, test-split sentences): share flagged as addresses
    from negatives import hard_negative, load_pools
    global _HARD
    if "_HARD" not in globals():
        rng, sents = random.Random(12345), load_pools()["test"].get("sentence", [])
        _HARD = [hard_negative(rng, sents) for _ in range(2000)]
    model.eval()
    flagged = 0
    with torch.no_grad():
        for s in range(0, len(_HARD), 500):
            ex = [encode(t, "." * len(t), table_size) for t in _HARD[s: s + 500]]
            feats, mask, _ = collate(ex, table_size)
            _, sc = model(feats.to(device), mask.to(device), with_score=True)
            flagged += (sc > 0).sum().item()
    model.train()
    out["hard_flagged"] = round(flagged / len(_HARD), 4)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", default="tok-v1")
    ap.add_argument("--steps", type=int, default=60_000)
    ap.add_argument("--batch", type=int, default=512)
    ap.add_argument("--lr", type=float, default=3e-3)
    ap.add_argument("--table-bits", type=int, default=18)
    ap.add_argument("--dim", type=int, default=64)
    ap.add_argument("--conv", type=int, default=96)
    ap.add_argument("--layers", type=int, default=4)
    ap.add_argument("--lstm", type=int, default=0)
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--real-weight", type=float, default=0.03)
    ap.add_argument("--eval-every", type=int, default=5000)
    ap.add_argument("--init", help="start from this checkpoint's weights (fine-tuning)")
    ap.add_argument("--warmup", type=int, default=1000)
    ap.add_argument("--hard-frac", type=float, default=0.0, help="share of training rows replaced by hard negatives")
    ap.add_argument("--hard-embed-frac", type=float, default=0.0, help="share of rows with a hard negative attached")
    ap.add_argument("--jobs-frac", type=float, default=0.0, help="share of rows replaced by job-posting text (jobs.py)")
    ap.add_argument("--prefix-frac", type=float, default=0.0,
                    help="share of rows cut short at a word end or mid-word (autocomplete)")
    ap.add_argument("--score-weight", type=float, default=0.5, help="weight of the address-score loss (0: no score head)")
    ap.add_argument("--device", default="mps" if torch.backends.mps.is_available() else "cpu")
    args = ap.parse_args()

    out = os.path.join(ROOT, "checkpoints", args.run)
    os.makedirs(out, exist_ok=True)
    table = 1 << args.table_bits
    torch.manual_seed(1)
    test = load_stratified("test", 300)
    real_test = load_split("atp_real_test")
    with_score = args.score_weight > 0
    score_test = load_split("score_test", 6000) if with_score else None

    model = TokenTagger(table, dim=args.dim, conv=args.conv, layers=args.layers, lstm=args.lstm,
                        score=with_score).to(args.device)
    if args.init:
        state = torch.load(args.init, map_location="cpu")["state_dict"]
        # a model with more labels: keep the old output rows, the new ones start fresh
        for k in ("out.weight", "out.bias"):
            new = model.state_dict()[k].clone()
            if state[k].shape != new.shape:
                new[: state[k].shape[0]] = state[k]
                state[k] = new
        missing, unexpected = model.load_state_dict(state, strict=False)
        print(f"initialised from {args.init} (missing {missing}, unexpected {unexpected})", flush=True)
    n_emb = model.emb.weight.numel()
    n_all = sum(p.numel() for p in model.parameters())
    print(f"params {n_all:,} (embeddings {n_emb:,}, rest {n_all - n_emb:,})", flush=True)
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=0.0)
    warm = args.warmup
    sched = torch.optim.lr_scheduler.LambdaLR(
        opt, lambda s: min(1, (s + 1) / warm) * 0.5 * (1 + math.cos(math.pi * min(1, s / args.steps))))
    loss_fn = nn.CrossEntropyLoss(ignore_index=-100)
    loader = DataLoader(Shards("train", table, args.batch, 1, args.real_weight, args.hard_frac, args.hard_embed_frac,
                               args.jobs_frac, args.prefix_frac), batch_size=None,
                        num_workers=args.workers, prefetch_factor=4, persistent_workers=True)
    log = open(os.path.join(out, "log.jsonl"), "a")
    best, running, t0 = -1, 0.0, time.time()
    for step, (feats, mask, y) in enumerate(loader, start=1):
        y = y.to(args.device)
        if with_score:
            logits, sc = model(feats.to(args.device), mask.to(args.device), with_score=True)
            target = ((y > 0) & (y < PHONE_TAG)).any(1).float()  # contains an address (phone doesn't count)
            loss = loss_fn(logits.reshape(-1, logits.shape[-1]), y.reshape(-1)) + \
                args.score_weight * nn.functional.binary_cross_entropy_with_logits(sc, target)
        else:
            logits = model(feats.to(args.device), mask.to(args.device))
            loss = loss_fn(logits.reshape(-1, logits.shape[-1]), y.reshape(-1))
        opt.zero_grad(set_to_none=True)
        loss.backward()
        nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        sched.step()
        running = 0.98 * running + 0.02 * loss.item() if step > 1 else loss.item()
        if step % 500 == 0:
            print(f"step {step} loss {running:.4f} {step * args.batch / (time.time() - t0):.0f} ex/s", flush=True)
        if step % args.eval_every == 0 or step == args.steps:
            rec = dict(step=step, loss=running, test_exact=evaluate(model, test, table, args.device),
                       real_exact=evaluate(model, real_test, table, args.device))
            if with_score:
                rec.update(evaluate_score(model, score_test, table, args.device))
            print(json.dumps(rec), flush=True)
            log.write(json.dumps(rec) + "\n")
            log.flush()
            score = rec["test_exact"] + rec["real_exact"]
            if score > best:
                best = score
                torch.save({"kind": "token", "config": model.config, "state_dict": model.state_dict(),
                            "step": step, "eval": rec}, os.path.join(out, "model.pt"))
        if step >= args.steps:
            break


if __name__ == "__main__":
    main()
