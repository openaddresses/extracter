"""Train the stage-1 finder on generated pages (training/pages.py).

The finder reads the parser's embedded tokens (frozen, dequantized from model.bin's int8 table
exactly as the native runtime does) and labels each token none / address / phone. Tokens and
features come from the native library's long_text_features, so training sees exactly what
extract() sees.

Usage: uv run python training/train_finder.py --parser checkpoints/tok-v8 --run finder-v1 [--steps 20000]
Writes checkpoints/<run>/finder.pt; add it to a model file with
  uv run python training/export_native.py checkpoints/tok-v8 --finder checkpoints/<run> --out model.bin
"""

import argparse
import functools
import json
import os
import random
import sys
import time

import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader, IterableDataset, get_worker_info

sys.path[:0] = [os.path.dirname(__file__), os.path.join(os.path.dirname(__file__), "..", "src")]
from addressparser.model import Finder  # noqa: E402
from export_native import quantize_rows  # noqa: E402

ROOT = os.path.join(os.path.dirname(__file__), "..")
MAX_TOKENS = 384
MAX_FEATS = 40


def encode(parser, text, labels, crop_rng=None):
    toks = parser.long_text_features(text)
    if not toks:
        return None
    ys = []
    for a, b, _ in toks:
        span = labels[a:b]
        ys.append(2 if "p" in span else 1 if "a" in span else 0)
    feats = [f[:MAX_FEATS] for _, _, f in toks]
    if crop_rng is not None and len(feats) > MAX_TOKENS:
        s = crop_rng.randrange(len(feats) - MAX_TOKENS + 1)
        feats, ys = feats[s:s + MAX_TOKENS], ys[s:s + MAX_TOKENS]
    return feats, ys


def collate(examples, pad):
    examples = [e for e in examples if e is not None]
    T = max(len(f) for f, _ in examples)
    F = max(len(x) for f, _ in examples for x in f)
    feats = np.full((len(examples), T, F), pad, dtype=np.int64)
    mask = np.zeros((len(examples), T), dtype=bool)
    y = np.full((len(examples), T), -100, dtype=np.int64)
    for i, (f, ys) in enumerate(examples):
        for j, x in enumerate(f):
            feats[i, j, :len(x)] = x
        mask[i, :len(f)] = True
        y[i, :len(ys)] = ys
    return torch.from_numpy(feats), torch.from_numpy(mask), torch.from_numpy(y)


class Pages(IterableDataset):
    def __init__(self, model_bin, seed, n_addresses, p_jobs=0.0):
        self.model_bin, self.seed, self.n_addresses, self.p_jobs = model_bin, seed, n_addresses, p_jobs

    def __iter__(self):
        from addressparser_native import Parser
        from pages import PageGenerator
        wi = get_worker_info()
        wid = wi.id if wi else 0
        gen = PageGenerator("train", seed=self.seed * 1000 + wid, n_addresses=self.n_addresses, p_jobs=self.p_jobs)
        parser = Parser(self.model_bin)
        rng = random.Random(self.seed * 7 + wid)
        while True:
            text, labels, _ = gen.page()
            ex = encode(parser, text, labels, rng)
            if ex is not None:
                yield ex


class Embedder(nn.Module):
    """The parser's frozen token embedding: sum of int8-dequantized rows -> LayerNorm -> ReLU."""

    def __init__(self, ckpt):
        super().__init__()
        sd = ckpt["state_dict"]
        q, scale = quantize_rows(sd["emb.weight"].numpy().astype(np.float32))
        w = torch.from_numpy(q.astype(np.float32) * scale[:, None])
        self.pad = w.shape[0] - 1
        w[self.pad] = 0
        self.emb = nn.Embedding.from_pretrained(w, freeze=True, padding_idx=self.pad)
        self.norm0 = nn.LayerNorm(w.shape[1])
        self.norm0.load_state_dict({"weight": sd["norm0.weight"], "bias": sd["norm0.bias"]})
        for p in self.parameters():
            p.requires_grad_(False)

    @torch.no_grad()
    def forward(self, feats):
        return torch.relu(self.norm0(self.emb(feats).sum(2)))


@torch.no_grad()
def evaluate(embedder, finder, batches, thresholds=(0.05, 0.1, 0.2, 0.3, 0.5)):
    finder.eval()
    probs, ys = [], []
    for feats, mask, y in batches:
        p = torch.softmax(finder(embedder(feats), mask), -1)
        keep = mask
        probs.append((1 - p[..., 0])[keep])
        ys.append(y[keep])
    finder.train()
    p, y = torch.cat(probs), torch.cat(ys)
    pos = y > 0
    out = {"pos_tokens": int(pos.sum()), "tokens": len(y)}
    for th in thresholds:
        hit = p >= th
        out[f"recall@{th}"] = round(float((hit & pos).sum() / pos.sum().clamp(min=1)), 4)
        out[f"flagged@{th}"] = round(float(hit.float().mean()), 4)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--parser", default="checkpoints/tok-v11", help="parser checkpoint dir (model.pt and model.bin)")
    ap.add_argument("--run", required=True)
    ap.add_argument("--steps", type=int, default=20000)
    ap.add_argument("--batch", type=int, default=32)
    ap.add_argument("--lr", type=float, default=3e-3)
    ap.add_argument("--conv", type=int, default=32)
    ap.add_argument("--dilations", default="1,2,4")
    ap.add_argument("--pos-weight", type=float, default=3.0, help="loss weight of address/phone tokens")
    ap.add_argument("--workers", type=int, default=3)
    ap.add_argument("--addresses", type=int, default=150_000, help="addresses loaded per worker")
    ap.add_argument("--eval-pages", type=int, default=400)
    ap.add_argument("--eval-every", type=int, default=2000)
    ap.add_argument("--threads", type=int, default=4)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--p-jobs", type=float, default=0.0, help="share of pages that are job postings (jobs.py)")
    args = ap.parse_args()
    torch.manual_seed(args.seed)
    torch.set_num_threads(args.threads)

    out_dir = os.path.join(ROOT, "checkpoints", args.run)
    os.makedirs(out_dir, exist_ok=True)
    model_bin = os.path.join(args.parser, "model.bin")
    ckpt = torch.load(os.path.join(args.parser, "model.pt"), map_location="cpu")
    embedder = Embedder(ckpt)
    finder = Finder(dim=ckpt["config"]["dim"], conv=args.conv, dilations=[int(d) for d in args.dilations.split(",")])
    print(f"finder params {sum(p.numel() for p in finder.parameters()):,}", flush=True)

    # fixed held-out pages (test-split addresses and negatives)
    from addressparser_native import Parser
    from pages import PageGenerator
    parser = Parser(model_bin)
    gen = PageGenerator("test", seed=12345, n_addresses=20_000)
    held = [encode(parser, *gen.page()[:2]) for _ in range(args.eval_pages)]
    held = [collate(held[i:i + 32], embedder.pad) for i in range(0, len(held), 32)]
    del gen

    loader = DataLoader(Pages(model_bin, args.seed, args.addresses, args.p_jobs), batch_size=args.batch, num_workers=args.workers,
                        collate_fn=functools.partial(collate, pad=embedder.pad), persistent_workers=args.workers > 0,
                        prefetch_factor=4 if args.workers else None)
    opt = torch.optim.AdamW(finder.parameters(), lr=args.lr, weight_decay=0.01)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=args.lr, total_steps=args.steps, pct_start=0.05)
    weight = torch.tensor([1.0, args.pos_weight, args.pos_weight])
    loss_fn = nn.CrossEntropyLoss(weight=weight, ignore_index=-100)

    t0, run_loss = time.time(), 0.0
    for step, (feats, mask, y) in enumerate(loader, 1):
        logits = finder(embedder(feats), mask)
        loss = loss_fn(logits.reshape(-1, 3), y.reshape(-1))
        opt.zero_grad()
        loss.backward()
        opt.step()
        sched.step()
        run_loss += loss.item()
        if step % 500 == 0:
            print(f"step {step} loss {run_loss / 500:.4f} {step * args.batch / (time.time() - t0):.0f} pages/s", flush=True)
            run_loss = 0.0
        if step % args.eval_every == 0 or step == args.steps:
            r = {"step": step, **evaluate(embedder, finder, held)}
            print(json.dumps(r), flush=True)
            torch.save({"kind": "finder", "config": finder.config, "state_dict": finder.state_dict(),
                        "parser": os.path.abspath(args.parser), "eval": r}, os.path.join(out_dir, "finder.pt"))
        if step >= args.steps:
            break
    print(f"done in {(time.time() - t0) / 60:.1f} min", flush=True)


if __name__ == "__main__":
    main()
