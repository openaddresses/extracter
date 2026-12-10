"""Evaluate a trained model.

  gold set    tests/gold.jsonl: hand-labeled messy addresses
  test        held-out rendered OA places
  atp_real    real addr:full strings from held-out ATP spiders

Usage: uv run python training/evaluate.py checkpoints/v1 [--show-errors 20]
"""

import argparse
import collections
import json
import os
import re
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))
sys.path.insert(0, os.path.dirname(__file__))

from addressparser.labels import LABEL_ID, LABELS  # noqa: E402
from addressparser.parser import AddressParser  # noqa: E402
from train import load_split  # noqa: E402

ROOT = os.path.join(os.path.dirname(__file__), "..")


def norm(s):
    return re.sub(r"\s+", " ", s).strip(" ,").casefold()


def spans_from_tags(text, tags):
    out, cur = [], None
    for i, c in enumerate(tags):
        if c == ".":
            if cur:
                out.append(cur)
                cur = None
            continue
        lab = LABELS[ord(c.lower()) - 97]
        if cur is None or c.isupper() or cur[0] != lab:
            if cur:
                out.append(cur)
            cur = [lab, i, i + 1]
        else:
            cur[2] = i + 1
    if cur:
        out.append(cur)
    return [(lab, text[a:b]) for lab, a, b in out]


def as_counter(pairs):
    return collections.Counter((lab, norm(v)) for lab, v in pairs)


class Scorer:
    def __init__(self):
        self.tp = collections.Counter()
        self.fp = collections.Counter()
        self.fn = collections.Counter()
        self.exact = 0
        self.n = 0
        self.by_cc = collections.defaultdict(lambda: [0, 0])

    def add(self, pred, gold, cc=None):
        p, g = as_counter(pred), as_counter(gold)
        for k in p | g:
            self.tp[k[0]] += min(p[k], g[k])
            self.fp[k[0]] += max(0, p[k] - g[k])
            self.fn[k[0]] += max(0, g[k] - p[k])
        ok = p == g
        self.exact += ok
        self.n += 1
        if cc:
            self.by_cc[cc][0] += ok
            self.by_cc[cc][1] += 1
        return ok

    def report(self, name, per_country=False):
        print(f"\n== {name}: exact match {self.exact / max(self.n, 1):.3f} ({self.exact}/{self.n})")
        print(f"   {'label':14s} {'prec':>6s} {'rec':>6s} {'f1':>6s} {'support':>8s}")
        for lab in LABELS:
            tp, fp, fn = self.tp[lab], self.fp[lab], self.fn[lab]
            if tp + fn == 0 and fp == 0:
                continue
            p = tp / max(tp + fp, 1)
            r = tp / max(tp + fn, 1)
            f = 2 * p * r / max(p + r, 1e-9)
            print(f"   {lab:14s} {p:6.3f} {r:6.3f} {f:6.3f} {tp + fn:8d}")
        if per_country:
            rows = sorted(self.by_cc.items(), key=lambda kv: -kv[1][1])
            print("   per country (exact):", ", ".join(f"{cc} {a / b:.2f}" for cc, (a, b) in rows if b >= 50))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("model_dir")
    ap.add_argument("--limit", type=int, default=20000)
    ap.add_argument("--show-errors", type=int, default=0)
    ap.add_argument("--gold", default=os.path.join(ROOT, "tests", "gold.jsonl"))
    args = ap.parse_args()

    parser = AddressParser(args.model_dir)

    gold = [json.loads(line) for line in open(args.gold, encoding="utf-8") if line.strip()]
    s = Scorer()
    errors = []
    for g in gold:
        pred = parser.parse(g["text"])
        if not s.add(pred, list(g["expect"].items())):
            errors.append((g["text"], pred, g["expect"]))
    s.report("gold")
    for text, pred, exp in errors:
        print(f"   x {text!r}\n       got  {pred}\n       want {list(exp.items())}")

    for split in ("test", "atp_real_test"):
        rows = load_split(split, args.limit)
        if not rows["text"]:
            continue
        s = Scorer()
        preds = []
        for i in range(0, len(rows["text"]), 512):
            preds.extend(parser.parse_spans(rows["text"][i: i + 512]))
        shown = 0
        for text, tags, cc, sp in zip(rows["text"], rows["tags"], rows["country"], preds):
            pred = [(lab, text[a:b]) for lab, a, b in sp]
            gold_pairs = spans_from_tags(text, tags)
            if not s.add(pred, gold_pairs, cc) and shown < args.show_errors:
                shown += 1
                print(f"   x [{cc}] {text!r}\n       got  {pred}\n       want {gold_pairs}")
        s.report(split, per_country=True)


if __name__ == "__main__":
    main()
