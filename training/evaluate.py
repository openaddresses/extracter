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
import time

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))
sys.path.insert(0, os.path.dirname(__file__))

from addressparser.labels import LABELS  # noqa: E402
from addressparser.parser import AddressParser  # noqa: E402
from train import load_split, load_stratified  # noqa: E402

ROOT = os.path.join(os.path.dirname(__file__), "..")


def norm(s):
    """Loose comparison key: case, spacing and punctuation insensitive (libpostal drops punctuation)."""
    return re.sub(r"[\W_]+", "", s.casefold())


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
            macro = sum(a / b for _, (a, b) in rows) / max(len(rows), 1)
            print(f"   macro-avg exact over {len(rows)} countries: {macro:.3f}")
            print("   per country (exact):", ", ".join(f"{cc} {a / b:.2f}" for cc, (a, b) in rows if b >= 50))


LIBPOSTAL_MAP = {
    "house": "name", "house_number": "house_number", "road": "street", "unit": "unit", "level": "unit",
    "staircase": "unit", "entrance": "unit", "po_box": "unit", "suburb": "district", "city_district": "district",
    "island": "district", "city": "city", "state": "region", "country_region": "region", "state_district": "region",
    "postcode": "postcode", "country": "country",
}


class Ours:
    name = "ours"

    def __init__(self, model_dir, device="cpu"):
        self.p = AddressParser(model_dir, device=device)

    def parse_many(self, texts):
        out = []
        for i in range(0, len(texts), 256):
            chunk = texts[i: i + 256]
            for t, sp in zip(chunk, self.p.parse_spans(chunk)):
                out.append([(lab, t[a:b]) for lab, a, b in sp])
        return out


class Native:
    name = "native"

    def __init__(self, model_path):
        import addressparser_native
        if os.path.isdir(model_path):
            model_path = os.path.join(model_path, "model.bin")
        self.p = addressparser_native.Parser(model_path)

    def parse_many(self, texts):
        return [self.p.parse(t) for t in texts]


class TokenRef:
    name = "token-ref"

    def __init__(self, model_dir, dequantize=True):
        from addressparser.parser import TokenParser
        self.p = TokenParser(model_dir, dequantize=dequantize)

    def parse_many(self, texts):
        return [[(lab, t[a:b]) for lab, a, b in sp] for t, sp in zip(texts, self.p.parse_spans(texts))]


class Libpostal:
    name = "libpostal"

    def __init__(self):
        from postal.parser import parse_address
        self.parse_address = parse_address

    def parse_many(self, texts):
        out = []
        for t in texts:
            merged = []
            for v, lab in self.parse_address(t):
                lab = LIBPOSTAL_MAP.get(lab)
                if lab is None:
                    continue
                if merged and merged[-1][0] == lab and lab == "unit":
                    merged[-1] = (lab, merged[-1][1] + " " + v)
                else:
                    merged.append((lab, v))
            out.append(merged)
        return out


def run(engine, texts):
    t = time.perf_counter()
    preds = engine.parse_many(texts)
    return preds, len(texts) / (time.perf_counter() - t)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("model_dir", nargs="?")
    ap.add_argument("--engine", default="ours", choices=["ours", "native", "token-ref", "libpostal"])
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--limit", type=int, default=20000)
    ap.add_argument("--per-country", type=int, default=300)
    ap.add_argument("--show-errors", type=int, default=0)
    ap.add_argument("--splits", default="test,atp_real_test")
    ap.add_argument("--gold", default=os.path.join(ROOT, "tests", "gold.jsonl"))
    args = ap.parse_args()

    t = time.perf_counter()
    engine = {"ours": lambda: Ours(args.model_dir, args.device), "native": lambda: Native(args.model_dir),
              "token-ref": lambda: TokenRef(args.model_dir), "libpostal": Libpostal}[args.engine]()
    engine.parse_many(["warm up 1 main st"])
    print(f"[{engine.name}] load time {time.perf_counter() - t:.2f}s")

    gold = [json.loads(line) for line in open(args.gold, encoding="utf-8") if line.strip()]
    preds, _ = run(engine, [g["text"] for g in gold])
    s = Scorer()
    for g, pred in zip(gold, preds):
        if not s.add(pred, list(g["expect"].items())) and args.show_errors:
            print(f"   x {g['text']!r}\n       got  {pred}\n       want {list(g['expect'].items())}")
    s.report(f"{engine.name} gold")

    for split in [x for x in args.splits.split(",") if x]:
        rows = load_stratified(split, args.per_country) if split == "test" else load_split(split, args.limit)
        if not rows["text"]:
            continue
        preds, rate = run(engine, rows["text"])
        s = Scorer()
        shown = 0
        for text, tags, cc, pred in zip(rows["text"], rows["tags"], rows["country"], preds):
            gold_pairs = spans_from_tags(text, tags)
            if not s.add(pred, gold_pairs, cc) and shown < args.show_errors:
                shown += 1
                print(f"   x [{cc}] {text!r}\n       got  {pred}\n       want {gold_pairs}")
        s.report(f"{engine.name} {split} ({rate:.0f} addr/s single-threaded)", per_country=True)


if __name__ == "__main__":
    main()
