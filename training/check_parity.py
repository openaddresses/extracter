"""Check the native runtime against the PyTorch reference on test strings.

Usage: uv run python training/check_parity.py checkpoints/tok-v1 [--n 5000]
"""

import argparse
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))
sys.path.insert(0, os.path.dirname(__file__))

import addressparser_native  # noqa: E402
from addressparser.parser import TokenParser  # noqa: E402
from train import load_split, load_stratified  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("model_dir")
    ap.add_argument("--n", type=int, default=100)
    args = ap.parse_args()
    ref = TokenParser(args.model_dir, dequantize=True)
    nat = addressparser_native.Parser(os.path.join(args.model_dir, "model.bin"))
    texts = list(load_stratified("test", args.n)["text"]) + list(load_split("atp_real_test")["text"])
    texts += [line.split('"text": "')[1].split('"')[0] for line in open(os.path.join(os.path.dirname(__file__), "..", "tests", "gold.jsonl"))]
    bad = 0
    for t in texts:
        a = [(lab, s, e) for lab, s, e in ref.parse_spans([t])[0]]
        b = nat.parse_spans(t)
        if a != b:
            bad += 1
            if bad <= 10:
                print(f"MISMATCH {t!r}\n  ref    {a}\n  native {b}")
    print(f"{len(texts) - bad}/{len(texts)} identical")


if __name__ == "__main__":
    main()
