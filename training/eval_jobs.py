"""Parse held-out job-posting and store-listing text (training/jobs.py, test split).

Positive kinds must parse exactly (the same components, character for character; phone
numbers ignored); negative kinds must have no address component and a low address score.

Usage: uv run python training/eval_jobs.py checkpoints/tok-v11/model.bin [--n 3000]
"""

import argparse
import collections
import os
import sys

sys.path[:0] = [os.path.dirname(__file__), os.path.join(os.path.dirname(__file__), "..", "src")]
from addressparser_native import Parser  # noqa: E402

from jobs import CHAR_LABEL, JobText, spans_of  # noqa: E402
from pages import load_names  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("model")
    ap.add_argument("--n", type=int, default=3000)
    ap.add_argument("--show", type=int, default=0, help="print this many errors per kind")
    args = ap.parse_args()
    p = Parser(args.model)
    gen = JobText("test", seed=2024, names=load_names("test", 5_000))
    ok, n, shown = collections.Counter(), collections.Counter(), collections.Counter()
    flagged = collections.Counter()
    for _ in range(args.n):
        text, tags = gen.example()
        kind = gen.kind
        gold = {(CHAR_LABEL[c], a, b) for a, b, c in spans_of(tags) if c != "j"}
        pred = {(lab, a, b) for lab, a, b in p.parse_spans(text) if lab != "phone"}
        n[kind] += 1
        if kind.startswith("neg:"):
            good = not pred
            if p.has_score and p.address_score(text) >= 0.5:
                flagged[kind] += 1
        else:
            good = pred == gold
        ok[kind] += good
        if not good and shown[kind] < args.show:
            shown[kind] += 1
            print(f"  {kind:12s} {text!r}\n      got  {sorted((l, text[a:b]) for l, a, b in pred)}"
                  f"\n      want {sorted((l, text[a:b]) for l, a, b in gold)}")
    pos = [k for k in n if not k.startswith("neg:")]
    neg = [k for k in n if k.startswith("neg:")]
    for k in sorted(pos):
        print(f"{k:14s} exact {ok[k] / n[k]:.3f}  (n={n[k]})")
    for k in sorted(neg):
        print(f"{k:14s} clean {ok[k] / n[k]:.3f}  score>=0.5 {flagged[k] / n[k]:.3f}  (n={n[k]})")
    print(f"positives exact {sum(ok[k] for k in pos) / sum(n[k] for k in pos):.3f}; "
          f"negatives clean {sum(ok[k] for k in neg) / sum(n[k] for k in neg):.3f}, "
          f"flagged {sum(flagged[k] for k in neg) / sum(n[k] for k in neg):.3f}")


if __name__ == "__main__":
    main()
