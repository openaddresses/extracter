"""Parse addresses cut off part-way, as typed into an autocomplete box.

Each held-out address is cut at every word (no trailing space, "1600 Pennsylvania"), after the
separator that follows a word ("1600 Pennsylvania "), and part-way into a word ("1600 Penn").
The gold labels are the full address's labels clipped to the cut. Two scores per cut kind:

  exact      every component of the prefix matches
  committed  the components that end before the last word match (what a UI can trust
             while the user is still typing that word)

and the share of prefixes of two or more words that get an address score >= 0.5.

Usage: uv run python training/eval_autocomplete.py checkpoints/tok-v11/model.bin [--n 2000]
"""

import argparse
import collections
import os
import random
import sys

sys.path[:0] = [os.path.dirname(__file__), os.path.join(os.path.dirname(__file__), "..", "src")]
from addressparser_native import Parser  # noqa: E402

from addressparser.tokens import tokenize  # noqa: E402
from evaluate import norm, spans_from_tags  # noqa: E402
from train import load_split, load_stratified  # noqa: E402

KINDS = ("word", "after-sep", "mid-word")


def char_spans(tags):
    """[(label, start, end)] from a tag string (labels by name)."""
    from evaluate import LABELS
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
    return out


def cuts(text, rng):
    """[(kind, prefix_length)] for one address."""
    toks = tokenize(text)
    out = []
    for k, (a, b) in enumerate(toks):
        out.append(("word", b))
        if b < len(text) and k + 1 < len(toks):
            out.append(("after-sep", toks[k + 1][0]))
        if b - a >= 3:
            out.append(("mid-word", a + rng.randint(1, b - a - 1)))
    return out


def committed(spans, last_start):
    return collections.Counter((lab, norm(v)) for lab, v, end in spans if end <= last_start and norm(v))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("model")
    ap.add_argument("--n", type=int, default=2000, help="addresses per source")
    ap.add_argument("--data", default=None)
    ap.add_argument("--show", type=int, default=0)
    args = ap.parse_args()
    p = Parser(args.model)
    rng = random.Random(7)
    sources = {"test": load_stratified("test", 300), "real": load_split("atp_real_test")}
    for name, rows in sources.items():
        idx = list(range(len(rows["text"])))
        rng.shuffle(idx)
        ok, com, n, flagged, multi = (collections.Counter() for _ in range(5))
        shown = collections.Counter()
        for i in idx[: args.n]:
            text, tags = rows["text"][i], rows["tags"][i]
            for kind, k in cuts(text, rng):
                pre = text[:k]
                gold_spans = [(lab, a, min(b, k)) for lab, a, b in char_spans(tags) if a < k]
                gold = collections.Counter((lab, norm(pre[a:b])) for lab, a, b in gold_spans if norm(pre[a:b]))
                spans = p.parse_spans(pre)
                pred = collections.Counter((lab, norm(pre[a:b])) for lab, a, b in spans
                                           if lab != "phone" and norm(pre[a:b]))
                good = pred == gold
                n[kind] += 1
                ok[kind] += good
                toks = tokenize(pre)
                last = toks[-1][0] if toks and kind != "after-sep" else len(pre)
                cg = committed([(lab, pre[a:b], b) for lab, a, b in gold_spans], last)
                cp = committed([(lab, pre[a:b], b) for lab, a, b in spans if lab != "phone"], last)
                com[kind] += cg == cp
                if not good and shown[kind] < args.show:
                    shown[kind] += 1
                    print(f"  x {kind:9s} {pre!r}\n      got  {sorted(pred)}\n      want {sorted(gold)}")
                if len(toks) >= 2 and gold:
                    multi[kind] += 1
                    flagged[kind] += p.address_score(pre) >= 0.5
        print(f"== {name}")
        for kind in KINDS:
            print(f"  {kind:9s} exact {ok[kind] / n[kind]:.3f}  committed {com[kind] / n[kind]:.3f}  "
                  f"score>=0.5 {flagged[kind] / max(1, multi[kind]):.3f}  (n={n[kind]})")
        tot = sum(n.values())
        print(f"  all       exact {sum(ok.values()) / tot:.3f}  committed {sum(com.values()) / tot:.3f}  "
              f"score>=0.5 {sum(flagged.values()) / max(1, sum(multi.values())):.3f}")


if __name__ == "__main__":
    main()
