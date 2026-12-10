"""Evaluate the address score and whether parsing leaves non-address text out.

Uses the held-out score_test split (addresses, addresses embedded in other text, and pure
non-address text, all from test-only pools) plus a hand-written set of tricky inputs.

Usage: uv run python training/eval_score.py checkpoints/tok-v4/model.bin [--data data/dataset-v4]
"""

import argparse
import collections
import os
import sys

sys.path[:0] = [os.path.dirname(__file__), os.path.join(os.path.dirname(__file__), "..", "src")]
from addressparser_native import Parser  # noqa: E402
from evaluate import as_counter, spans_from_tags  # noqa: E402
from train import load_split  # noqa: E402

# (text, contains an address?) — hand-written, never used in training
TRICKY = [
    ("hello, how are you doing today?", False), ("The quick brown fox jumps over the lazy dog", False),
    ("Call me at 555-123-4567 after 5pm", False), ("Open Mon-Fri 9am-5pm", False),
    ("https://example.com/about", False), ("I love pizza", False), ("asdf qwer zxcv", False),
    ("Order #12345 shipped", False), ("Meeting moved to Thursday at 3", False), ("Total: $42.50", False),
    ("jane.doe@example.com", False), ("Lorem ipsum dolor sit amet", False), ("Bitte rufen Sie mich zurück", False),
    ("Merci beaucoup pour votre aide", False), ("今日はいい天気ですね", False), ("Спасибо за покупку!", False),
    ("Room 12 is booked until Friday", False), ("Version 2.3.1 released", False), ("10 items in your cart", False),
    ("Flight BA 286 departs 10:40", False),
    ("1600 Pennsylvania Ave NW, Washington, DC 20500", True), ("Flat 3, 221B Baker St, London NW1 6XE", True),
    ("Saarbrückener Str. 230, 38116 Braunschweig", True), ("東京都千代田区千代田1-1", True),
    ("Via Roma 15, 00184 Roma", True), ("ул. Тверская, 7, Москва, 125009", True),
    ("Visit us at 12 Main St, Springfield! Open 9-5", True), ("Ship to: 4 Rue de Rivoli, 75004 Paris. Tel 01 23 45 67 89", True),
    ("Main Street", True), ("Paris", True), ("90210", True), ("Apt 4B", True),
]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("model")
    ap.add_argument("--data")
    args = ap.parse_args()
    p = Parser(args.model)
    if not p.has_score:
        sys.exit("this model has no address-score head")

    rows = load_split("score_test", columns=("text", "tags", "source"), data=args.data)
    groups = collections.defaultdict(list)  # kind -> [(score, positive)]
    exact = collections.Counter()
    total = collections.Counter()
    for text, tags, src in zip(rows["text"], rows["tags"], rows["source"]):
        pos = any(c != "." for c in tags)
        kind = "negative" if src == "negative" else "embedded" if src.endswith("+context") else "address"
        s = p.address_score(text)
        groups[kind].append((s, pos))
        total[kind] += 1
        exact[kind] += as_counter(p.parse(text)) == as_counter(spans_from_tags(text, tags))

    allp = [s for g in groups.values() for s, pos in g if pos]
    alln = [s for g in groups.values() for s, pos in g if not pos]
    order = sorted([(s, 1) for s in allp] + [(s, 0) for s in alln])
    rank = sum(i + 1 for i, (_, l) in enumerate(order) if l)
    auc = (rank - len(allp) * (len(allp) + 1) / 2) / (len(allp) * len(alln))
    print(f"score_test: {len(allp)} with an address, {len(alln)} without; AUC {auc:.4f}\n")
    print("components exactly right (non-address text must be left out):")
    for k in ("address", "embedded", "negative"):
        print(f"  {k:9s} {exact[k] / max(1, total[k]):.3f}  (n={total[k]})")
    print("\nthreshold  precision  recall  false-positive rate  | addresses  embedded  negatives flagged")
    for th in (0.1, 0.3, 0.5, 0.7, 0.9, 0.95):
        tp = sum(s >= th for s in allp)
        fp = sum(s >= th for s in alln)
        rate = {k: sum(s >= th for s, _ in g) / max(1, len(g)) for k, g in groups.items()}
        print(f"  {th:4.2f}     {tp / max(1, tp + fp):.4f}    {tp / len(allp):.4f}   {fp / len(alln):.4f}"
              f"               |  {rate.get('address', 0):.3f}      {rate.get('embedded', 0):.3f}     {rate.get('negative', 0):.3f}")

    print("\nhand-written inputs:")
    right = 0
    for text, pos in TRICKY:
        s = p.address_score(text)
        ok = (s >= 0.5) == pos
        right += ok
        print(f"  {'ok ' if ok else 'BAD'} {s:.3f} {'addr' if pos else 'not '}  {text!r:58s} {p.parse(text)}")
    print(f"  {right}/{len(TRICKY)} right at 0.5")


if __name__ == "__main__":
    main()
