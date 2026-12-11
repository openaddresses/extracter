"""Evaluate extract(): finding addresses and phone numbers in long text.

Pages: tests/pages.jsonl (hand-written, never used to design the page generator) and,
with --synthetic N, N held-out generated pages (training/pages.py, test split).

An expected address is found when one address match covers at least 80% of its characters
(a match may also take in a business name line above it). A predicted address match is
correct when it covers 80% of some expected address; "exact" counts expected addresses matched
character for character (ignoring surrounding spaces and trailing , . ;). Phone numbers must match exactly
(ignoring surrounding whitespace).

Usage: uv run python training/eval_extract.py checkpoints/tok-v9/model.bin [--synthetic 500] [--no-finder]
"""

import argparse
import json
import os
import sys
import time

sys.path[:0] = [os.path.dirname(__file__), os.path.join(os.path.dirname(__file__), "..", "src")]
from addressparser_native import Parser  # noqa: E402

ROOT = os.path.join(os.path.dirname(__file__), "..")


def gold_spans(text, items):
    """Expected strings -> (start, end) positions, in order of appearance."""
    out, pos = [], 0
    for it in items:
        i = text.find(it, pos)
        if i < 0:
            i = text.find(it)
        assert i >= 0, f"{it!r} not in page"
        out.append((i, i + len(it)))
        pos = i + len(it)
    return out


def covered(a, b, gold):
    """Share of the gold span's characters inside [a, b)."""
    ga, gb = gold
    return max(0, min(b, gb) - max(a, ga)) / max(1, gb - ga)


class Tally:
    def __init__(self):
        self.n = {k: 0 for k in ("addr_gold", "addr_found", "addr_exact", "addr_pred", "addr_ok",
                                 "phone_gold", "phone_found", "phone_pred", "phone_ok")}

    def add(self, text, matches, addr_gold, phone_gold, show=False, name=""):
        addrs = [(m["start"], m["end"]) for m in matches if m["kind"] == "address"]
        phones = [(m["start"], m["end"]) for m in matches if m["kind"] == "phone"]
        n = self.n
        n["addr_gold"] += len(addr_gold)
        n["addr_pred"] += len(addrs)
        n["phone_gold"] += len(phone_gold)
        n["phone_pred"] += len(phones)
        found = [any(covered(a, b, g) >= 0.8 for a, b in addrs) for g in addr_gold]
        ok = [any(covered(a, b, g) >= 0.8 for g in addr_gold) for a, b in addrs]
        n["addr_found"] += sum(found)
        n["addr_ok"] += sum(ok)

        def stripped(a, b, punct=""):
            while a < b and text[a].isspace():
                a += 1
            while b > a and (text[b - 1].isspace() or text[b - 1] in punct):
                b -= 1
            return a, b
        exact = {stripped(a, b, ",.;") for a, b in addrs}
        n["addr_exact"] += sum(stripped(a, b, ",.;") in exact for a, b in addr_gold)
        pg = {stripped(a, b) for a, b in phone_gold}
        pp = [stripped(a, b) for a, b in phones]
        n["phone_found"] += sum(g in set(pp) for g in pg)
        n["phone_ok"] += sum(x in pg for x in pp)
        if show:
            bad = [text[a:b] for (a, b), f in zip(addr_gold, found) if not f] + \
                  [text[a:b] for (a, b), f in zip(addrs, ok) if not f] + \
                  [text[a:b] for a, b in pg if (a, b) not in set(pp)] + [text[a:b] for a, b in pp if (a, b) not in pg]
            print(f"  {name:20s} addresses {sum(found)}/{len(addr_gold)} found, {sum(ok)}/{len(addrs)} right; "
                  f"phones {sum(g in set(pp) for g in pg)}/{len(pg)} found, {sum(x in pg for x in pp)}/{len(pp)} right"
                  + (f"\n      wrong or missed: {bad}" if bad else ""))

    def report(self, label):
        n = self.n
        r = lambda a, b: f"{a / b:.3f}" if b else "n/a"  # noqa: E731
        print(f"{label}: addresses recall {r(n['addr_found'], n['addr_gold'])} precision {r(n['addr_ok'], n['addr_pred'])}"
              f" exact {r(n['addr_exact'], n['addr_gold'])}"
              f" | phones recall {r(n['phone_found'], n['phone_gold'])} precision {r(n['phone_ok'], n['phone_pred'])}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("model")
    ap.add_argument("--synthetic", type=int, default=0, help="also score this many held-out generated pages")
    ap.add_argument("--jobs", type=int, default=0, help="also score this many held-out generated job-posting pages")
    ap.add_argument("--pages", nargs="+", default=["tests/pages.jsonl", "tests/jobs.jsonl"],
                    help="hand-written page files (relative to the repo)")
    ap.add_argument("--no-finder", action="store_true", help="tag every window with the full model")
    ap.add_argument("--threshold", type=float, help="finder threshold (default: the library's)")
    ap.add_argument("--bench", type=int, default=0, help="also time a mostly-prose document of this many words")
    ap.add_argument("--context", type=int, help="finder context tokens (default: the library's)")
    args = ap.parse_args()
    p = Parser(args.model)
    kw = {"finder": False} if args.no_finder else {}
    if args.threshold is not None:
        kw["finder_threshold"] = args.threshold
    if args.context is not None:
        kw["finder_context"] = args.context
    print(f"finder: {'off' if args.no_finder or not p.has_finder else 'on'}")

    words = secs = 0
    for path in args.pages:
        t = Tally()
        print(f"hand-written pages ({path}):")
        for line in open(os.path.join(ROOT, path), encoding="utf-8"):
            page = json.loads(line)
            text = page["text"]
            t0 = time.perf_counter()
            ms = p.extract(text, **kw)
            secs += time.perf_counter() - t0
            words += len(text.split())
            t.add(text, ms, gold_spans(text, page["addresses"]), gold_spans(text, page["phones"]), show=True,
                  name=page["name"])
        t.report(f"hand-written pages ({os.path.basename(path)})")

    for n, p_jobs, label in ((args.synthetic, 0.0, "synthetic pages"), (args.jobs, 1.0, "synthetic job pages")):
        if not n:
            continue
        from pages import PageGenerator
        gen = PageGenerator("test", seed=99, p_jobs=p_jobs)
        ts = Tally()
        for _ in range(n):
            text, _, gold = gen.page()
            t0 = time.perf_counter()
            ms = p.extract(text, **kw)
            secs += time.perf_counter() - t0
            words += len(text.split())
            ts.add(text, ms, [(a, b) for a, b, k in gold if k == "address"], [(a, b) for a, b, k in gold if k == "phone"])
        ts.report(f"{label} (n={n})")
    print(f"extract speed: {secs / max(1, words) * 1e6:.1f} µs per word ({words} words)")

    if args.bench:
        # a long, mostly-prose document: the hand-written pages between paragraphs of held-out sentences
        import random
        from negatives import load_pools
        sents = load_pools()["test"].get("sentence:eng", [])
        rng = random.Random(3)
        pages = [json.loads(line) for line in open(os.path.join(ROOT, "tests", "pages.jsonl"), encoding="utf-8")]
        doc, words, addr_gold, phone_gold = "", 0, [], []
        while words < args.bench:
            para = " ".join(rng.choice(sents) for _ in range(rng.randrange(3, 9)))
            doc += ("\n\n" if doc else "") + para
            words += len(para.split())
            if rng.random() < 0.15:
                pg = rng.choice(pages)
                doc += "\n\n"
                off = len(doc)
                doc += pg["text"]
                words += len(pg["text"].split())
                addr_gold += [(a + off, b + off) for a, b in gold_spans(pg["text"], pg["addresses"])]
                phone_gold += [(a + off, b + off) for a, b in gold_spans(pg["text"], pg["phones"])]
        n = len(doc.split())
        for name, k in (("full", {"finder": False}), ("finder", kw)):
            best = 1e9
            for _ in range(3):
                t0 = time.perf_counter()
                ms = p.extract(doc, **k)
                best = min(best, time.perf_counter() - t0)
            tb = Tally()
            tb.add(doc, ms, addr_gold, phone_gold)
            tb.report(f"bench {name:6s} {n} words in {best * 1e3:.0f} ms ({best / n * 1e6:.2f} µs/word)")


if __name__ == "__main__":
    main()
