"""Check normalize: the shared cases in tests/normalize.jsonl against the Python reference and the
native runtime, then a round trip on real streets. Each street is re-abbreviated at random with the
same dictionaries training uses (render.toggle_abbreviations) and normalized with its country's
languages; it should come back as the original street normalized.

Usage: uv run python training/check_normalize.py [--data data/dataset-v6] [--n 20000]
"""

import argparse
import json
import os
import random
import sys

sys.path[:0] = [os.path.dirname(__file__), os.path.join(os.path.dirname(__file__), "..", "src")]
import addressparser_native  # noqa: E402

import render  # noqa: E402
from addressparser.normalize import expand, langs_for_country  # noqa: E402
from evaluate import spans_from_tags  # noqa: E402
from train import load_split  # noqa: E402

ROOT = os.path.join(os.path.dirname(__file__), "..")


def native(label, text, lang=None, country=None):
    return addressparser_native.normalize([(label, text)], lang=lang, country=country)[0][2]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default=None)
    ap.add_argument("--n", type=int, default=20000)
    args = ap.parse_args()
    bad = 0
    for line in open(os.path.join(ROOT, "tests", "normalize.jsonl"), encoding="utf-8"):
        c = json.loads(line)
        lang, country = c.get("lang"), c.get("country")
        langs = [lang] if lang else (langs_for_country(country) if country else None)
        py = expand(c["text"], c["label"], langs) if c["label"] in ("street", "unit") else c["text"]
        nat = native(c["label"], c["text"], lang, country)
        for name, got in (("python", py), ("native", nat)):
            if got != c["want"]:
                bad += 1
                print(f"FAIL {name} {c['text']!r}: got {got!r}, want {c['want']!r}")
    print(f"shared cases: {'all pass' if not bad else f'{bad} failures'}")

    rows = load_split("atp_real_test", data=args.data)
    rng = random.Random(5)
    n = ok = mismatch = 0
    shown = 0
    for text, tags, cc in zip(rows["text"], rows["tags"], rows["country"]):
        langs = langs_for_country(cc) or None
        for label, value in spans_from_tags(text, tags):
            if label != "street" or n >= args.n:
                continue
            want = expand(value, label, langs)
            abbreviated = render.toggle_abbreviations(value, langs or ["en"], rng, 0.8)
            got = expand(abbreviated, label, langs)
            n += 1
            ok += got == want
            mismatch += expand(abbreviated, label, langs) != native(label, abbreviated, country=cc)
            if got != want and shown < 12:
                shown += 1
                print(f"  [{cc}] {value!r} -> {abbreviated!r} -> {got!r} (want {want!r})")
    print(f"round trip on {n} real streets: {ok / max(n, 1):.3f} back to the same expanded street; "
          f"python and native differ on {mismatch}")


if __name__ == "__main__":
    main()
