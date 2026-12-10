"""Evaluate an (optionally LoRA-adapted) LLM on data/llm/eval.jsonl.

Usage:
  uv run --group llm python training/llm_eval.py mlx-community/Qwen3.5-0.8B-bf16 --adapter checkpoints/llm-qwen
  uv run --group llm python training/llm_eval.py mlx-community/Qwen3.5-0.8B-bf16 --zero-shot
"""

import argparse
import collections
import json
import os
import sys
import time

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))
sys.path.insert(0, os.path.dirname(__file__))

from addressparser.labels import LABELS  # noqa: E402
from evaluate import Scorer  # noqa: E402

ROOT = os.path.join(os.path.dirname(__file__), "..")
MARK = "⁣MARK⁣"
ZERO_SHOT = (
    "Split the address into components. Output one 'label: value' line per component, in the order they "
    "appear, copying text exactly. Labels: " + ", ".join(LABELS) + ".\n\n"
    "Example: 350 5th Ave Suite 3400 New York NY 10118\n"
    "house_number: 350\nstreet: 5th Ave\nunit: Suite 3400\ncity: New York\nregion: NY\npostcode: 10118\n\n"
    "Example: Saarbrückener Str. 230, 38116 Braunschweig\n"
    "street: Saarbrückener Str.\nhouse_number: 230\npostcode: 38116\ncity: Braunschweig\n\n"
    "Address: "
)


def prompt_ids(tokenizer, text, zero_shot):
    user = (ZERO_SHOT + text) if zero_shot else text
    msgs = [{"role": "user", "content": user}, {"role": "assistant", "content": MARK}]
    full = tokenizer.apply_chat_template(msgs, tokenize=False)
    prefix = full[: full.index(MARK)]
    return tokenizer.encode(prefix, add_special_tokens=False)


def parse_answer(s):
    out = []
    for line in s.strip().splitlines():
        if ":" not in line:
            continue
        lab, _, val = line.partition(":")
        lab, val = lab.strip(), val.strip()
        if lab in LABELS and val:
            out.append((lab, val))
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("model")
    ap.add_argument("--adapter")
    ap.add_argument("--zero-shot", action="store_true")
    ap.add_argument("--batch", type=int, default=32)
    ap.add_argument("--limit", type=int)
    ap.add_argument("--show-errors", type=int, default=0)
    args = ap.parse_args()

    from mlx_lm import batch_generate, load

    t = time.perf_counter()
    model, tok = load(args.model, adapter_path=args.adapter)
    print(f"load {time.perf_counter() - t:.1f}s")
    rows = [json.loads(line) for line in open(os.path.join(ROOT, "data", "llm", "eval.jsonl"), encoding="utf-8")]
    if args.limit:
        rows = rows[: args.limit]
    prompts = [prompt_ids(tok, r["text"], args.zero_shot) for r in rows]
    outs = []
    t = time.perf_counter()
    for i in range(0, len(prompts), args.batch):
        res = batch_generate(model, tok, prompts[i: i + args.batch], max_tokens=96)
        outs.extend(res.texts)
    dt = time.perf_counter() - t

    scorers = collections.defaultdict(Scorer)
    shown = 0
    for r, o in zip(rows, outs):
        pred = parse_answer(o.split("<|im_end|>")[0])
        gold = [tuple(x) for x in r["expect"]]
        if not scorers[r["set"]].add(pred, gold, r["country"] or None) and shown < args.show_errors:
            shown += 1
            print(f"   x {r['text']!r}\n       got  {pred}\n       want {gold}")
    name = os.path.basename(args.model) + (" +lora" if args.adapter else " zero-shot" if args.zero_shot else "")
    for split, s in scorers.items():
        s.report(f"{name} {split}", per_country=(split == "test"))
    print(f"\n{len(rows)} addresses in {dt:.1f}s = {len(rows) / dt:.1f} addr/s (batch {args.batch}, GPU)")


if __name__ == "__main__":
    main()
