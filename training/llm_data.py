"""Build chat-format fine-tuning data for an LLM address parser (mlx-lm LoRA).

Each example: user = the address, assistant = one "label: value" line per
component, in input order. Writes data/llm/{train,valid}.jsonl, plus
data/llm/eval.jsonl (held-out places, real ATP strings and the gold set) with
the expected components for scoring.

Usage: uv run python training/llm_data.py [--train 12000]
"""

import argparse
import json
import os
import random
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))
sys.path.insert(0, os.path.dirname(__file__))

from evaluate import spans_from_tags  # noqa: E402
from train import load_split, load_stratified  # noqa: E402

ROOT = os.path.join(os.path.dirname(__file__), "..")
OUT = os.path.join(ROOT, "data", "llm")


def answer(pairs):
    return "\n".join(f"{lab}: {val}" for lab, val in pairs)


def chat(text, pairs):
    return {"messages": [{"role": "user", "content": text}, {"role": "assistant", "content": answer(pairs)}]}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--train", type=int, default=12000)
    ap.add_argument("--eval-per-country", type=int, default=5)
    ap.add_argument("--eval-real", type=int, default=300)
    args = ap.parse_args()
    os.makedirs(OUT, exist_ok=True)
    rng = random.Random(0)

    train = load_split("train")
    idx = rng.sample(range(len(train["text"])), args.train)
    real = load_split("atp_real_train")
    ex = [(train["text"][i], train["tags"][i]) for i in idx]
    ex += [(real["text"][i], real["tags"][i]) for i in rng.sample(range(len(real["text"])), min(2000, len(real["text"])))]
    rng.shuffle(ex)
    n_val = 200
    for name, part in (("valid", ex[:n_val]), ("train", ex[n_val:])):
        with open(os.path.join(OUT, f"{name}.jsonl"), "w", encoding="utf-8") as f:
            for text, tags in part:
                f.write(json.dumps(chat(text, spans_from_tags(text, tags)), ensure_ascii=False) + "\n")

    with open(os.path.join(OUT, "eval.jsonl"), "w", encoding="utf-8") as f:
        test = load_stratified("test", args.eval_per_country, seed=1)
        for text, tags, cc in zip(test["text"], test["tags"], test["country"]):
            f.write(json.dumps({"set": "test", "country": cc, "text": text,
                                "expect": spans_from_tags(text, tags)}, ensure_ascii=False) + "\n")
        rt = load_split("atp_real_test")
        for i in rng.sample(range(len(rt["text"])), min(args.eval_real, len(rt["text"]))):
            f.write(json.dumps({"set": "atp_real_test", "country": rt["country"][i], "text": rt["text"][i],
                                "expect": spans_from_tags(rt["text"][i], rt["tags"][i])}, ensure_ascii=False) + "\n")
        for line in open(os.path.join(ROOT, "tests", "gold.jsonl"), encoding="utf-8"):
            g = json.loads(line)
            f.write(json.dumps({"set": "gold", "country": "", "text": g["text"],
                                "expect": list(g["expect"].items())}, ensure_ascii=False) + "\n")
    print("wrote", OUT)


if __name__ == "__main__":
    main()
