"""Single-query latency of the LLM parser (batch size 1, as a geocoder would call it).

Times each address end to end: prompt construction, prefill, greedy decoding
until end-of-turn, and parsing the output.

Usage: uv run --group llm python training/llm_latency.py MODEL [--adapter DIR] [--n 200]
"""

import argparse
import json
import os
import statistics
import sys
import time

sys.path.insert(0, os.path.dirname(__file__))

from llm_eval import parse_answer, prompt_ids  # noqa: E402

ROOT = os.path.join(os.path.dirname(__file__), "..")


def pct(xs, p):
    xs = sorted(xs)
    return xs[min(len(xs) - 1, int(p / 100 * len(xs)))]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("model")
    ap.add_argument("--adapter")
    ap.add_argument("--n", type=int, default=200)
    args = ap.parse_args()

    import mlx.core as mx
    from mlx_lm import load, stream_generate
    from mlx_lm.sample_utils import make_sampler

    t = time.perf_counter()
    model, tok = load(args.model, adapter_path=args.adapter)
    load_s = time.perf_counter() - t
    rows = [json.loads(line) for line in open(os.path.join(ROOT, "data", "llm", "eval.jsonl"), encoding="utf-8")]
    rows = rows[:: max(1, len(rows) // args.n)][: args.n]
    greedy = make_sampler(temp=0.0)

    def run(text):
        ids = prompt_ids(tok, text, False)
        out, n_tok, ttft = "", 0, None
        t0 = time.perf_counter()
        for r in stream_generate(model, tok, mx.array(ids), max_tokens=96, sampler=greedy):
            if ttft is None:
                ttft = time.perf_counter() - t0
            out += r.text
            n_tok += 1
        parse_answer(out)
        return time.perf_counter() - t0, ttft, n_tok, len(ids)

    for r in rows[:5]:  # warm up kernels
        run(r["text"])
    lat, ttfts, toks, ptoks = [], [], [], []
    for r in rows:
        dt, ttft, n, p = run(r["text"])
        lat.append(dt * 1000)
        ttfts.append(ttft * 1000)
        toks.append(n)
        ptoks.append(p)
    name = os.path.basename(args.model) + (" +lora" if args.adapter else "")
    print(f"{name}: load {load_s:.1f}s, n={len(rows)}")
    print(f"  latency ms   p50 {pct(lat, 50):6.1f}  p95 {pct(lat, 95):6.1f}  p99 {pct(lat, 99):6.1f}  mean {statistics.mean(lat):6.1f}")
    print(f"  first token  p50 {pct(ttfts, 50):6.1f} ms")
    print(f"  tokens       prompt {statistics.mean(ptoks):.0f}  output {statistics.mean(toks):.1f}  "
          f"=> {statistics.mean(lat) / statistics.mean(toks):.1f} ms/output token")
    print(f"  throughput   {1000 / statistics.mean(lat):.1f} addr/s sequential")


if __name__ == "__main__":
    main()
