"""Stream every OpenAddresses address source and keep a reservoir sample of rows.

Each source's latest output is streamed (never stored whole); a uniform random
sample of its rows is written to data/oa/<source>.jsonl.gz. The sample size per
source comes from a per-country budget split in proportion to source size, so
countries with one huge source (NL, PT) still get plenty of rows and the US's
2000+ county sources don't swamp everything.

Usage: uv run python training/fetch_oa.py [--workers 16] [--country-budget 400000]
"""

import argparse
import concurrent.futures as cf
import gzip
import io
import json
import os
import random
import sys
import zlib
from collections import defaultdict

import requests

API = "https://batch.openaddresses.io/api/data"
DATA_URL = "https://v2.openaddresses.io/batch-prod/job/{job}/source.geojson.gz"
FIELDS = ("number", "street", "unit", "city", "district", "region", "postcode")
OUT = os.path.join(os.path.dirname(__file__), "..", "data", "oa")

# Countries that deserve more than the default budget because of how much
# address-format variety they hold.
BUDGET_OVERRIDES = {"us": 2_000_000, "ca": 600_000, "br": 600_000, "fr": 600_000}


def plan(sources, country_budget, min_per_source):
    by_country = defaultdict(list)
    for s in sources:
        by_country[s["source"].split("/")[0]].append(s)
    jobs = []
    for cc, srcs in by_country.items():
        budget = BUDGET_OVERRIDES.get(cc, country_budget)
        total = sum(max(s["size"] or 1, 1) for s in srcs)
        for s in srcs:
            k = max(min_per_source, int(budget * max(s["size"] or 1, 1) / total))
            jobs.append((s, k))
    return jobs


def iter_lines(resp):
    d = zlib.decompressobj(16 + zlib.MAX_WBITS)
    buf = b""
    for chunk in resp.iter_content(1 << 20):
        buf += d.decompress(chunk)
        *lines, buf = buf.split(b"\n")
        yield from lines
    buf += d.flush()
    if buf:
        yield from buf.split(b"\n")


def sample_source(src, k, seed):
    name = src["source"] + "/" + src["name"]
    out = os.path.join(OUT, name.replace("/", "__") + ".jsonl.gz")
    if os.path.exists(out):
        return name, -1, "cached"
    rng = random.Random(f"{seed}:{name}")
    reservoir, n = [], 0
    try:
        with requests.get(DATA_URL.format(job=src["job"]), stream=True, timeout=120) as r:
            r.raise_for_status()
            for line in iter_lines(r):
                if not line.strip():
                    continue
                n += 1
                if len(reservoir) < k:
                    reservoir.append(line)
                else:
                    j = rng.randrange(n)
                    if j < k:
                        reservoir[j] = line
    except Exception as e:  # noqa: BLE001 - report and move on
        return name, 0, f"error: {e}"
    rows = []
    for line in reservoir:
        try:
            p = json.loads(line)["properties"]
        except (ValueError, KeyError):
            continue
        row = {f: (p.get(f) or "").strip() for f in FIELDS}
        if row["street"] or row["number"]:
            rows.append(row)
    tmp = out + ".tmp"
    with gzip.open(tmp, "wt", encoding="utf-8") as f:
        for row in rows:
            f.write(json.dumps({"source": src["source"], **row}, ensure_ascii=False) + "\n")
    os.replace(tmp, out)
    return name, len(rows), f"of {n}"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--workers", type=int, default=16)
    ap.add_argument("--country-budget", type=int, default=400_000)
    ap.add_argument("--min-per-source", type=int, default=1500)
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--only", help="only sources whose path starts with this")
    args = ap.parse_args()
    os.makedirs(OUT, exist_ok=True)

    sources = [s for s in requests.get(API, timeout=60).json() if s["layer"] == "addresses" and s.get("job")]
    if args.only:
        sources = [s for s in sources if s["source"].startswith(args.only)]
    jobs = plan(sources, args.country_budget, args.min_per_source)
    jobs.sort(key=lambda j: -(j[0]["size"] or 0))  # big ones first so the tail is short
    print(f"{len(jobs)} sources, target {sum(k for _, k in jobs):,} rows", flush=True)

    done = 0
    with cf.ThreadPoolExecutor(args.workers) as ex:
        futs = [ex.submit(sample_source, s, k, args.seed) for s, k in jobs]
        for fut in cf.as_completed(futs):
            name, n, msg = fut.result()
            done += 1
            print(f"[{done}/{len(jobs)}] {name}: {n} {msg}", flush=True)


if __name__ == "__main__":
    sys.exit(main())
