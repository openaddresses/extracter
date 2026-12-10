"""Pull structured addresses and venue names out of an All the Places run archive.

Writes data/atp/atp.jsonl.gz with one row per kept feature:
  {"spider", "country", "name", "number", "street", "unit", "city", "district",
   "region", "postcode", "full", "street_address"}
Up to --per-spider features are sampled from each spider.

Usage: uv run python training/extract_atp.py data/atp/output.zip
"""

import argparse
import concurrent.futures as cf
import gzip
import json
import os
import random
import zipfile

MAP = {
    "number": "addr:housenumber",
    "street": "addr:street",
    "unit": "addr:unit",
    "city": "addr:city",
    "district": "addr:suburb",
    "region": "addr:state",
    "postcode": "addr:postcode",
    "full": "addr:full",
    "street_address": "addr:street_address",
}


def process(path, member, per_spider, seed):
    with zipfile.ZipFile(path) as z:
        try:
            data = json.loads(z.read(member))
        except ValueError:
            return []
    feats = data.get("features") or []
    rng = random.Random(f"{seed}:{member}")
    rng.shuffle(feats)
    out = []
    for f in feats:
        p = f.get("properties") or {}
        cc = (p.get("addr:country") or "").strip().upper()
        if len(cc) != 2:
            continue
        row = {"spider": p.get("@spider", ""), "country": cc}
        name = p.get("name") or p.get("brand") or ""
        branch = p.get("branch") or ""
        row["name"] = f"{name} {branch}".strip() if branch and branch not in name and rng.random() < 0.3 else name
        for k, src in MAP.items():
            v = p.get(src)
            row[k] = str(v).strip() if v is not None else ""
        if not (row["street"] or row["street_address"] or row["full"]):
            continue
        out.append(row)
        if len(out) >= per_spider:
            break
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("zip")
    ap.add_argument("--out", default=os.path.join(os.path.dirname(__file__), "..", "data", "atp", "atp.jsonl.gz"))
    ap.add_argument("--per-spider", type=int, default=3000)
    ap.add_argument("--workers", type=int, default=10)
    ap.add_argument("--seed", type=int, default=1)
    args = ap.parse_args()
    with zipfile.ZipFile(args.zip) as z:
        members = [i.filename for i in z.infolist() if i.filename.endswith(".geojson") and i.file_size > 200]
    n = 0
    with gzip.open(args.out, "wt", encoding="utf-8") as fo, cf.ProcessPoolExecutor(args.workers) as ex:
        futs = [ex.submit(process, args.zip, m, args.per_spider, args.seed) for m in members]
        for i, fut in enumerate(cf.as_completed(futs)):
            for row in fut.result():
                fo.write(json.dumps(row, ensure_ascii=False) + "\n")
                n += 1
            if i % 500 == 0:
                print(f"{i}/{len(members)} spiders, {n} rows", flush=True)
    print(f"done: {n} rows")


if __name__ == "__main__":
    main()
