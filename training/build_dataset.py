"""Build tagged training/eval shards from the OA sample and All the Places rows.

Each output row is (text, tags, country, source) where `tags` is a string the
same length as `text`: '.' for outside, and for label i the character
chr(ord('a') + i) (inside) or its upper case (first character of a span).

Splits:
  train / test       OA + ATP structured rows, rendered. Test holds out whole
                     places (hash of country+city/postcode), not just rows.
  atp_real_train /   real `addr:full` strings from ATP aligned to their
  atp_real_test      structured fields, split by spider.

Usage: uv run python training/build_dataset.py
"""

import argparse
import collections
import gzip
import hashlib
import json
import multiprocessing as mp
import os
import random
import re
import sys

import pyarrow as pa
import pyarrow.parquet as pq

sys.path.insert(0, os.path.dirname(__file__))
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))

from addressparser.labels import LABEL_ID  # noqa: E402
from negatives import Negatives, load_pools  # noqa: E402
from render import Renderer, clean_value  # noqa: E402

P_PURE_NEGATIVE = 0.06   # extra all-outside example per rendered training row
P_EMBED = 0.08           # chance a training address is wrapped in non-address text
P_SCORE_TEST = 0.05      # chance a test address also feeds the score_test split

DATA = os.path.join(os.path.dirname(__file__), "..", "data")
FIELDS = ("number", "street", "unit", "city", "district", "region", "postcode")
TO_LABEL = {"number": "house_number", "street": "street", "unit": "unit", "city": "city",
            "district": "district", "region": "region", "postcode": "postcode"}


def bucket(*parts, n=1000):
    h = hashlib.blake2b("\x1f".join(parts).encode(), digest_size=8).digest()
    return int.from_bytes(h, "little") % n


def tags_for(text, spans):
    tags = ["."] * len(text)
    for a, b, label in spans:
        c = chr(ord("a") + LABEL_ID[label])
        tags[a:b] = [c] * (b - a)
        tags[a] = c.upper()
    return "".join(tags)


# --------------------------------------------------------------------------- ATP

def load_atp(path):
    names = collections.defaultdict(set)
    rows = []
    with gzip.open(path, "rt", encoding="utf-8") as f:
        for line in f:
            r = json.loads(line)
            n = clean_value(r.get("name"))
            if n and len(n) < 50 and not re.search(r"[|<>{}\[\]]|https?:", n) and len(names[r["country"]]) < 20000:
                names[r["country"]].add(n)
            rows.append(r)
    return {k: sorted(v) for k, v in names.items()}, rows


def align_full(full, fields):
    """Label a real formatted address by locating each structured value in it.

    Returns spans or None when any value is missing/ambiguous or text is left
    unexplained."""
    full = clean_value(full)
    low = full.lower()
    taken = [False] * len(full)
    spans = []
    for label, v in sorted(fields.items(), key=lambda kv: -len(kv[1])):
        v = clean_value(v)
        if not v:
            continue
        hits = []
        for m in re.finditer(re.escape(v.lower()), low):
            a, b = m.span()
            if (a > 0 and low[a - 1].isalnum()) or (b < len(low) and low[b].isalnum()):
                continue
            if not any(taken[a:b]):
                hits.append((a, b))
        if len(hits) != 1:
            return None, None
        a, b = hits[0]
        taken[a:b] = [True] * (b - a)
        spans.append((a, b, label))
    leftover = sum(1 for c, t in zip(full, taken) if not t and c.isalnum())
    if leftover > 0 or not spans:
        return None, None
    return full, sorted(spans)


# the rest must start with a word containing a letter, so "276 7th Avenue" splits but "12 34" doesn't
LEADING_NUMBER = re.compile(r"^(\d+[A-Za-z]?(?:[-/]\w{1,4})?)\s+(\d*[^\W\d_].*)$")
TRAILING_UNIT = re.compile(
    r"^(.+?)[\s,]+((?:#|(?:ste|suite|unit|apt|apartment|fl|floor|bldg|building|rm|room|shop|lot|space|spc)\b\.?)\s*[\w-]{1,6})$",
    re.I)
TRAILING_NUMBER = re.compile(r"^(\D.+?)\s+(\d+[A-Za-z]?(?:[-/]\w{1,4})?)$")
NUMBER_FIRST = {"US", "CA", "GB", "IE", "AU", "NZ", "ZA", "IN", "FR", "LU", "SG", "MY", "PH", "TH", "IL", "SA", "AE"}


def normalize_atp(r):
    """ATP spiders often put the whole street address into addr:street (or only
    fill addr:street_address). Split out the house number so labels match what
    the string actually says. Returns None when the street can't be trusted."""
    r = dict(r)
    street = clean_value(r.get("street")) or ("" if r.get("number") else clean_value(r.get("street_address")))
    if street and not r.get("unit"):
        m = TRAILING_UNIT.match(street)
        if m:
            street, r["unit"] = m.group(1).rstrip(" ,"), m.group(2)
    if not street or "," in street or len(street) > 60:
        r["street"] = ""
        return r
    if not r.get("number"):
        m = LEADING_NUMBER.match(street)
        if m:
            r["number"], street = m.group(1), m.group(2)
        elif r["country"] not in NUMBER_FIRST:
            m = TRAILING_NUMBER.match(street)
            if m:
                street, r["number"] = m.group(1), m.group(2)
    elif street.startswith(r["number"] + " ") or street.endswith(" " + r["number"]):
        street = street.replace(r["number"], "", 1).strip()
    r["street"] = street
    return r


def atp_examples(rows, renderer, rng, oa_countries, per_spider_real=300, extra_passes=3):
    real_count = collections.Counter()
    for r in rows:
        cc = r["country"]
        r = normalize_atp(r)
        fields = {TO_LABEL[k]: r.get(k, "") for k in FIELDS if r.get(k)}
        split = "test" if bucket("spider", r["spider"]) < 500 else "train"
        if r.get("full") and fields:
            f2 = dict(fields)
            if r.get("country") and r["country"].lower() in r["full"].lower().split():
                f2["country"] = r["country"]
            text, spans = align_full(r["full"], f2)
            if text and real_count[r["spider"]] < per_spider_real:
                real_count[r["spider"]] += 1
                yield f"atp_real_{split}", text, spans, cc, "atp:" + r["spider"]
        if r.get("street") and split == "train":
            # countries OA doesn't cover only have ATP, so render those rows more often
            for _ in range(1 if cc in oa_countries else extra_passes):
                rec = {k: r.get(k, "") for k in FIELDS}
                rec["house_number"] = rec.pop("number")
                rec["country"] = cc
                if rng.random() < 0.6:
                    rec["name"] = r.get("name", "")
                out = renderer.render(rec)
                if out:
                    yield "train", out[0], out[1], cc, "atp:" + r["spider"]


# --------------------------------------------------------------------------- OA

_worker = {}


def _init(names, seed, pools):
    _worker["r"] = Renderer(names_by_country=names, seed=seed + os.getpid())
    _worker["neg"] = Negatives(pools, "train", seed=seed + os.getpid())
    _worker["neg_test"] = Negatives(pools, "test", seed=seed + 7 * os.getpid())


def render_batch(batch):
    r = _worker["r"]
    out = []
    for row in batch:
        cc = row["country"]
        place = row.get("city") or (row.get("postcode") or "")[:3] or row.get("street") or ""
        split = "test" if bucket(cc, place.lower()) < 30 else "train"
        rec = {"country": cc, "house_number": row["number"], "street": row["street"], "unit": row["unit"],
               "city": row["city"], "district": row["district"], "region": row["region"], "postcode": row["postcode"],
               "name": row.get("name") or ""}
        backfill = row.get("oa_backfill") or []
        if "district" in backfill and cc in ("US", "CA") and r.rng.random() < 0.95:
            rec["district"] = ""
        res = r.render(rec)
        if not res:
            continue
        src = row.get("source", "oa")
        rng = r.rng
        if split == "train":
            if rng.random() < P_EMBED:
                res = _worker["neg"].embed(*res)
                src += "+context"
            out.append((split, res[0], tags_for(*res), cc, src))
            if rng.random() < P_PURE_NEGATIVE:
                t, sp = _worker["neg"].pure()
                out.append(("train", t, tags_for(t, sp), cc, "negative"))
        else:
            out.append((split, res[0], tags_for(*res), cc, src))
            if rng.random() < P_SCORE_TEST:
                neg = _worker["neg_test"]
                out.append(("score_test", res[0], tags_for(*res), cc, src))
                et, es = neg.embed(*res)
                out.append(("score_test", et, tags_for(et, es), cc, src + "+context"))
                t, sp = neg.pure()
                out.append(("score_test", t, tags_for(t, sp), cc, "negative"))
    return out


class ShardWriter:
    """Writes rows to `n_shards` parquet files, each row to a random shard, so
    every shard is a uniform mix (the inputs arrive clustered by country)."""

    def __init__(self, outdir, split, n_shards, seed=0, flush_rows=50_000):
        self.dir = os.path.join(outdir, split)
        os.makedirs(self.dir, exist_ok=True)
        self.rng = random.Random(f"{seed}:{split}")
        self.n_shards = n_shards
        self.bufs = [{"text": [], "tags": [], "country": [], "source": []} for _ in range(n_shards)]
        self.writers = [None] * n_shards
        self.flush_rows = flush_rows
        self.n = 0

    def add(self, text, tags, cc, source):
        assert len(text) == len(tags)
        k = self.rng.randrange(self.n_shards)
        buf = self.bufs[k]
        for key, v in zip(buf, (text, tags, cc, source)):
            buf[key].append(v)
        self.n += 1
        if len(buf["text"]) >= self.flush_rows:
            self._flush(k)

    def _flush(self, k):
        buf = self.bufs[k]
        if not buf["text"]:
            return
        table = pa.table(buf)
        if self.writers[k] is None:
            self.writers[k] = pq.ParquetWriter(os.path.join(self.dir, f"{k:04d}.parquet"), table.schema)
        self.writers[k].write_table(table)
        self.bufs[k] = {key: [] for key in buf}

    def flush(self):
        for k in range(self.n_shards):
            self._flush(k)
            if self.writers[k] is not None:
                self.writers[k].close()
                self.writers[k] = None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--oa", default=os.path.join(DATA, "oa_sample.parquet"))
    ap.add_argument("--osm", default=os.path.join(DATA, "osm_sample.parquet"),
                    help="OSM rows for countries OA covers thinly (training/extract_osm.py); skipped if missing")
    ap.add_argument("--atp", default=os.path.join(DATA, "atp", "atp.jsonl.gz"))
    ap.add_argument("--out", default=os.path.join(DATA, "dataset"))
    ap.add_argument("--workers", type=int, default=12)
    ap.add_argument("--seed", type=int, default=7)
    ap.add_argument("--passes", type=int, default=1, help="render each OA row this many times")
    args = ap.parse_args()

    names, atp_rows = load_atp(args.atp)
    print(f"ATP: {len(atp_rows):,} rows, names for {len(names)} countries", flush=True)
    shard_counts = {"train": 48, "test": 4, "atp_real_train": 1, "atp_real_test": 1, "score_test": 1}
    writers = {s: ShardWriter(args.out, s, n, args.seed) for s, n in shard_counts.items()}

    rng = random.Random(args.seed)
    renderer = Renderer(names_by_country=names, seed=args.seed)
    oa_countries = set(pq.read_table(args.oa, columns=["country"]).column("country").unique().to_pylist())
    inputs = [(args.oa, "oa")]
    if os.path.exists(args.osm):
        inputs.append((args.osm, "osm"))
        oa_countries |= set(pq.read_table(args.osm, columns=["country"]).column("country").unique().to_pylist())
    for split, text, spans, cc, src in atp_examples(atp_rows, renderer, rng, oa_countries):
        writers[split].add(text, tags_for(text, spans), cc, src)
    print({s: w.n for s, w in writers.items()}, flush=True)

    cols = ["number", "street", "unit", "city", "district", "region", "postcode", "oa_backfill", "country"]

    def batches():
        for path, source in inputs:
            pf = pq.ParquetFile(path)
            use = cols + (["name"] if "name" in pf.schema_arrow.names else [])
            for _ in range(args.passes):
                for b in pf.iter_batches(batch_size=5000, columns=use):
                    rows = b.to_pylist()
                    for r in rows:
                        r["source"] = source
                    yield rows

    pools = load_pools()
    print("negative pools:", {sp: {k: len(v) for k, v in d.items()} for sp, d in pools.items()}, flush=True)
    with mp.Pool(args.workers, initializer=_init, initargs=(names, args.seed, pools)) as pool:
        for i, out in enumerate(pool.imap_unordered(render_batch, batches(), chunksize=2)):
            for split, text, tags, cc, src in out:
                writers[split].add(text, tags, cc, src)
            if i % 200 == 0:
                print({s: w.n for s, w in writers.items()}, flush=True)
    for w in writers.values():
        w.flush()
    print("done", {s: w.n for s, w in writers.items()})


if __name__ == "__main__":
    main()
