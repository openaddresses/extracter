"""Collect text that is NOT an address, for teaching the parser to say so.

Sources:
  atp      phone numbers, opening hours, websites and emails from an All the Places run:
           the non-address text that sits next to addresses on real store pages
  tatoeba  everyday sentences in ~30 languages (CC BY 2.0 FR, https://tatoeba.org)

Writes data/negatives/{atp,tatoeba}.jsonl.gz rows {"kind", "text", "lang_or_cc"}.
Synthetic junk (prices, order numbers, random strings, ...) is generated at build time
by training/negatives.py.

Usage: uv run python training/extract_negatives.py data/atp/output.zip
"""

import argparse
import bz2
import collections
import concurrent.futures as cf
import gzip
import json
import os
import random
import urllib.request
import zipfile

DATA = os.path.join(os.path.dirname(__file__), "..", "data", "negatives")
ATP_FIELDS = {"phone": "phone", "contact:phone": "phone", "fax": "phone", "opening_hours": "hours",
              "website": "url", "contact:website": "url", "email": "email", "contact:email": "email"}
TATOEBA = "https://downloads.tatoeba.org/exports/per_language/{0}/{0}_sentences.tsv.bz2"
TATOEBA_LANGS = ["eng", "deu", "fra", "spa", "ita", "por", "nld", "rus", "ukr", "pol", "ces", "tur", "jpn",
                 "cmn", "kor", "ara", "heb", "ell", "hun", "ron", "bul", "vie", "ind", "hin", "tha", "swe",
                 "fin", "dan", "nob", "pes", "srp", "hrv", "slk", "lit", "tgl", "zsm"]


def atp_member(path, member, per_spider, seed):
    with zipfile.ZipFile(path) as z:
        try:
            data = json.loads(z.read(member))
        except ValueError:
            return []
    rng = random.Random(f"{seed}:{member}")
    feats = data.get("features") or []
    rng.shuffle(feats)
    out, seen = [], set()
    for f in feats:
        p = f.get("properties") or {}
        cc = (p.get("addr:country") or "").strip().upper()
        for src, kind in ATP_FIELDS.items():
            v = p.get(src)
            if not isinstance(v, str):
                continue
            v = " ".join(v.split())
            if 3 <= len(v) <= 120 and (kind, v) not in seen:
                seen.add((kind, v))
                out.append({"kind": kind, "text": v, "lang_or_cc": cc})
        if len(out) >= per_spider:
            break
    return out


def extract_atp(zip_path, per_spider, workers, seed):
    with zipfile.ZipFile(zip_path) as z:
        members = [i.filename for i in z.infolist() if i.filename.endswith(".geojson") and i.file_size > 200]
    counts = collections.Counter()
    with gzip.open(os.path.join(DATA, "atp.jsonl.gz"), "wt", encoding="utf-8") as fo, \
            cf.ProcessPoolExecutor(workers) as ex:
        futs = [ex.submit(atp_member, zip_path, m, per_spider, seed) for m in members]
        for i, fut in enumerate(cf.as_completed(futs)):
            for row in fut.result():
                fo.write(json.dumps(row, ensure_ascii=False) + "\n")
                counts[row["kind"]] += 1
            if i % 1000 == 0:
                print(f"atp {i}/{len(members)} spiders {dict(counts)}", flush=True)
    print("atp", dict(counts))


def extract_tatoeba(per_lang, seed):
    rng = random.Random(seed)
    n = 0
    with gzip.open(os.path.join(DATA, "tatoeba.jsonl.gz"), "wt", encoding="utf-8") as fo:
        for lang in TATOEBA_LANGS:
            try:
                req = urllib.request.Request(TATOEBA.format(lang), headers={"User-Agent": "addressparser-research"})
                with urllib.request.urlopen(req, timeout=120) as r:
                    lines = bz2.decompress(r.read()).decode("utf-8", "replace").splitlines()
            except Exception as e:  # a missing language is fine
                print(f"tatoeba {lang}: {e}")
                continue
            sents = [ln.split("\t", 2)[2] for ln in lines if ln.count("\t") >= 2]
            sents = [s for s in sents if 2 <= len(s) <= 150]
            for s in rng.sample(sents, min(per_lang, len(sents))):
                fo.write(json.dumps({"kind": "sentence", "text": s, "lang_or_cc": lang}, ensure_ascii=False) + "\n")
                n += 1
            print(f"tatoeba {lang}: {min(per_lang, len(sents))} of {len(sents)}", flush=True)
    print("tatoeba", n)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("zip")
    ap.add_argument("--per-spider", type=int, default=200)
    ap.add_argument("--per-lang", type=int, default=15000)
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--seed", type=int, default=3)
    args = ap.parse_args()
    os.makedirs(DATA, exist_ok=True)
    extract_tatoeba(args.per_lang, args.seed)
    extract_atp(args.zip, args.per_spider, args.workers, args.seed)


if __name__ == "__main__":
    main()
