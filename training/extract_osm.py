"""Sample OpenStreetMap addresses for countries OpenAddresses covers thinly.

For each Geofabrik extract: download it, keep only objects with
addr:housenumber or addr:full plus place nodes (osmium tags-filter), export to
GeoJSON lines, assign each address a country with the same 0.05° grid as the
OA sample, fill a missing city/district from the nearest OSM place node, and
reservoir-sample up to --per-country rows per country. The big .pbf is deleted
after filtering unless --keep-pbf.

Writes data/osm_sample.parquet with the OA sample's columns (number, street,
unit, city, district, region, postcode, oa_backfill, country) plus name.
`oa_backfill` lists fields filled from place nodes, as OA does for its own.

Needs osmium-tool (brew install osmium-tool).

Usage: uv run --group train python training/extract_osm.py [--only TR,BG] [--per-country 400000]
"""

import argparse
import json
import os
import random
import re
import subprocess
import sys
import time

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq

DATA = os.path.join(os.path.dirname(__file__), "..", "data")
OSM = os.path.join(DATA, "osm")
GEOFABRIK = "https://download.geofabrik.de/{}-latest.osm.pbf"

# Geofabrik region -> countries we keep from it (OA has < 100k rows for these)
EXTRACTS = {
    "europe/great-britain": {"GB"},
    "europe/ireland-and-northern-ireland": {"IE", "GB"},
    "europe/turkey": {"TR"},
    "europe/hungary": {"HU"},
    "europe/romania": {"RO"},
    "europe/bulgaria": {"BG"},
    "europe/greece": {"GR"},
    "europe/ukraine": {"UA"},
    "asia/china": {"CN"},
    "asia/india": {"IN"},
    "asia/vietnam": {"VN"},
    "asia/philippines": {"PH"},
    "asia/malaysia-singapore-brunei": {"MY", "SG", "BN"},
    "asia/indonesia": {"ID"},
    "asia/iran": {"IR"},
    "africa/morocco": {"MA"},
}
PLACE_CITY = {"city", "town", "village", "hamlet"}
PLACE_DISTRICT = {"suburb", "quarter", "neighbourhood", "borough"}
MAX_PLACE_KM = {"city": 15, "town": 8, "village": 4, "hamlet": 2}
REGION_KEYS = ("addr:state", "addr:province", "addr:region")
DISTRICT_KEYS = ("addr:suburb", "addr:district", "addr:quarter", "addr:neighbourhood", "addr:subdistrict")
COUNTY_IS_REGION = {"RO", "HU", "IE", "GB"}  # județ / megye / county are the region-level unit here


def download(region, path):
    if os.path.exists(path):
        return
    url = GEOFABRIK.format(region)
    tmp = path + ".part"
    t = time.time()
    # curl resumes the .part file (-C -) and retries dropped connections
    for attempt in range(20):
        r = subprocess.run(["curl", "-sSfL", "-C", "-", "--retry", "5", "--retry-all-errors", "--speed-time", "60",
                            "--speed-limit", "10000", "-A", "addressparser-research", "-o", tmp, url])
        if r.returncode == 0:
            break
        print(f"  curl exit {r.returncode}, resuming ({attempt + 1})", flush=True)
        time.sleep(10)
    else:
        raise RuntimeError(f"download failed: {url}")
    os.rename(tmp, path)
    print(f"  downloaded {os.path.getsize(path) / 1e6:.0f} MB in {time.time() - t:.0f}s", flush=True)


def filter_export(pbf, out_geojsonl):
    filtered = pbf.replace(".osm.pbf", ".addr.osm.pbf")
    subprocess.run(["osmium", "tags-filter", pbf, "nwr/addr:housenumber", "nwr/addr:full",
                    "n/place=" + ",".join(sorted(PLACE_CITY | PLACE_DISTRICT)),
                    "-o", filtered, "--overwrite", "--progress" if sys.stderr.isatty() else "--no-progress"],
                   check=True)
    subprocess.run(["osmium", "export", filtered, "-f", "geojsonseq", "-x", "print_record_separator=false",
                    "--geometry-types=point,polygon", "-o", out_geojsonl, "--overwrite"], check=True)
    os.remove(filtered)


def rep_point(geom):
    c = geom["coordinates"]
    while isinstance(c[0], list):
        c = c[0]
    return c[0], c[1]


def clean(v):
    if not v:
        return ""
    v = re.sub(r"\s+", " ", v).strip()
    return "" if len(v) > 80 else v


class PlaceIndex:
    """Nearest place node by kind, in an equirectangular projection (fine at these distances)."""

    def __init__(self, places):
        from scipy.spatial import cKDTree
        self.trees = {}
        for kinds in (PLACE_CITY, PLACE_DISTRICT):
            pts = [(x, y, n, k) for x, y, n, k in places if k in kinds]
            if pts:
                xy = np.array([(x, y) for x, y, _, _ in pts])
                lat0 = np.radians(xy[:, 1].mean())
                self.trees[frozenset(kinds)] = (cKDTree(np.c_[xy[:, 0] * np.cos(lat0), xy[:, 1]] * 111.0),
                                                [(n, k) for _, _, n, k in pts], lat0)

    def nearest(self, x, y, kinds, k=4):
        entry = self.trees.get(frozenset(kinds))
        if not entry:
            return ""
        tree, meta, lat0 = entry
        dist, idx = tree.query([x * np.cos(lat0) * 111.0, y * 111.0], k=min(k, len(meta)))
        for d, i in zip(np.atleast_1d(dist), np.atleast_1d(idx)):
            name, kind = meta[i]
            if d <= MAX_PLACE_KM.get(kind, 2):
                return name
        return ""


def row_from_tags(t, cc):
    number = clean(t.get("addr:housenumber"))
    street = clean(t.get("addr:street")) or clean(t.get("addr:place"))
    # skip lists ("12;14") and Plus Codes ("7WW3+HMX"), which some mappers put in addr:housenumber
    if not (number and street) or ";" in number or "+" in number or len(number) > 12:
        return None
    district = next((clean(t[k]) for k in DISTRICT_KEYS if t.get(k)), "")
    region = next((clean(t[k]) for k in REGION_KEYS if t.get(k)), "")
    county = clean(t.get("addr:county"))
    if county:
        if cc in COUNTY_IS_REGION and not region:
            region = county
        elif not district:
            district = county
    city = clean(t.get("addr:city")) or clean(t.get("addr:town")) or clean(t.get("addr:village"))
    if not city and t.get("addr:place") and t.get("addr:street"):
        city = clean(t["addr:place"])
    return {"number": number, "street": street, "unit": clean(t.get("addr:unit") or t.get("addr:flats")),
            "city": city, "district": district, "region": region, "postcode": clean(t.get("addr:postcode")),
            "name": clean(t.get("name")) if t.get("shop") or t.get("amenity") or t.get("office") or t.get("tourism") else "",
            "oa_backfill": [], "country": cc}


def process(geojsonl, keep, grid, codes, res, reservoirs, seen, per_country, rng):
    places = []
    with open(geojsonl, encoding="utf-8") as f:
        for line in f:
            if '"place"' not in line:
                continue
            feat = json.loads(line)
            t = feat["properties"]
            if t.get("place") in PLACE_CITY | PLACE_DISTRICT and t.get("name") and "addr:housenumber" not in t:
                x, y = rep_point(feat["geometry"])
                places.append((x, y, t["name"], t["place"]))
    index = PlaceIndex(places)
    n_in = n_kept = n_filled = 0
    with open(geojsonl, encoding="utf-8") as f:
        for line in f:
            if "addr:housenumber" not in line:
                continue
            feat = json.loads(line)
            n_in += 1
            x, y = rep_point(feat["geometry"])
            i, j = int((x + 180) / res), int((y + 90) / res)
            if not (0 <= j < grid.shape[0] and 0 <= i < grid.shape[1]):
                continue
            cc = codes[grid[j, i]]
            if cc not in keep:
                continue
            row = row_from_tags(feat["properties"], cc)
            if row is None:
                continue
            seen[cc] = seen.get(cc, 0) + 1
            r = reservoirs.setdefault(cc, [])
            if len(r) < per_country:
                slot = len(r)
                r.append(None)
            else:
                slot = rng.randrange(seen[cc])
                if slot >= per_country:
                    continue
            # fill only rows that are kept (the place lookup is the slow part)
            if not row["city"]:
                row["city"] = index.nearest(x, y, PLACE_CITY)
                if row["city"]:
                    row["oa_backfill"].append("city")
                    n_filled += 1
            if not row["district"] and rng.random() < 0.5:
                d = index.nearest(x, y, PLACE_DISTRICT)
                if d and d != row["city"]:
                    row["district"] = d
                    row["oa_backfill"].append("district")
            r[slot] = row
            n_kept += 1
    print(f"  {len(places):,} places, {n_in:,} address objects, {n_kept:,} offered to sample, "
          f"{n_filled:,} cities filled", flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--only", help="comma-separated country codes")
    ap.add_argument("--per-country", type=int, default=400_000)
    ap.add_argument("--out", default=os.path.join(DATA, "osm_sample.parquet"))
    ap.add_argument("--keep-pbf", action="store_true")
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    os.makedirs(OSM, exist_ok=True)
    res = 0.05
    grid = np.load(os.path.join(DATA, "ne", f"grid_{res}.npy"))
    codes = json.load(open(os.path.join(DATA, "ne", f"grid_{res}.npy.codes.json")))
    only = set(args.only.upper().split(",")) if args.only else None
    rng = random.Random(args.seed)
    reservoirs, seen = {}, {}
    for region, keep in EXTRACTS.items():
        keep = keep & only if only else keep
        if not keep:
            continue
        name = region.split("/")[-1]
        print(f"{region} -> {sorted(keep)}", flush=True)
        pbf = os.path.join(OSM, f"{name}.osm.pbf")
        geojsonl = os.path.join(OSM, f"{name}.addr.geojsonl")
        if not os.path.exists(geojsonl):
            download(region, pbf)
            filter_export(pbf, geojsonl)
            if not args.keep_pbf:
                os.remove(pbf)
        process(geojsonl, keep, grid, codes, res, reservoirs, seen, args.per_country, rng)
        print("  so far:", {c: len(r) for c, r in sorted(reservoirs.items())}, flush=True)

    rows = [r for c in sorted(reservoirs) for r in reservoirs[c] if r is not None]
    rng.shuffle(rows)
    cols = ["number", "street", "unit", "city", "district", "region", "postcode", "name", "oa_backfill", "country"]
    table = pa.table({c: [r[c] for r in rows] for c in cols})
    pq.write_table(table, args.out)
    print(f"wrote {args.out}: {len(rows):,} rows; available per country: {seen}")


if __name__ == "__main__":
    main()
