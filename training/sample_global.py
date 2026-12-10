"""Sample the OpenAddresses global parquet into a country-balanced training table.

The global collection has no country column. Instead of a per-point polygon
join, countries are rasterized once onto a 0.05 degree grid (Natural Earth
admin-0), and each point's country is a grid lookup on coordinates decoded
straight from the WKB buffers. Points within a few km of a border can land in
the neighbouring country, which is fine for training data.

Pass 1 reads only geometry, assigns countries and counts rows per country.
Pass 2 reads the text columns and samples each country at the rate that meets
its target.

Usage: uv run python training/sample_global.py
Writes data/oa_sample.parquet
"""

import argparse
import json
import multiprocessing as mp
import os
import time

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq

DATA = os.path.join(os.path.dirname(__file__), "..", "data")
TARGETS = {"US": 3_000_000, "CA": 600_000, "BR": 600_000, "FR": 600_000, "DE": 500_000, "JP": 500_000, "AU": 500_000}
DEFAULT_TARGET = 400_000
EXCLUDE = {"AQ"}  # points near the pole are bad coordinates
TEXT_COLS = ["hash", "number", "street", "unit", "city", "district", "region", "postcode", "oa_backfill"]
RES = 0.05


# --------------------------------------------------------------------------- country grid

def build_grid(countries_path, res=RES):
    import shapely
    from scipy import ndimage

    with open(countries_path, encoding="utf-8") as f:
        fc = json.load(f)
    codes = ["??"]
    nx, ny = int(360 / res), int(180 / res)
    grid = np.zeros((ny, nx), dtype=np.uint8)
    for feat in fc["features"]:
        p = feat["properties"]
        cc = p.get("ISO_A2_EH") if p.get("ISO_A2_EH") not in (None, "-99") else p.get("ISO_A2")
        if not cc or cc == "-99":
            continue
        geom = shapely.geometry.shape(feat["geometry"])
        shapely.prepare(geom)
        x0, y0, x1, y1 = geom.bounds
        i0, i1 = int((x0 + 180) / res), min(nx, int((x1 + 180) / res) + 1)
        j0, j1 = int((y0 + 90) / res), min(ny, int((y1 + 90) / res) + 1)
        xs = -180 + (np.arange(i0, i1) + 0.5) * res
        ys = -90 + (np.arange(j0, j1) + 0.5) * res
        X, Y = np.meshgrid(xs, ys)
        inside = shapely.contains_xy(geom, X, Y)
        if cc not in codes:
            codes.append(cc)
        sub = grid[j0:j1, i0:i1]
        sub[inside & (sub == 0)] = codes.index(cc)
    # fill sea cells near land from the nearest land cell (coastal addresses)
    land = grid > 0
    dist, (jj, ii) = ndimage.distance_transform_edt(~land, return_indices=True)
    near = (dist > 0) & (dist <= 0.3 / res)
    grid[near] = grid[jj[near], ii[near]]
    return grid, codes


def lonlat(geom_chunk):
    """Decode lon/lat arrays from a pyarrow BinaryArray of 21-byte WKB points."""
    offsets = np.frombuffer(geom_chunk.buffers()[1], dtype=np.int32)[geom_chunk.offset: geom_chunk.offset + len(geom_chunk) + 1]
    data = np.frombuffer(geom_chunk.buffers()[2], dtype=np.uint8)
    starts = offsets[:-1]
    ok = (np.diff(offsets) == 21)
    idx = starts[:, None] + 5 + np.arange(16)
    idx[~ok] = 0
    raw = data[idx].copy().view("<f8")
    x, y = raw[:, 0], raw[:, 1]
    x[~ok] = np.nan
    y[~ok] = np.nan
    return x, y


_g = {}


def _init(path, grid_path):
    _g["pf"] = pq.ParquetFile(path)
    _g["grid"] = np.load(grid_path)


def countries_for(rg):
    col = _g["pf"].read_row_group(rg, columns=["geometry"]).column("geometry")
    out = []
    for chunk in col.chunks:
        x, y = lonlat(chunk)
        grid = _g["grid"]
        ny, nx = grid.shape
        i = np.clip(((x + 180) / RES).astype(np.int64, copy=False), 0, nx - 1)
        j = np.clip(((y + 90) / RES).astype(np.int64, copy=False), 0, ny - 1)
        c = grid[j, i]
        c[~np.isfinite(x)] = 0
        out.append(c)
    return rg, np.concatenate(out) if out else np.zeros(0, np.uint8)


def sample_rg(job):
    rg, cc, rates, seed = job
    rng = np.random.default_rng(seed + rg)
    keep = rng.random(len(cc)) < rates[cc]
    if not keep.any():
        return None
    t = _g["pf"].read_row_group(rg, columns=TEXT_COLS).filter(pa.array(keep))
    return t.append_column("country_idx", pa.array(cc[keep]))


def oa_source_countries():
    """Countries OpenAddresses has address sources for. Points that land elsewhere
    come from sources with bad coordinates (e.g. projected data read as lon/lat)."""
    import requests
    try:
        data = requests.get("https://batch.openaddresses.io/api/data", timeout=60).json()
    except Exception as e:  # noqa: BLE001
        print(f"could not fetch OA source list ({e}); not filtering countries", flush=True)
        return None
    return {d["source"].split("/")[0].upper() for d in data if d.get("layer") == "addresses"}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--parquet", default=os.path.join(DATA, "global", "global.parquet"))
    ap.add_argument("--countries", default=os.path.join(DATA, "ne", "countries.geojson"))
    ap.add_argument("--out", default=os.path.join(DATA, "oa_sample.parquet"))
    ap.add_argument("--workers", type=int, default=12)
    ap.add_argument("--seed", type=int, default=1)
    args = ap.parse_args()

    grid_path = os.path.join(DATA, "ne", f"grid_{RES}.npy")
    codes_path = grid_path + ".codes.json"
    if not os.path.exists(grid_path):
        t = time.time()
        grid, codes = build_grid(args.countries)
        np.save(grid_path, grid)
        json.dump(codes, open(codes_path, "w"))
        print(f"grid built in {time.time() - t:.0f}s, {len(codes) - 1} countries", flush=True)
    codes = json.load(open(codes_path))

    n_rg = pq.ParquetFile(args.parquet).metadata.num_row_groups
    t = time.time()
    per_rg = [None] * n_rg
    with mp.Pool(args.workers, initializer=_init, initargs=(args.parquet, grid_path)) as pool:
        for k, (rg, c) in enumerate(pool.imap_unordered(countries_for, range(n_rg), chunksize=4)):
            per_rg[rg] = c
            if k % 1000 == 0:
                print(f"pass 1: {k}/{n_rg} row groups, {time.time() - t:.0f}s", flush=True)
        counts = np.bincount(np.concatenate(per_rg), minlength=len(codes))
        print(f"pass 1 done in {time.time() - t:.0f}s: {counts.sum():,} rows, unassigned {counts[0]:,}", flush=True)

        allowed = oa_source_countries()
        rates = np.zeros(len(codes))
        for i, cc in enumerate(codes):
            if allowed is not None and cc not in allowed:
                continue
            if i and counts[i] and cc not in EXCLUDE:
                rates[i] = min(1.0, TARGETS.get(cc, DEFAULT_TARGET) / counts[i])
        t = time.time()
        writer = None
        jobs = ((rg, per_rg[rg], rates, args.seed) for rg in range(n_rg))
        n = 0
        for k, tbl in enumerate(pool.imap_unordered(sample_rg, jobs, chunksize=4)):
            if tbl is None:
                continue
            ccs = np.array(codes)[tbl.column("country_idx").to_numpy()]
            tbl = tbl.drop_columns(["country_idx"]).append_column("country", pa.array(ccs))
            if writer is None:
                writer = pq.ParquetWriter(args.out, tbl.schema)
            writer.write_table(tbl)
            n += len(tbl)
            if k % 1000 == 0:
                print(f"pass 2: {k}/{n_rg} row groups, {n:,} rows, {time.time() - t:.0f}s", flush=True)
        writer.close()
    print(f"pass 2 done: {n:,} rows in {time.time() - t:.0f}s")
    order = np.argsort(-counts)
    print(", ".join(f"{codes[i]} {counts[i]:,}" for i in order if counts[i] and i))


if __name__ == "__main__":
    main()
