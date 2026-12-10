"""Sample the OpenAddresses global parquet into a country-balanced training table.

The global collection has no country column, so countries come from a
point-in-polygon join against Natural Earth admin-0 boundaries. Pass 1 takes a
uniform sample; pass 2 tops up countries that pass 1 left under their target
by sampling harder inside their bounding boxes.

Usage: uv run python training/sample_global.py
Writes data/oa_sample.parquet
"""

import argparse
import os

import duckdb

DATA = os.path.join(os.path.dirname(__file__), "..", "data")
TARGETS = {"US": 3_000_000, "CA": 600_000, "BR": 600_000, "FR": 600_000, "DE": 500_000, "JP": 500_000, "AU": 500_000}
DEFAULT_TARGET = 400_000
COLS = "hash, number, street, unit, city, district, region, postcode, oa_backfill"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--parquet", default=os.path.join(DATA, "global", "global.parquet"))
    ap.add_argument("--countries", default=os.path.join(DATA, "ne", "countries.geojson"))
    ap.add_argument("--rate", type=float, default=0.03)
    ap.add_argument("--out", default=os.path.join(DATA, "oa_sample.parquet"))
    ap.add_argument("--threads", type=int, default=12)
    args = ap.parse_args()

    con = duckdb.connect(os.path.join(DATA, "sample.duckdb"))
    con.execute(f"SET threads={args.threads}; INSTALL spatial; LOAD spatial;")
    con.execute(f"""
        CREATE OR REPLACE TABLE countries AS
        SELECT CASE WHEN ISO_A2_EH != '-99' THEN ISO_A2_EH ELSE ISO_A2 END AS cc, ST_SetCRS(geom, 'OGC:CRS84') AS geom
        FROM ST_Read('{args.countries}')
    """)
    con.execute("CREATE OR REPLACE TABLE cbox AS SELECT cc, ST_Extent(geom) AS box FROM countries")

    def assign(sel, table):
        con.execute(f"""
            CREATE OR REPLACE TABLE {table} AS
            SELECT p.* EXCLUDE (geometry), c.cc AS country
            FROM ({sel}) p JOIN countries c ON ST_Intersects(c.geom, p.geometry)
        """)

    print("pass 1: uniform sample", flush=True)
    assign(f"SELECT {COLS}, geometry FROM '{args.parquet}' USING SAMPLE {args.rate * 100}% (bernoulli)", "s1")
    counts = dict(con.execute("SELECT country, count(*) FROM s1 GROUP BY 1").fetchall())
    print(f"pass 1 rows: {sum(counts.values()):,} in {len(counts)} countries", flush=True)

    need = []
    for cc, n in counts.items():
        est_total = n / args.rate
        target = TARGETS.get(cc, DEFAULT_TARGET)
        if n < target:
            rate = min(1.0, target / est_total * 1.2)
            if rate > args.rate * 1.5:
                need.append((cc, rate))
    print(f"pass 2: topping up {len(need)} countries", flush=True)
    con.execute("CREATE OR REPLACE TABLE s2 AS SELECT * FROM s1 LIMIT 0")
    for cc, rate in need:
        x0, y0, x1, y1 = con.execute(
            "SELECT ST_XMin(box), ST_YMin(box), ST_XMax(box), ST_YMax(box) FROM cbox WHERE cc = ?", [cc]).fetchone()
        sel = (f"SELECT {COLS}, geometry FROM '{args.parquet}' "
               f"WHERE ST_X(geometry) BETWEEN {x0} AND {x1} AND ST_Y(geometry) BETWEEN {y0} AND {y1} "
               f"AND random() < {rate}")
        con.execute(f"""
            INSERT INTO s2
            SELECT p.* EXCLUDE (geometry), c.cc FROM ({sel}) p
            JOIN (SELECT * FROM countries WHERE cc = '{cc}') c ON ST_Intersects(c.geom, p.geometry)
        """)
        print(f"  {cc} rate {rate:.3f}", flush=True)

    targets_sql = " ".join(f"WHEN '{k}' THEN {v}" for k, v in TARGETS.items())
    con.execute(f"""
        COPY (
            SELECT * EXCLUDE (rn) FROM (
                SELECT *, row_number() OVER (PARTITION BY country ORDER BY hash) AS rn
                FROM (SELECT DISTINCT ON (hash) * FROM (SELECT * FROM s1 UNION ALL SELECT * FROM s2))
            ) WHERE rn <= CASE country {targets_sql} ELSE {DEFAULT_TARGET} END
        ) TO '{args.out}' (FORMAT parquet)
    """)
    for row in con.execute(f"SELECT country, count(*) n FROM '{args.out}' GROUP BY 1 ORDER BY 2 DESC").fetchall():
        print(*row)


if __name__ == "__main__":
    main()
