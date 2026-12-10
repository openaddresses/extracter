#!/usr/bin/env bash
# Stream Geofabrik extracts through osmium, keeping only address objects and
# place nodes, without storing the full .pbf. Runs a few regions in parallel
# (each Geofabrik connection is slow on its own). Output:
# data/osm/<name>.addr.geojsonl, which training/extract_osm.py then samples.
#
# Usage: training/fetch_osm.sh [region ...]   (default: every region in extract_osm.py)
#        JOBS=3 to change parallelism.
set -euo pipefail
cd "$(dirname "$0")/.."
OUT=data/osm
mkdir -p "$OUT"
JOBS=${JOBS:-3}
PLACES=$(uv run python -c "import sys; sys.path.insert(0, 'training'); from extract_osm import PLACE_CITY, PLACE_DISTRICT; print(','.join(sorted(PLACE_CITY | PLACE_DISTRICT)))")
if [ $# -eq 0 ]; then
  set -- $(uv run python -c "import sys; sys.path.insert(0, 'training'); from extract_osm import EXTRACTS; print(*EXTRACTS)")
fi

# Single pass over a .pbf on stdin: copy node locations into ways, then keep
# address objects (-R: no second pass for referenced nodes, the ways carry
# their own locations) and place nodes. Relations lose their geometry; few
# addresses are tagged on relations.
filter() {
  osmium add-locations-to-ways - -F pbf -f pbf -o - --no-progress |
    osmium tags-filter - -F pbf -R nwr/addr:housenumber nwr/addr:full "n/place=$PLACES" \
      -o "$filt" -f pbf,locations_on_ways=true --overwrite --no-progress
}

fetch() {
  region=$1; name=${region##*/}
  final="$OUT/$name.addr.geojsonl"
  [ -s "$final" ] && { echo "$name: have it"; return 0; }
  url="https://download.geofabrik.de/$region-latest.osm.pbf"
  filt="$OUT/$name.addr.osm.pbf"
  start=$SECONDS
  for attempt in 1 2 3; do
    if [ -f "$OUT/$name.osm.pbf.part" ]; then
      # finish a partial download from an earlier run, then filter the file
      curl -sSfL -C - --retry 5 --retry-all-errors -A addressparser-research -o "$OUT/$name.osm.pbf.part" "$url" &&
        filter < "$OUT/$name.osm.pbf.part" && rm "$OUT/$name.osm.pbf.part" && break
    else
      curl -sSfL --retry 5 -A addressparser-research "$url" | filter && break
    fi
    echo "$name: attempt $attempt failed, retrying"; sleep 10
  done
  osmium export "$filt" -i none -f geojsonseq -x print_record_separator=false --geometry-types=point,polygon \
    -o "$final.tmp" --overwrite --no-progress
  mv "$final.tmp" "$final"; rm -f "$filt"
  echo "$name: $(du -h "$final" | cut -f1) in $((SECONDS - start))s"
}
export -f fetch filter; export OUT PLACES
printf '%s\n' "$@" | xargs -P "$JOBS" -I{} bash -c 'fetch {}'
