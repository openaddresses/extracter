#!/usr/bin/env bash
# Publish the playground to GitHub Pages: build web/dist/index.html and force-push it
# as the contents of the gh-pages branch (so the model and build outputs stay out of main).
# Usage: web/publish_pages.sh [checkpoints/finder-v5/model.bin [checkpoints/tok-v12/model.bin]]
set -euo pipefail
cd "$(dirname "$0")/.."
web/build.sh "$@"
REMOTE=$(git remote get-url origin)
SRC=$(git rev-parse --short HEAD)
TMP=$(mktemp -d)
trap 'rm -rf "$TMP"' EXIT
cp web/dist/* "$TMP/"
touch "$TMP/.nojekyll"
git -C "$TMP" init -q -b gh-pages
git -C "$TMP" add -A
git -C "$TMP" commit -q -m "Publish playground built from $SRC"
git -C "$TMP" push -q -f "$REMOTE" gh-pages
echo "pushed gh-pages ($SRC)"
