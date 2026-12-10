#!/usr/bin/env bash
# Publish the playground to GitHub Pages: build web/dist/index.html and force-push it
# as the only file on the gh-pages branch (so the generated 12 MB page stays out of main).
# Usage: web/publish_pages.sh [checkpoints/tok-v3/model.bin]
set -euo pipefail
cd "$(dirname "$0")/.."
web/build.sh "$@"
REMOTE=$(git remote get-url origin)
SRC=$(git rev-parse --short HEAD)
TMP=$(mktemp -d)
trap 'rm -rf "$TMP"' EXIT
cp web/dist/index.html "$TMP/"
touch "$TMP/.nojekyll"
git -C "$TMP" init -q -b gh-pages
git -C "$TMP" add -A
git -C "$TMP" commit -q -m "Publish playground built from $SRC"
git -C "$TMP" push -q -f "$REMOTE" gh-pages
echo "pushed gh-pages ($SRC)"
