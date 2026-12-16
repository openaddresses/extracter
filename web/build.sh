#!/usr/bin/env bash
# Build the browser playground into web/dist: index.html, the JavaScript library
# (bindings/js/addressparser.mjs), the Rust parser compiled to addressparser.wasm, and model.bin.
# Usage: web/build.sh [checkpoints/finder-v5/model.bin [checkpoints/tok-v12/model.bin]]
#        (the second model, if given, is published as model-autocomplete.bin)
#        web/build.sh --wasm-only   (just compile the wasm into bindings/js)
set -euo pipefail
cd "$(dirname "$0")/.."
# use rustup's toolchain (a Homebrew rustc has no wasm32 standard library)
TC=$(dirname "$(rustup which rustc)")
rustup target add wasm32-unknown-unknown >/dev/null
(cd rust && PATH="$TC:$PATH" RUSTC="$TC/rustc" cargo build --release --target wasm32-unknown-unknown --lib)
cp rust/target/wasm32-unknown-unknown/release/addressparser.wasm bindings/js/
[ "${1:-}" = "--wasm-only" ] && exit 0
MODEL=${1:-checkpoints/finder-v5/model.bin}
rm -rf web/dist && mkdir -p web/dist
cp web/index.html bindings/js/addressparser.mjs bindings/js/addressparser.wasm web/dist/
cp "$MODEL" web/dist/model.bin
[ -n "${2:-}" ] && cp "$2" web/dist/model-autocomplete.bin
ls -la web/dist
