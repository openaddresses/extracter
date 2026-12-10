#!/usr/bin/env bash
# Build the browser playground: compile the Rust parser to wasm with the model embedded
# (the artifact host serves .wasm but not .bin), so the page fetches one file.
# Usage: web/build.sh [checkpoints/tok-v3/model.bin]
set -euo pipefail
cd "$(dirname "$0")/.."
MODEL=${1:-checkpoints/tok-v3/model.bin}
# use rustup's toolchain (a Homebrew rustc has no wasm32 standard library)
TC=$(dirname "$(rustup which rustc)")
rustup target add wasm32-unknown-unknown >/dev/null
(cd rust && AP_MODEL="$PWD/../$MODEL" PATH="$TC:$PATH" RUSTC="$TC/rustc" \
  cargo build --release --target wasm32-unknown-unknown --lib --features embed-model)
cp rust/target/wasm32-unknown-unknown/release/addressparser.wasm web/
rm -f web/model.bin
ls -la web
