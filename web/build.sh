#!/usr/bin/env bash
# Build the browser playground as one self-contained page, web/dist/index.html: the Rust
# parser compiled to wasm and a 4-bit copy of the model are embedded as base64 (the
# artifact host serves the page but not files it fetches or loads by script tag).
# Usage: web/build.sh [checkpoints/tok-v3/model.bin]
set -euo pipefail
cd "$(dirname "$0")/.."
MODEL=${1:-checkpoints/tok-v3/model.bin}
# use rustup's toolchain (a Homebrew rustc has no wasm32 standard library)
TC=$(dirname "$(rustup which rustc)")
rustup target add wasm32-unknown-unknown >/dev/null
(cd rust && PATH="$TC:$PATH" RUSTC="$TC/rustc" cargo build --release --target wasm32-unknown-unknown --lib)
mkdir -p web/dist
python3 web/pack_model.py "$MODEL" web/dist/model_q4.bin web/dist/model.pack.gz 4
python3 - <<'PY'
import base64
page = open("web/index.html", encoding="utf-8").read()
wasm = base64.b64encode(open("rust/target/wasm32-unknown-unknown/release/addressparser.wasm", "rb").read()).decode()
model = base64.b64encode(open("web/dist/model.pack.gz", "rb").read()).decode()
page = page.replace("@@WASM@@", wasm).replace("@@MODEL@@", model)
open("web/dist/index.html", "w", encoding="utf-8").write(page)
print(f"web/dist/index.html: {len(page.encode()) / 2**20:.2f} MiB")
PY
