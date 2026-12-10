#!/usr/bin/env bash
# Build the browser playground: the Rust parser as a small wasm module, plus the model as
# base64 text chunks (the artifact host serves .wasm and .txt but not .bin, and refuses very
# large files), which the page fetches in parallel and decodes.
# Usage: web/build.sh [checkpoints/tok-v3/model.bin]
set -euo pipefail
cd "$(dirname "$0")/.."
MODEL=${1:-checkpoints/tok-v3/model.bin}
# use rustup's toolchain (a Homebrew rustc has no wasm32 standard library)
TC=$(dirname "$(rustup which rustc)")
rustup target add wasm32-unknown-unknown >/dev/null
(cd rust && PATH="$TC:$PATH" RUSTC="$TC/rustc" cargo build --release --target wasm32-unknown-unknown --lib)
cp rust/target/wasm32-unknown-unknown/release/addressparser.wasm web/
rm -f web/model-*.txt web/model.bin
python3 - "$MODEL" <<'PY'
import base64, json, sys
data = open(sys.argv[1], "rb").read()
step = 3 * 1024 * 1024  # bytes per chunk before base64
names = []
for i in range(0, len(data), step):
    name = f"model-{i // step:02d}.txt"
    open(f"web/{name}", "w").write(base64.b64encode(data[i:i + step]).decode())
    names.append(name)
json.dump({"bytes": len(data), "chunks": names}, open("web/model.json", "w"))
print(f"{len(names)} chunks, {len(data):,} bytes")
PY
ls -la web
