#!/usr/bin/env bash
# Build the browser playground: the Rust parser (wasm) and the model as base64 strings in .js
# files. The artifact host blocks fetch() of a page's own files, but loads them as scripts.
# Usage: web/build.sh [checkpoints/tok-v3/model.bin]
set -euo pipefail
cd "$(dirname "$0")/.."
MODEL=${1:-checkpoints/tok-v3/model.bin}
# use rustup's toolchain (a Homebrew rustc has no wasm32 standard library)
TC=$(dirname "$(rustup which rustc)")
rustup target add wasm32-unknown-unknown >/dev/null
(cd rust && PATH="$TC:$PATH" RUSTC="$TC/rustc" cargo build --release --target wasm32-unknown-unknown --lib)
cp rust/target/wasm32-unknown-unknown/release/addressparser.wasm web/
rm -f web/model-*.txt web/model-*.js web/model.json web/model.bin web/parser.js
python3 - "$MODEL" <<'PY'
import base64, json, sys
# each file sets one global: the page loads them with <script> tags (its own files can't be fetch()ed)
data = open(sys.argv[1], "rb").read()
step = 3 * 1024 * 1024  # bytes per chunk before base64
n = (len(data) + step - 1) // step
for i in range(n):
    b64 = base64.b64encode(data[i * step:(i + 1) * step]).decode()
    open(f"web/model-{i:02d}.js", "w").write(f"(self.AP_MODEL=self.AP_MODEL||[])[{i}]={json.dumps(b64)};\n")
wasm = base64.b64encode(open("web/addressparser.wasm", "rb").read()).decode()
open("web/parser.js", "w").write(
    f"self.AP_WASM={json.dumps(wasm)};\nself.AP_MODEL_INFO={json.dumps({'bytes': len(data), 'chunks': n})};\n")
print(f"{n} chunks, {len(data):,} bytes")
PY
rm web/addressparser.wasm
ls -la web
