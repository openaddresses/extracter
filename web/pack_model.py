"""Shrink a model.bin for the browser playground so it fits inside one HTML page.

Re-quantizes the int8 embedding table to 4 bits per value (per-row scale), writes
the result as an ordinary model.bin (values -7..7, for checking accuracy natively),
and a packed form: that file with the embedding bytes packed two per byte, gzipped.
The page unpacks it back into the ordinary format before loading.

Usage: python web/pack_model.py checkpoints/tok-v3/model.bin web/model_q4.bin web/model_q4.pack.gz [bits=4]
"""

import gzip
import json
import struct
import sys

import numpy as np


def read(path):
    raw = open(path, "rb").read()
    assert raw[:4] == b"OAAP"
    _, hlen = struct.unpack("<II", raw[4:12])
    header = json.loads(raw[12:12 + hlen])
    base = 12 + hlen + (-(12 + hlen)) % 16
    return raw, header, base


def main():
    src, out_bin, out_pack = sys.argv[1:4]
    bits = int(sys.argv[4]) if len(sys.argv) > 4 else 4
    lim = 2 ** (bits - 1) - 1
    raw, header, base = read(src)
    t = header["tensors"]
    rows, dim = t["emb.q"]["shape"]
    qo, so = base + t["emb.q"]["offset"], base + t["emb.scale"]["offset"]
    q = np.frombuffer(raw, np.int8, rows * dim, qo).reshape(rows, dim).astype(np.float32)
    scale = np.frombuffer(raw, "<f4", rows, so)
    w = q * scale[:, None]
    m = np.abs(w).max(axis=1)
    s4 = np.where(m > 0, m / lim, 1.0).astype("<f4")
    q4 = np.clip(np.round(w / s4[:, None]), -lim, lim).astype(np.int8)
    buf = bytearray(raw)
    buf[qo:qo + rows * dim] = q4.tobytes()
    buf[so:so + rows * 4] = s4.tobytes()
    open(out_bin, "wb").write(buf)
    if bits == 4:  # nibbles (value + 8, 1..15), low nibble first
        u = (q4.reshape(-1) + 8).astype(np.uint8)
        packed = (u[0::2] | (u[1::2] << 4)).astype(np.uint8).tobytes()
    else:  # leave as bytes; gzip squeezes the unused high bits
        packed = q4.tobytes()
    meta = json.dumps({"q_offset": qo, "q_len": rows * dim, "total": len(buf), "nibbles": bits == 4}).encode()
    payload = struct.pack("<I", len(meta)) + meta + bytes(buf[:qo]) + packed + bytes(buf[qo + rows * dim:])
    open(out_pack, "wb").write(gzip.compress(payload, 9))
    print(f"{src}: {len(raw):,} B -> {bits}-bit, packed+gzip: {len(gzip.compress(payload, 9)):,} B")


if __name__ == "__main__":
    main()
