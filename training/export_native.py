"""Export a trained TokenTagger checkpoint to the native runtime's model.bin.

Layout: b"OAAP" | u32 version | u32 header_len | header JSON | padding to 16 |
tensor data. Each tensor's header entry gives dtype, shape and byte offset
(relative to the start of tensor data). The embedding table is stored as int8
with one f32 scale per row; everything else is f32, little-endian.

With --finder, the stage-1 finder (training/train_finder.py) is stored alongside as finder.*
tensors and a "finder" config entry.

Usage: uv run python training/export_native.py checkpoints/tok-v1 [--finder checkpoints/finder-v1] [--out model.bin]
"""

import argparse
import json
import os
import struct
import sys

import numpy as np
import torch

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))

from addressparser.labels import LABELS  # noqa: E402
from addressparser.tokens import MAX_NGRAMS, MAX_TOKEN_CHARS  # noqa: E402

VERSION = 1


def quantize_rows(w):
    scale = np.abs(w).max(axis=1) / 127.0
    scale[scale == 0] = 1.0
    q = np.clip(np.round(w / scale[:, None]), -127, 127).astype(np.int8)
    return q, scale.astype(np.float32)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("checkpoint_dir")
    ap.add_argument("--out")
    ap.add_argument("--finder", help="finder checkpoint dir to include")
    args = ap.parse_args()
    ckpt = torch.load(os.path.join(args.checkpoint_dir, "model.pt"), map_location="cpu")
    if ckpt.get("kind") != "token":
        sys.exit("only token-level checkpoints can be exported")
    cfg = ckpt["config"]
    if cfg.get("lstm"):
        sys.exit("LSTM token models are not supported by the native runtime yet")
    sd = {k: v.numpy().astype(np.float32) for k, v in ckpt["state_dict"].items()}

    tensors = {}
    q, scale = quantize_rows(sd["emb.weight"])
    tensors["emb.q"] = q
    tensors["emb.scale"] = scale
    tensors["emb_norm.w"], tensors["emb_norm.b"] = sd["norm0.weight"], sd["norm0.bias"]
    # all matrices are stored input-major ([in][out]) so the runtime can do contiguous axpy updates
    tensors["proj.w"], tensors["proj.b"] = np.ascontiguousarray(sd["proj.weight"].T), sd["proj.bias"]  # [dim, conv]
    for i in range(cfg["layers"]):
        # torch Conv1d weight is [out, in, k]; store as [k, in, out]
        tensors[f"conv{i}.w"] = np.ascontiguousarray(sd[f"convs.{i}.weight"].transpose(2, 1, 0))
        tensors[f"conv{i}.b"] = sd[f"convs.{i}.bias"]
        tensors[f"norm{i}.w"], tensors[f"norm{i}.b"] = sd[f"norms.{i}.weight"], sd[f"norms.{i}.bias"]
    tensors["out.w"], tensors["out.b"] = np.ascontiguousarray(sd["out.weight"].T), sd["out.bias"]  # [conv, tags]
    if "score_head.weight" in sd:  # [1, 2*conv] -> [2*conv]
        tensors["score.w"], tensors["score.b"] = sd["score_head.weight"].reshape(-1), sd["score_head.bias"].reshape(1)

    finder_cfg = None
    if args.finder:
        fk = torch.load(os.path.join(args.finder, "finder.pt"), map_location="cpu")
        fsd = {k: v.numpy().astype(np.float32) for k, v in fk["state_dict"].items()}
        fc = fk["config"]
        if fc["dim"] != cfg["dim"]:
            sys.exit("finder was trained on a different embedding size")
        tensors["finder.proj.w"], tensors["finder.proj.b"] = np.ascontiguousarray(fsd["proj.weight"].T), fsd["proj.bias"]
        for i in range(len(fc["dilations"])):
            tensors[f"finder.conv{i}.w"] = np.ascontiguousarray(fsd[f"convs.{i}.weight"].transpose(2, 1, 0))
            tensors[f"finder.conv{i}.b"] = fsd[f"convs.{i}.bias"]
            tensors[f"finder.norm{i}.w"], tensors[f"finder.norm{i}.b"] = fsd[f"norms.{i}.weight"], fsd[f"norms.{i}.bias"]
        tensors["finder.out.w"], tensors["finder.out.b"] = np.ascontiguousarray(fsd["out.weight"].T), fsd["out.bias"]
        finder_cfg = {"conv": fc["conv"], "dilations": fc["dilations"]}

    header = {
        "config": {
            "table_size": cfg["table_size"], "dim": cfg["dim"], "conv": cfg["conv"], "layers": cfg["layers"],
            "dilations": [(1, 2, 4, 8)[i % 4] for i in range(cfg["layers"])],
            "max_ngrams": MAX_NGRAMS, "max_token_chars": MAX_TOKEN_CHARS, "labels": list(LABELS[: (len(sd["out.bias"]) - 1) // 2]),
            **({"finder": finder_cfg} if finder_cfg else {}),
        },
        "tensors": {},
    }
    blobs, offset = [], 0
    for name, arr in tensors.items():
        arr = np.ascontiguousarray(arr)
        dtype = {np.dtype(np.float32): "f32", np.dtype(np.int8): "i8"}[arr.dtype]
        b = arr.astype("<f4").tobytes() if dtype == "f32" else arr.tobytes()
        header["tensors"][name] = {"dtype": dtype, "shape": list(arr.shape), "offset": offset}
        pad = (-len(b)) % 16
        blobs.append(b + b"\0" * pad)
        offset += len(b) + pad
    hj = json.dumps(header).encode()
    pre = b"OAAP" + struct.pack("<II", VERSION, len(hj)) + hj
    pre += b"\0" * ((-len(pre)) % 16)
    out = args.out or os.path.join(args.checkpoint_dir, "model.bin")
    with open(out, "wb") as f:
        f.write(pre)
        for b in blobs:
            f.write(b)
    print(f"wrote {out}: {os.path.getsize(out) / 1e6:.1f} MB")


if __name__ == "__main__":
    main()
