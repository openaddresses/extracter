"""Inference: turn an address string into labeled components."""

import json
import os
import re

from .encoding import Vocab
from .labels import LABELS, O, tag_is_begin, tag_label

EDGE = " ,;:\t\n-–—/|()."
MAX_LEN = 256


def decode(text, tags):
    """Per-character tags -> list of (label, start, end)."""
    spans = []
    cur = None
    for i, t in enumerate(tags):
        lab = tag_label(t)
        if lab is None:
            if cur is not None and not text[i].isspace():
                spans.append(cur)
                cur = None
            continue
        if cur is not None and (cur[0] != lab or tag_is_begin(t)):
            spans.append(cur)
            cur = None
        if cur is None:
            cur = [lab, i, i + 1]
        else:
            cur[2] = i + 1
    if cur is not None:
        spans.append(cur)
    out = []
    for lab, a, b in spans:
        while a < b and text[a] in EDGE and not (LABELS[lab] == "unit" and text[a] == "#"):
            a += 1
        while b > a and text[b - 1] in EDGE and not (text[b - 1] == "." and b - a > 2 and text[b - 2].isalpha()):
            b -= 1
        if b > a:
            out.append((LABELS[lab], a, b))
    return out


class AddressParser:
    def __init__(self, model_dir=None, device="cpu"):
        import torch

        from .model import Tagger

        model_dir = model_dir or os.environ.get("ADDRESSPARSER_MODEL") or os.path.join(os.path.dirname(__file__), "model")
        with open(os.path.join(model_dir, "vocab.json"), encoding="utf-8") as f:
            self.vocab = Vocab.from_json(f.read())
        ckpt = torch.load(os.path.join(model_dir, "model.pt"), map_location=device)
        self.model = Tagger(**ckpt["config"])
        self.model.load_state_dict(ckpt["state_dict"])
        self.model.eval().to(device)
        self.device = device
        self.torch = torch

    def tag(self, texts):
        torch = self.torch
        texts = [re.sub(r"[\r\n]+", ", ", t)[:MAX_LEN] for t in texts]
        enc = [self.vocab.encode(t) for t in texts]
        n = max((len(e[0]) for e in enc), default=0) or 1
        ids = torch.zeros(len(texts), n, dtype=torch.long)
        cases = torch.zeros(len(texts), n, dtype=torch.long)
        for i, (a, c) in enumerate(enc):
            ids[i, : len(a)] = torch.tensor(a, dtype=torch.long)
            cases[i, : len(c)] = torch.tensor(c, dtype=torch.long)
        with torch.no_grad():
            logits = self.model(ids.to(self.device), cases.to(self.device))
        tags = logits.argmax(-1).cpu().tolist()
        return texts, [t[: len(x)] for t, x in zip(tags, texts)]

    def parse_spans(self, texts):
        texts, tags = self.tag(texts)
        return [decode(t, g) for t, g in zip(texts, tags)]

    def parse(self, text):
        """Return a list of (label, value) pairs in input order."""
        (t,), (g,) = self.tag([text])
        return [(lab, t[a:b]) for lab, a, b in decode(t, g)]

    def parse_dict(self, text):
        out = {}
        for lab, v in self.parse(text):
            out[lab] = f"{out[lab]} {v}" if lab in out else v
        return out


__all__ = ["AddressParser", "decode", "O"]
