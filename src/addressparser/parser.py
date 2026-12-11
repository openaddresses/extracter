"""Inference: turn an address string into labeled components."""

import json
import os
import re

from .encoding import Vocab
from .labels import LABELS, O, tag_is_begin, tag_label

EDGE = " ,;:\t\n-–—/|()."
MAX_LEN = 256


def _extend_phone_back(text, a, b, floor):
    """Take in up to two digit groups (1-4 digits) directly before a phone number joined by the
    separator it already uses: the model sometimes starts "617.555.0150" at "555" in running text.
    Mirrors extend_phone_back in rust/src/lib.rs."""
    for _ in range(2):
        if a < 2 or text[a - 1] not in ".-" or text[a - 1] not in text[a:b]:
            break
        s = a - 1
        while s > floor and a - 1 - s < 4 and text[s - 1].isascii() and text[s - 1].isdigit():
            s -= 1
        if a - 1 == s or (s > 0 and (text[s - 1].isalnum() or (text[s - 1] in ".-," and text[s - 1] != text[a - 1]))):
            break
        a = s
    return a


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
        name = LABELS[lab]
        while a < b and text[a] in EDGE and not (name == "unit" and text[a] == "#") and not (name == "phone" and text[a] == "("):
            a += 1
        while b > a and text[b - 1] in EDGE and not (text[b - 1] == "." and b - a > 2 and text[b - 2].isalpha()) \
                and not (name == "phone" and text[b - 1] == ")" and "(" in text[a:b]):
            b -= 1
        if b <= a:
            continue
        # pieces of one phone number ("555-123-4567") split by a single space, dash or dot;
        # " - " and the like usually separate two numbers
        if out and name == "phone" and out[-1][0] == "phone" and a == out[-1][2] + 1 and text[out[-1][2]] in " -.":
            out[-1] = ("phone", out[-1][1], b)
            continue
        out.append((name, a, b))
    for k, (name, a, b) in enumerate(out):
        if name == "phone":
            out[k] = (name, _extend_phone_back(text, a, b, out[k - 1][2] if k else 0), b)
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


__all__ = ["AddressParser", "TokenParser", "decode", "O"]


class TokenParser:
    """Reference (PyTorch) inference for token-level checkpoints. The native
    runtime in rust/ is the fast path; this one exists to check parity."""

    def __init__(self, model_dir, device="cpu", dequantize=False):
        import torch

        from .model import TokenTagger

        ckpt = torch.load(os.path.join(model_dir, "model.pt"), map_location=device)
        self.model = TokenTagger(**ckpt["config"])
        self.model.load_state_dict(ckpt["state_dict"])
        if dequantize:  # mimic the native runtime's int8 embedding table
            w = self.model.emb.weight.data
            scale = w.abs().amax(1, keepdim=True) / 127.0
            scale[scale == 0] = 1.0
            self.model.emb.weight.data = (w / scale).round().clamp(-127, 127) * scale
        self.model.eval().to(device)
        self.table = ckpt["config"]["table_size"]
        self.device = device
        self.torch = torch

    def parse_spans(self, texts):
        from .tokens import char_tags_from_tokens, token_features, tokenize
        torch = self.torch
        out = []
        for text in texts:
            text = re.sub(r"[\r\n]+", ", ", text)[:MAX_LEN]
            toks = tokenize(text)
            if not toks:
                out.append([])
                continue
            feats = token_features(text, toks, self.table)
            F = max(len(f) for f in feats)
            x = torch.full((1, len(toks), F), self.table, dtype=torch.long)
            for j, f in enumerate(feats):
                x[0, j, : len(f)] = torch.tensor(f)
            with torch.no_grad():
                tags = self.model(x.to(self.device), torch.ones(1, len(toks), dtype=torch.bool, device=self.device))
            tags = tags.argmax(-1)[0].tolist()
            out.append(decode(text, char_tags_from_tokens(text, toks, tags)))
        return out
