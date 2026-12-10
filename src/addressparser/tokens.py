"""Tokenizer and hashed token features for the fast token-level tagger.

This is the reference implementation; the native runtime must match it
exactly. Rules:

  * whitespace separates tokens and is never part of one
  * Han / kana characters are one token each (those scripts don't use spaces)
  * other letters, marks and digits form runs, split where letters meet digits
  * any other character (punctuation, symbols) is a token on its own

Each token's features are strings hashed with 64-bit FNV-1a over UTF-8 and
reduced modulo the table size. Features: the folded token, boundary-marked
character n-grams (2-4), a word shape, whitespace before/after, first/last
position, the neighbouring tokens ("p:", "n:") and the bigrams they form with
this token ("pb:", "nb:"), which give CJK single-character tokens context.
"""

import unicodedata

from .encoding import fold

FNV_OFFSET = 0xCBF29CE484222325
FNV_PRIME = 0x100000001B3
MASK64 = (1 << 64) - 1
MAX_NGRAMS = 24
MAX_TOKEN_CHARS = 20  # longer tokens are truncated for features only


def fnv1a(s: str) -> int:
    h = FNV_OFFSET
    for b in s.encode("utf-8"):
        h = ((h ^ b) * FNV_PRIME) & MASK64
    return h


def is_ideo(ch: str) -> bool:
    cp = ord(ch)
    return (0x4E00 <= cp <= 0x9FFF or 0x3400 <= cp <= 0x4DBF or 0x20000 <= cp <= 0x2FFFF
            or 0xF900 <= cp <= 0xFAFF or 0x3040 <= cp <= 0x30FF or 0x31F0 <= cp <= 0x31FF
            or 0xFF66 <= cp <= 0xFF9F)


def char_class(ch: str) -> str:
    """'s' space, 'i' ideographic, 'd' digit, 'l' letter/mark, 'p' other."""
    if ch.isspace():
        return "s"
    if is_ideo(ch):
        return "i"
    cat = unicodedata.category(ch)
    if cat == "Nd":
        return "d"
    if cat[0] in "LMN":
        return "l"
    return "p"


def tokenize(text: str) -> list[tuple[int, int]]:
    """Return token (start, end) character offsets."""
    toks = []
    start = None
    prev = None
    for i, ch in enumerate(text):
        c = char_class(ch)
        if start is not None and (c != prev or c in "ip"):
            toks.append((start, i))
            start = None
        if c == "s":
            prev = c
            continue
        if start is None:
            start = i
        prev = c
    if start is not None:
        toks.append((start, len(text)))
    return toks


def shape(tok: str) -> str:
    out = []
    for ch in tok[:MAX_TOKEN_CHARS]:
        cat = unicodedata.category(ch)
        if cat == "Nd":
            s = "d"
        elif cat == "Lu" or cat == "Lt":
            s = "X"
        elif cat == "Ll":
            s = "x"
        elif cat[0] in "LM":
            s = "o"
        else:
            s = ch
        if len(out) >= 3 and out[-1] == s and out[-2] == s and out[-3] == s:
            continue
        out.append(s)
    return "".join(out)


def token_features(text: str, toks: list[tuple[int, int]], table_size: int) -> list[list[int]]:
    n = len(toks)
    folds = ["".join(fold(c) for c in text[a:b][:MAX_TOKEN_CHARS]) for a, b in toks]
    feats = []
    for k, (a, b) in enumerate(toks):
        raw = text[a:b]
        folded = folds[k]
        prev = folds[k - 1] if k > 0 else "^"
        nxt = folds[k + 1] if k + 1 < n else "$"
        fs = ["w:" + folded, "s:" + shape(raw), "p:" + prev, "n:" + nxt,
              "pb:" + prev + "|" + folded, "nb:" + folded + "|" + nxt]
        if a > 0 and text[a - 1].isspace():
            fs.append("sb")
        if b < len(text) and text[b].isspace():
            fs.append("sa")
        if k == 0:
            fs.append("first")
        if k == n - 1:
            fs.append("last")
        if len(folded) > 1:
            m = "<" + folded + ">"
            grams = []
            for size in (2, 3, 4):
                for i in range(len(m) - size + 1):
                    grams.append(m[i: i + size])
            fs.extend("g:" + g for g in grams[:MAX_NGRAMS])
        feats.append([fnv1a(f) % table_size for f in fs])
    return feats


def token_tags(toks, char_tags):
    """Project per-character tag strings (see build_dataset) onto tokens.

    Returns a list of (label_char_or_'.', is_begin)."""
    out = []
    prev_label = "."
    for a, b in toks:
        c = char_tags[a]
        label = c.lower()
        if label == ".":
            # take any labeled char inside (e.g. token starts with O punctuation)
            for x in char_tags[a:b]:
                if x != ".":
                    label = x.lower()
                    break
        begin = c.isupper() or (label != "." and label != prev_label)
        out.append((label, begin))
        prev_label = label
    return out


def char_tags_from_tokens(text, toks, tok_tags):
    """Expand token tags back to per-character tag ids (for decoding).

    Whitespace between two tokens of one span gets that span's inside tag."""
    from .labels import O, begin_tag, inside_tag
    tags = [O] * len(text)
    prev_end, prev_tag = None, O
    for (a, b), t in zip(toks, tok_tags):
        if t != O:
            lab = (t - 1) // 2
            is_begin = (t - 1) % 2 == 0
            if prev_end is not None and not is_begin and prev_tag != O and (prev_tag - 1) // 2 == lab:
                for i in range(prev_end, a):
                    tags[i] = inside_tag(lab)
            tags[a] = begin_tag(lab) if is_begin else inside_tag(lab)
            for i in range(a + 1, b):
                tags[i] = inside_tag(lab)
        prev_end, prev_tag = b, t
    return tags
