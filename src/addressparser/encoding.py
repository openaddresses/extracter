"""Character featurization shared by training and inference.

Every input character maps to (char_id, case_id). The char id comes from the
NFKC-normalized, lower-cased form of that one character, so full-width digits,
compatibility forms and case variants share an id while offsets into the
original string stay one-to-one. Characters missing from the vocabulary fall
back to a bucket for their Unicode category and rough script block.
"""

import json
import unicodedata

PAD = 0
# Unknown-character buckets follow PAD. Keep this list stable: ids are baked
# into trained models.
UNK_BUCKETS = (
    "Nd", "Lu", "Ll", "Lo-cjk", "Lo-hangul", "Lo-kana", "Lo-arabic", "Lo-other",
    "L-other", "M", "P", "S", "Z", "other",
)
FIRST_CHAR_ID = 1 + len(UNK_BUCKETS)

CASE_NONE, CASE_LOWER, CASE_UPPER = 0, 1, 2


def fold(ch: str) -> str:
    n = unicodedata.normalize("NFKC", ch)
    n = n[0] if n else ch
    return n.lower()[0] if n.lower() else n


def case_of(ch: str) -> int:
    if ch.isupper():
        return CASE_UPPER
    if ch.islower():
        return CASE_LOWER
    return CASE_NONE


def unk_bucket(ch: str) -> int:
    cat = unicodedata.category(ch)
    cp = ord(ch)
    if cat == "Nd":
        name = "Nd"
    elif cat in ("Lu", "Ll"):
        name = cat
    elif cat == "Lo":
        if 0x4E00 <= cp <= 0x9FFF or 0x3400 <= cp <= 0x4DBF or 0x20000 <= cp <= 0x2FFFF or 0xF900 <= cp <= 0xFAFF:
            name = "Lo-cjk"
        elif 0xAC00 <= cp <= 0xD7AF or 0x1100 <= cp <= 0x11FF or 0x3130 <= cp <= 0x318F:
            name = "Lo-hangul"
        elif 0x3040 <= cp <= 0x30FF or 0x31F0 <= cp <= 0x31FF:
            name = "Lo-kana"
        elif 0x0600 <= cp <= 0x06FF or 0x0750 <= cp <= 0x077F or 0xFB50 <= cp <= 0xFEFF:
            name = "Lo-arabic"
        else:
            name = "Lo-other"
    elif cat[0] == "L":
        name = "L-other"
    elif cat[0] in "MPSZ":
        name = cat[0]
    else:
        name = "other"
    return 1 + UNK_BUCKETS.index(name)


class Vocab:
    def __init__(self, chars: list[str]):
        self.chars = list(chars)
        self.index = {c: FIRST_CHAR_ID + i for i, c in enumerate(self.chars)}

    def __len__(self) -> int:
        return FIRST_CHAR_ID + len(self.chars)

    def encode(self, text: str) -> tuple[list[int], list[int]]:
        ids, cases = [], []
        for ch in text:
            f = fold(ch)
            i = self.index.get(f)
            ids.append(i if i is not None else unk_bucket(f))
            cases.append(case_of(ch))
        return ids, cases

    def to_json(self) -> str:
        return json.dumps({"chars": self.chars}, ensure_ascii=False)

    @classmethod
    def from_json(cls, s: str) -> "Vocab":
        return cls(json.loads(s)["chars"])
