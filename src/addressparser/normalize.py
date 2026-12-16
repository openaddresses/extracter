"""Expand abbreviations in parsed components to one canonical, expanded form.

    "N Main St."  ->  street "North Main Street"
    "Hauptstr."   ->  street "Hauptstraße"
    "Apt 4B"      ->  unit   "Apartment 4B"

This is a dictionary step that runs after the parser: the parser says which span is a street or
a unit, and the table (normalize.tsv, built from libpostal's dictionaries by
training/build_normalize.py) says what each abbreviation expands to. The Rust runtime
(rust/src/normalize.rs) mirrors this file; tests/normalize.jsonl holds the cases both must pass.

Words are only expanded where their position says what they are. In a suffix-style language
(English, German, Dutch, ...) a street type is never the first word ("St Johns Rd" is Saint Johns
Road); in a prefix-style language (French, Spanish, Italian, ...) it is the first word. A
direction is expanded in front of a name ("N Main St") or after a street type ("Main St N"), not in
"E St", a street named E. Words the dictionary calls ambiguous ("dr", "nw") are expanded only
where a street type or direction fits.

The language comes from `lang` or `country`, else a country component, else it is guessed from the
words. The guess prefers full words ("rue") to abbreviations and favours English a little, so
pass `lang` or `country` when the text is short or not English ("Av. Mayor" needs Spanish).
"""

import functools
import os
import re

PREFIX_LANGS = frozenset("fr es ca gl pt it ro ru uk be bg sr pl cs sk hr sl lt lv el".split())
# order that breaks ties between languages when guessing
PREFERRED = ("en", "de", "fr", "es", "it", "pt", "nl")
_WORD = re.compile(r"([(\[\"']*)(.*?)([./,;:)\]\"']*)\Z", re.S)
_SPACE = re.compile(r"(\s+)")


@functools.cache
def tables():
    """({kind: {lang: {abbreviation: expanded}}}, {lang: ambiguous words}, {country: langs}); the
    kind "r" holds {country: {region abbreviation: name}} and "m" {country name: country code}."""
    t = {k: {} for k in "sdunkrm"}
    amb, countries = {}, {}
    path = os.path.join(os.path.dirname(__file__), "normalize.tsv")
    with open(path, encoding="utf-8") as f:
        for line in f:
            p = line.rstrip("\n").split("\t")
            if p[0] == "c":
                countries[p[1]] = p[2].split(",")
            elif p[0] == "m":
                t["m"][p[1]] = p[2]
            elif p[0] == "a":
                amb.setdefault(p[1], set()).add(p[2])
            else:
                t[p[0]].setdefault(p[1], {})[p[2]] = p[3]
    return t, amb, countries


@functools.cache
def _full(kind, lang):
    """The expanded forms of one kind in one language."""
    return frozenset(tables()[0][kind].get(lang, {}).values())


# country2lang lists Catalan first for Spain; Spanish is the language of most of its addresses
COUNTRY_FIRST = {"ES": "es"}


def langs_for_country(country):
    langs = tables()[2].get(country.upper(), [])
    first = COUNTRY_FIRST.get(country.upper())
    return [first] + [l for l in langs if l != first] if first in langs else langs


def country_code(value):
    """ISO country code for a code ("de") or a common country name ("Deutschland", "U.S.A."), else None."""
    v = value.strip().lower()
    t, _, countries = tables()
    if len(v) == 2 and v.upper() in countries:
        return v.upper()
    return t["m"].get(v) or t["m"].get(v.replace(".", ""))


# shapes of postcodes (digit 9, letter A) that tell countries apart when a region code is ambiguous
POSTCODE_SHAPES = {"US": {"99999", "99999-9999"}, "CA": {"A9A 9A9", "A9A9A9", "A9A-9A9"}, "AU": {"9999"}, "DE": {"99999"}}


def _shape(s):
    return "".join("9" if c.isdigit() else "A" if c.isalpha() else c for c in s.strip().upper())


def expand_region(value, country=None, postcode=None):
    """Name of a region given by code or abbreviation ("CA", "Calif.", "N.Y."), else `value`.

    The country is `country` (ISO code); without one, the code must belong to one country, or the
    postcode's shape must pick one of the countries that use it."""
    key = "".join(value.lower().replace(".", "").split())
    regions = tables()[0]["r"]
    if country:
        return regions.get(country.upper(), {}).get(key, value)
    cands = [cc for cc in sorted(regions) if key in regions[cc]]
    if len(cands) > 1 and postcode:
        shaped = [cc for cc in cands if _shape(postcode) in POSTCODE_SHAPES.get(cc, ())]
        cands = shaped if len(shaped) == 1 else []
    return regions[cands[0]][key] if len(cands) == 1 else value


def _key(core):
    return core.lower().replace(".", "")


def _case(core, expanded, whole_upper):
    if whole_upper:
        return expanded.upper()
    if core[:1].isupper():
        return " ".join(w[:1].upper() + w[1:] for w in expanded.split(" "))
    return expanded


def _split(text):
    """[(opening punctuation, word, closing punctuation)] for words; whitespace is (ws, "", "")."""
    out = []
    for piece in _SPACE.split(text):
        if not piece or piece.isspace():
            out.append((piece, "", ""))
        else:
            m = _WORD.match(piece)
            out.append((m.group(1), m.group(2), m.group(3)))
    return out


def _glue_suffix(word, lang):
    """(abbreviation, expanded) when `word` is a name with a street-type suffix glued on."""
    low = word.lower()
    best = None
    for ab, full in tables()[0]["k"].get(lang, {}).items():
        if (len(ab) >= 3 or ab == "str") and low.endswith(ab) and len(low) - len(ab) >= 3 \
                and (best is None or len(ab) > len(best[0])):
            best = (ab, full)
    return best


def _glued(word, langs, whole_upper):
    hits = [h for h in (_glue_suffix(word, l) for l in langs) if h]
    if not hits:
        return None
    ab, full = hits[0]
    return word[: len(word) - len(ab)] + (full.upper() if whole_upper else full)


def _guess(keys, kinds):
    """The languages that best explain `keys`: full words score 4, abbreviations 2, an abbreviation
    the language's dictionary calls ambiguous 1. English gets 1 extra. Returns the languages tied for the top score, English and the big European
    languages first."""
    t, amb, _ = tables()
    scores = {}
    for lang in sorted({l for k in kinds for l in t[k]}):
        n = 0
        for k in keys:
            if len(k) < 2:
                continue
            if any(k in _full(kind, lang) for kind in kinds):
                n += 4
            elif any(k in t[kind].get(lang, ()) for kind in kinds) or ("k" in kinds and _glue_suffix(k, lang)):
                n += 1 if k in amb.get(lang, ()) else 2
        if n:
            scores[lang] = n
    if "en" in scores:
        scores["en"] += 1   # English is the most likely when the evidence is thin
    top = max(scores.values(), default=0)
    order = {l: i for i, l in enumerate(PREFERRED)}
    return sorted((l for l in scores if scores[l] == top), key=lambda l: (order.get(l, 99), l))


def _lookup(kind, key, langs):
    """Expansion of `key` from the first language in `langs` that has it."""
    t = tables()[0][kind]
    for lang in langs:
        if key in t.get(lang, {}):
            return t[lang][key]
    return None


def expand(text, label, langs=None):
    """Expanded form of one street or unit value. `langs`: language codes to use, else guessed."""
    t, amb, _ = tables()
    parts = _split(text)
    words = [i for i, (_, w, _) in enumerate(parts) if w]
    keys = [_key(parts[i][1]) for i in words]
    if not keys:
        return text
    if langs is None:
        langs = _guess(keys, "sdnk" if label == "street" else "u")
    if not langs:
        return text
    n = len(words)
    letters = [c for c in text if c.isalpha()]
    whole_upper = len(letters) > 3 and all(c.isupper() for c in letters)
    out = [pre + w + suf for pre, w, suf in parts]
    ambiguous = set().union(*(amb.get(l, set()) for l in langs))
    prefix_style = langs[0] in PREFIX_LANGS

    def is_type(j):  # word j is a street type, abbreviated or not
        return any(keys[j] in t["s"].get(l, ()) or keys[j] in _full("s", l) for l in langs)

    def is_direction(j):
        return _lookup("d", keys[j], langs) is not None

    for j, i in enumerate(words):
        pre, w, suf = parts[i]
        key = keys[j]
        new = None
        if label == "street":
            if (j == 0 and n > 1) if prefix_style else j > 0:
                new = _lookup("s", key, langs)
                if new and len(key) == 1 and not (prefix_style and "/" in suf):
                    new = None   # "C/ Mayor", but not "Calle C"
                if new and key in ambiguous and not prefix_style and not all(is_direction(x) for x in range(j + 1, n)):
                    new = None
            if not new and ((j == 0 and n >= 3) or (j == n - 1 and n >= 2 and is_type(j - 1))):
                new = _lookup("d", key, langs)
            if not new and (0 < j < n - 1 if prefix_style else j == 0 and n >= 2):
                new = _lookup("n", key, langs)
            if not new and (not prefix_style or j > 0):
                glued = _glued(w, langs, whole_upper)
                if glued:
                    out[i] = pre + glued + suf.lstrip(".")
                    continue
        else:
            follows_number = j < n - 1 and (any(c.isdigit() for c in parts[words[j + 1]][1])
                                            or len(parts[words[j + 1]][1]) <= 2)
            if follows_number or (key not in ambiguous and j == n - 1):
                new = _lookup("u", key, langs)
                if new and key in ambiguous and not follows_number:
                    new = None
        if new:
            out[i] = pre + _case(w, new, whole_upper) + suf.lstrip("./")
    return "".join(out)


def normalize(components, lang=None, country=None):
    """Expand the street, unit and region of parsed components.

    `components`: [(label, value)]. `lang` (a code or a list) picks the street and unit
    dictionaries and `country` (a code or name) the region names; each defaults to the other's
    country, then to a country component. Returns [(label, value, normalized)]; other labels come
    back unchanged."""
    langs = [lang] if isinstance(lang, str) else (list(lang) if lang else None)
    cc = country_code(country) if country else None
    if cc is None:
        for label, value in components:
            if label == "country" and cc is None:
                cc = country_code(value)
    if langs is None and cc:
        langs = langs_for_country(cc) or None
    postcode = next((v for label, v in components if label == "postcode"), None)
    out = []
    for label, value in components:
        if label in ("street", "unit"):
            norm = expand(value, label, langs)
        elif label == "region":
            norm = expand_region(value, cc, postcode)
        else:
            norm = value
        out.append((label, value, norm))
    return out
