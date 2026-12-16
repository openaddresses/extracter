"""Build the abbreviation table used by normalize (src/addressparser/normalize.tsv, copied to
rust/src/normalize.tsv) from libpostal's dictionaries and address-formatting's country2lang.

Each line is tab separated:
  s  lang  abbreviation  expanded     street type  (st -> street)
  d  lang  abbreviation  expanded     directional  (nw -> northwest)
  u  lang  abbreviation  expanded     unit / level type  (apt -> apartment)
  n  lang  abbreviation  expanded     word in street names  (st -> saint)
  k  lang  abbreviation  expanded     suffix glued to a street name  (str -> straße in Hauptstr.)
  a  lang  word                       abbreviation the dictionary calls ambiguous (e, st, dr)
  c  country  lang,lang               languages of a country
  r  country  code  name              region code or abbreviation (ca, calif -> California)
  m  name  country                    country name or code variants (usa, deutschland)
Abbreviations are lowercased with dots removed; only single words are kept. The expanded form is
the dictionary's canonical (first) entry.

Usage: uv run python training/build_normalize.py
"""

import os
import shutil

import yaml

# traditional abbreviations the state-code tables lack (AP style), by country
REGION_ABBREVIATIONS = {
    "US": {"ala": "AL", "ariz": "AZ", "ark": "AR", "calif": "CA", "colo": "CO", "conn": "CT", "del": "DE", "fla": "FL",
           "ill": "IL", "ind": "IN", "kan": "KS", "kans": "KS", "ky": "KY", "la": "LA", "mass": "MA", "mich": "MI",
           "minn": "MN", "miss": "MS", "mo": "MO", "mont": "MT", "neb": "NE", "nebr": "NE", "nev": "NV", "okla": "OK",
           "ore": "OR", "oreg": "OR", "pa": "PA", "penn": "PA", "penna": "PA", "tenn": "TN", "tex": "TX", "vt": "VT",
           "va": "VA", "wash": "WA", "wis": "WI", "wisc": "WI", "wyo": "WY", "wva": "WV", "dc": "DC"},
    "CA": {"alta": "AB", "man": "MB", "sask": "SK", "ont": "ON", "que": "QC", "nfld": "NL", "pei": "PE", "yuk": "YT"},
}
COUNTRY_NAMES = {
    "US": ["usa", "us", "u.s.", "u.s.a.", "united states", "united states of america", "america"],
    "CA": ["canada"], "AU": ["australia"], "DE": ["deutschland", "germany"], "FR": ["france"],
    "GB": ["uk", "u.k.", "united kingdom", "great britain", "england", "scotland", "wales"],
    "MX": ["méxico", "mexico"], "ES": ["españa", "spain"], "IT": ["italia", "italy"], "NL": ["nederland", "netherlands"],
    "BR": ["brasil", "brazil"], "IN": ["india"], "JP": ["japan", "日本"], "CH": ["schweiz", "suisse", "switzerland"],
    "AT": ["österreich", "austria"], "BE": ["belgië", "belgique", "belgium"], "IE": ["ireland", "éire"],
    "NZ": ["new zealand"], "ZA": ["south africa"], "PT": ["portugal"], "SE": ["sverige", "sweden"],
    "NO": ["norge", "norway"], "DK": ["danmark", "denmark"], "PL": ["polska", "poland"],
}
ROOT = os.path.join(os.path.dirname(__file__), "..")
DICT = os.path.join(ROOT, "vendor", "libpostal", "resources", "dictionaries")
KINDS = {"s": ["street_types"], "d": ["directionals"], "u": ["unit_types_numbered", "unit_types_standalone",
                                                          "level_types_numbered"],
         "n": ["street_names", "personal_titles"], "k": ["concatenated_suffixes_separable"]}


def key(word):
    return word.lower().replace(".", "")


def main():
    lines = []
    langs = sorted(d for d in os.listdir(DICT) if os.path.isdir(os.path.join(DICT, d)) and d != "all")
    for lang in langs:
        for tag, files in KINDS.items():
            seen = {}
            for name in files:
                path = os.path.join(DICT, lang, name + ".txt")
                if not os.path.exists(path):
                    continue
                for line in open(path, encoding="utf-8"):
                    alts = [a for a in line.strip().split("|") if a]
                    if not alts or line.startswith("#"):
                        continue
                    canon = alts[0].lower()
                    if tag == "n" and canon not in ("saint", "sainte", "santa", "santo", "sankt", "sint", "san", "são"):
                        continue
                    for a in alts[1:]:
                        k = key(a)
                        if tag == "k" and k == "str" and lang != "de":
                            continue
                        if lang == "en" and tag == "s" and k == "str":
                            continue   # English dictionary alias of "street"; "Str." is German
                        if " " in k or "/" in k or k == key(canon) or not k.isalpha() and not k.replace("-", "").isalpha():
                            continue
                        if len(k) == 1 and tag not in "ds":
                            continue
                        seen.setdefault(k, canon)
            lines += [f"{tag}\t{lang}\t{k}\t{v}" for k, v in sorted(seen.items())]
        path = os.path.join(DICT, lang, "ambiguous_expansions.txt")
        if os.path.exists(path):
            for line in open(path, encoding="utf-8"):
                if line.strip() and " " not in line.strip():
                    lines.append(f"a\t{lang}\t{key(line.strip())}")
    with open(os.path.join(ROOT, "vendor", "address-formatting", "conf", "country2lang.yaml"), encoding="utf-8") as f:
        for cc, v in yaml.safe_load(f).items():
            lines.append(f"c\t{cc}\t{','.join(x.strip() for x in str(v).split(','))}")
    with open(os.path.join(ROOT, "vendor", "address-formatting", "conf", "state_codes.yaml"), encoding="utf-8") as f:
        for cc, codes in yaml.safe_load(f).items():
            names = {}
            for code, v in (codes or {}).items():
                name = v if isinstance(v, str) else v.get("default") if isinstance(v, dict) else None
                if name:
                    names[str(code).lower()] = (name, str(code))
            for abbr, code in REGION_ABBREVIATIONS.get(cc, {}).items():
                if str(code).lower() in names:
                    names.setdefault(abbr, names[str(code).lower()])
            lines += [f"r\t{cc}\t{k}\t{v[0]}" for k, v in sorted(names.items())]
    for cc, names in COUNTRY_NAMES.items():
        lines += [f"m\t{n}\t{cc}" for n in names]
    out = os.path.join(ROOT, "src", "addressparser", "normalize.tsv")
    with open(out, "w", encoding="utf-8") as f:
        f.write("\n".join(lines) + "\n")
    shutil.copy(out, os.path.join(ROOT, "rust", "src", "normalize.tsv"))
    print(f"wrote {out}: {len(lines)} lines, {os.path.getsize(out) // 1024} KB")


if __name__ == "__main__":
    main()
