"""Render structured address records into labeled, realistic address strings.

A record is a dict with any of: name, house_number, street, unit, district,
city, region, postcode, plus a 2-letter `country` code. render() returns
(text, spans) where spans are (start, end, label) character offsets.

Formats come from OpenCage's address-formatting templates (MIT), with custom
big-to-small orderings for CJK-script addresses. Augmentation (abbreviations,
casing, dropped components, synthetic units, typos...) uses libpostal's
dictionaries (MIT) and CLDR country names via babel.
"""

import functools
import os
import random
import re
import unicodedata

import yaml

ROOT = os.path.join(os.path.dirname(__file__), "..")
AF_CONF = os.path.join(ROOT, "vendor", "address-formatting", "conf")
LP_DICT = os.path.join(ROOT, "vendor", "libpostal", "resources", "dictionaries")

# Countries where OA's `district` usually means county/province rather than a
# neighbourhood, so it seldom appears in a written address.
COUNTY_LIKE = {"US", "CA", "GB", "IE", "ES", "IT", "AU", "NZ", "DE", "AT", "NO", "SE", "FI", "DK", "PL", "CZ",
               "SK", "HU", "RO", "BG", "HR", "SI", "LT", "LV", "EE", "NL", "BE", "CH", "FR", "PT", "GR", "ZA"}

CJK_TEMPLATES = {
    "JP": "{{{house}}}\n{{{postcode}}}\n{{{state}}} {{{city}}} {{{suburb}}} {{{road}}} {{{house_number}}} {{{unit}}}",
    "CN": "{{{house}}}\n{{{postcode}}}\n{{{country}}} {{{state}}} {{{city}}} {{{suburb}}} {{{road}}} {{{house_number}}} {{{unit}}}",
    "TW": "{{{house}}}\n{{{postcode}}} {{{country}}} {{{state}}} {{{suburb}}} {{{city}}} {{{road}}} {{{house_number}}} {{{unit}}}",
    "HK": "{{{house}}}\n{{{country}}} {{{state}}} {{{suburb}}} {{{city}}} {{{road}}} {{{house_number}}} {{{unit}}}",
    "MO": "{{{house}}}\n{{{country}}} {{{state}}} {{{suburb}}} {{{city}}} {{{road}}} {{{house_number}}} {{{unit}}}",
    "KR": "{{{house}}}\n{{{country}}} {{{state}}} {{{city}}} {{{suburb}}} {{{road}}} {{{house_number}}} {{{unit}}}\n{{{postcode}}}",
}
CJK_NOSPACE_P = {"JP": 0.8, "CN": 0.8, "TW": 0.8, "HK": 0.7, "MO": 0.7}  # Korean is written with spaces

COMMA_POSTCODE_CC = {"IT", "NO", "SE", "DK", "FI", "ES", "PT", "BG", "SK", "CZ", "PL", "GR", "RO", "HR", "SI", "AT", "CH"}
CITY_FIRST_CC = {"BG", "RU", "UA", "BY", "KZ", "MK", "RS", "TR", "GE", "AM"}
COMPONENT_VAR = {
    "name": "house", "house_number": "house_number", "street": "road", "unit": "unit",
    "district": "suburb", "city": "city", "region": "state", "postcode": "postcode", "country": "country",
}

SEC = re.compile(r"\{\{#first\}\}(.*?)\{\{/first\}\}", re.S)
VAR = re.compile(r"\{\{\{(\w+)\}\}\}")
PH_BASE = 0xE000  # private-use placeholders, one per component
CJK_RE = re.compile(r"[぀-ヿ㐀-䶿一-鿿가-힯豈-﫿]")
MOJIBAKE_RE = re.compile(r"[À-ÿ]{3,}|[ÂÃ][\u0080-¿]")
WORD_RE = re.compile(r"\w+\.?|\W+", re.U)


# --------------------------------------------------------------------------- resources

class _Loader(yaml.SafeLoader):
    pass


@functools.cache
def templates():
    with open(os.path.join(AF_CONF, "countries", "worldwide.yaml"), encoding="utf-8") as f:
        return yaml.load(f, Loader=_Loader)


@functools.cache
def country_langs():
    with open(os.path.join(AF_CONF, "country2lang.yaml"), encoding="utf-8") as f:
        raw = yaml.safe_load(f)
    return {k: [x.strip() for x in str(v).split(",")] for k, v in raw.items()}


@functools.cache
def state_codes():
    """country -> (code -> [names], lowercased name -> code)"""
    with open(os.path.join(AF_CONF, "state_codes.yaml"), encoding="utf-8") as f:
        raw = yaml.safe_load(f)
    out = {}
    for cc, codes in raw.items():
        by_code, by_name = {}, {}
        for code, names in (codes or {}).items():
            names = [names] if isinstance(names, str) else [v for v in names.values() if isinstance(v, str)]
            by_code[str(code)] = names
            for n in names:
                by_name[n.lower()] = str(code)
        out[cc] = (by_code, by_name)
    return out


@functools.cache
def lp_groups(lang, kind):
    """libpostal dictionary: list of alternatives per line, canonical first."""
    path = os.path.join(LP_DICT, lang, kind + ".txt")
    if not os.path.exists(path):
        return []
    groups = []
    with open(path, encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line and not line.startswith("#"):
                groups.append([x for x in line.split("|") if x])
    return groups


@functools.cache
def abbrev_map(langs):
    """lowercased single word -> list of alternatives, over street types and directionals."""
    m = {}
    for lang in langs:
        for kind in ("street_types", "directionals"):
            for g in lp_groups(lang, kind):
                alts = [a for a in g if " " not in a]
                if len(alts) < 2:
                    continue
                for a in alts:
                    m.setdefault(a, alts)
    return m


COMMON_UNIT_WORDS = {
    "en": [["apt", "apartment", "apt."], ["unit"], ["suite", "ste", "ste."], ["flat"], ["room", "rm"], ["floor", "fl"], ["bldg", "building"], ["lot"], ["space", "spc"]],
    "de": [["wohnung", "whg.", "whg"], ["app.", "apartment"], ["top"], ["etage"], ["og"]],
    "fr": [["appartement", "apt", "app."], ["bât.", "bâtiment", "bat"], ["étage", "etage"], ["bureau"], ["porte"]],
    "es": [["piso"], ["depto.", "dpto.", "departamento"], ["oficina", "of."], ["local"], ["puerta", "pta."], ["interior", "int."]],
    "pt": [["apto", "apto.", "apartamento", "ap"], ["sala"], ["bloco", "bl"], ["casa"], ["loja"], ["andar"], ["lote"]],
    "it": [["interno", "int."], ["scala", "sc."], ["piano"]],
    "nl": [["bus"], ["app."]],
    "ru": [["кв.", "квартира", "кв"], ["офис", "оф."], ["корп.", "корпус"], ["стр."]],
    "uk": [["кв.", "квартира"], ["офіс"]],
    "pl": [["m.", "lok.", "lokal"]],
    "cs": [["byt"]],
    "sv": [["lgh", "lägenhet"]],
    "fi": [["as.", "asunto"]],
    "nb": [["leilighet", "h"]],
    "da": [["lejl.", "lejlighed"], ["sal"]],
}


@functools.cache
def unit_words(lang):
    if lang in COMMON_UNIT_WORDS:
        return COMMON_UNIT_WORDS[lang]
    return [g[:2] for g in lp_groups(lang, "unit_types_numbered")[:4]]


@functools.cache
def country_names(cc):
    from babel import Locale
    names = []
    for lang in country_langs().get(cc, []) + ["en"]:
        try:
            n = Locale.parse(lang).territories.get(cc)
        except Exception:  # noqa: BLE001 - unknown locale
            n = None
        if n and n not in names:
            names.append(n)
    extra = {"US": ["USA", "US", "U.S.A.", "United States of America"], "GB": ["UK", "U.K.", "England", "Great Britain"],
             "AE": ["UAE"], "KR": ["South Korea"], "DE": ["BRD"], "NL": ["Holland"]}
    return names, extra.get(cc, []) + [cc]


# --------------------------------------------------------------------------- cleaning

def fix_mojibake(s):
    if not MOJIBAKE_RE.search(s):
        return s
    try:
        t = s.encode("latin1").decode("utf-8")
        if t != s:
            return t
    except (UnicodeEncodeError, UnicodeDecodeError):
        pass
    for enc in ("cp1253", "cp1251"):
        try:
            t = s.encode("latin1").decode(enc)
        except (UnicodeEncodeError, UnicodeDecodeError):
            continue
        if any("Ͱ" <= c <= "ӿ" for c in t):
            return t
    return s


def clean_value(s):
    if not s:
        return ""
    s = unicodedata.normalize("NFC", str(s))
    s = fix_mojibake(s)
    s = s.replace(" ", " ").replace("\t", " ").replace("\n", " ")
    return re.sub(r"\s+", " ", s).strip(" ,;")


NO_NUMBER = {"sn", "s/n", "s.n.", "0", "sin numero", "sin número", "-", "n/a", "na"}


def clean_record(rec):
    cc = rec.get("country", "")
    out = {k: clean_value(rec.get(k, "")) for k in COMPONENT_VAR if k != "country"}
    if out["house_number"].lower() in NO_NUMBER:
        out["house_number"] = ""
    if cc in ("DE", "AT") and ", " in out["city"]:
        out["city"] = out["city"].split(", ")[0]
    for k in ("district", "region"):
        if out[k] and out[k].lower() == out["city"].lower():
            out[k] = ""
    if out["unit"] and out["unit"] == out["house_number"]:
        out["unit"] = ""
    return out


# --------------------------------------------------------------------------- augmentation helpers

def match_case(src, word):
    if src.isupper() and len(src) > 1:
        return word.upper()
    if src[:1].isupper():
        return word[:1].upper() + word[1:]
    return word


def toggle_abbreviations(street, langs, rng, p=0.5):
    m = abbrev_map(tuple(langs))
    if not m:
        return street
    out = []
    for tok in WORD_RE.findall(street):
        base = tok.rstrip(".").lower()
        alts = m.get(base)
        if alts and rng.random() < p:
            new = rng.choice(alts[:3])  # later entries are mostly misspellings
            if new != alts[0] and rng.random() < 0.25 and not new.endswith("."):
                new += "."
            out.append(match_case(tok, new))
        else:
            out.append(tok)
    s = "".join(out)
    if "de" in langs and rng.random() < 0.4:  # German compound street suffix
        s = re.sub(r"(?i)stra(ß|ss)e\b", lambda mm: rng.choice(["str.", "straße", "strasse", "str"]), s)
    return s


def recase_value(v, rng):
    if v.isupper() and len(v) > 3 and rng.random() < 0.6:
        return re.sub(r"\b(Nw|Ne|Sw|Se|Ii|Iii|Iv)\b", lambda m: m.group(0).upper(), v.title())
    return v


def typo(v, rng):
    if len(v) < 5:
        return v
    i = rng.randrange(1, len(v) - 1)
    op = rng.random()
    if op < 0.4:
        return v[:i] + v[i + 1:]
    if op < 0.7:
        return v[:i] + v[i + 1] + v[i] + v[i + 2:]
    return v[:i] + v[i] + v[i:]


def format_region(region, cc, rng):
    sc = state_codes().get(cc)
    if not sc or not region:
        return region
    by_code, by_name = sc
    if region.upper() in by_code and rng.random() < 0.3:
        return rng.choice(by_code[region.upper()])
    code = by_name.get(region.lower())
    if code and rng.random() < (0.75 if cc in ("US", "CA", "AU", "BR", "MX") else 0.35):
        return code
    return region


def format_postcode(pc, cc, rng):
    if cc in ("NL",) and re.fullmatch(r"\d{4}\s?[A-Za-z]{2}", pc):
        d, l = pc[:4], pc[-2:]
        return d + rng.choice([" ", ""]) + l
    if cc in ("CA", "GB") and " " in pc and rng.random() < 0.2:
        return pc.replace(" ", "")
    if cc == "BR" and re.fullmatch(r"\d{5}-?\d{3}", pc) and rng.random() < 0.3:
        return pc.replace("-", "")
    if cc == "JP" and rng.random() < 0.4:
        digits = pc.replace("-", "")
        if len(digits) == 7:
            return rng.choice(["〒", "〒 ", ""]) + digits[:3] + "-" + digits[3:]
    if cc in ("GR", "SE", "CZ", "SK") and re.fullmatch(r"\d{5}", pc) and rng.random() < 0.5:
        return pc[:3] + " " + pc[3:]
    if cc == "AR" and re.fullmatch(r"\d{4}", pc) and rng.random() < 0.3:
        pc = rng.choice("ABCDEFGHJKLMNPQRSTUVWXYZ") + pc  # CPA: province letter + 4 digits (+ 3 letters)
        return pc + "".join(rng.choice("ABCDEFGHIJKLMNOPQRSTUVWXYZ") for _ in range(3)) if rng.random() < 0.4 else pc
    if cc == "US" and re.fullmatch(r"\d{5}", pc) and rng.random() < 0.05:
        return pc + "-" + f"{rng.randrange(10000):04d}"
    return pc


def make_unit(unit, cc, langs, cjk, rng):
    if cjk:
        if not unit:
            unit = str(rng.choice([rng.randrange(101, 1210), rng.randrange(1, 30)]))
        suffix = {"JP": ["号室", "号"], "CN": ["室", "号"], "TW": ["樓", "室"], "HK": ["室", "樓"], "MO": ["室", "樓"],
                  "KR": ["호"]}.get(cc, ["-"])
        if not unit.isdigit():
            return unit
        s = rng.choice(suffix)
        return s + unit if s == "-" else unit + s
    if not unit:
        r = rng.random()
        unit = (str(rng.randrange(1, 40)) if r < 0.4 else str(rng.randrange(100, 2400)) if r < 0.8
                else f"{rng.randrange(1, 20)}{rng.choice('ABCDEFGH')}" if r < 0.9 else rng.choice("ABCDEFGH"))
    if cc == "FI" and rng.random() < 0.6 and re.fullmatch(r"\d{1,3}", unit):
        return f"{rng.choice('ABCDEFGH')} {unit}"  # porras + asunto, "Mannerheimintie 1 A 5"
    if not re.fullmatch(r"[\w\-/]{1,6}", unit):
        return unit  # already has a type word, e.g. "APT 4" or "Suite 200"
    r = rng.random()
    if r < 0.15 and cc in ("US", "CA"):
        return "#" + unit
    words = []
    for lang in langs:
        words.extend(unit_words(lang))
    if r < 0.85 and words:
        w = rng.choice(rng.choice(words))
        w = rng.choice([w, w.title(), w.upper()]) if w.isascii() else w
        if len(w) <= 4 and w.isalpha() and rng.random() < 0.2:
            w += "."
        return f"{w} {unit}"
    return unit


# Italian province codes ("00186 Roma RM", "20121 Milano (MI)"); keys are casefolded
IT_PROVINCES = {k.casefold(): v for k, v in {
    "Agrigento": "AG", "Alessandria": "AL", "Ancona": "AN", "Aosta": "AO", "Arezzo": "AR", "Ascoli Piceno": "AP",
    "Asti": "AT", "Avellino": "AV", "Bari": "BA", "Barletta-Andria-Trani": "BT", "Belluno": "BL", "Benevento": "BN",
    "Bergamo": "BG", "Biella": "BI", "Bologna": "BO", "Bolzano": "BZ", "Bozen": "BZ", "South Tyrol": "BZ",
    "Brescia": "BS", "Brindisi": "BR", "Cagliari": "CA", "Caltanissetta": "CL", "Campobasso": "CB", "Caserta": "CE",
    "Catania": "CT", "Catanzaro": "CZ", "Chieti": "CH", "Como": "CO", "Cosenza": "CS", "Cremona": "CR",
    "Crotone": "KR", "Cuneo": "CN", "Enna": "EN", "Fermo": "FM", "Ferrara": "FE", "Firenze": "FI", "Florence": "FI",
    "Foggia": "FG", "Forlì-Cesena": "FC", "Forlì": "FC", "Frosinone": "FR", "Genova": "GE", "Genoa": "GE",
    "Gorizia": "GO", "Grosseto": "GR", "Imperia": "IM", "Isernia": "IS", "L'Aquila": "AQ", "La Spezia": "SP",
    "Latina": "LT", "Lecce": "LE", "Lecco": "LC", "Livorno": "LI", "Lodi": "LO", "Lucca": "LU", "Macerata": "MC",
    "Mantova": "MN", "Massa-Carrara": "MS", "Massa": "MS", "Matera": "MT", "Messina": "ME", "Milano": "MI",
    "Milan": "MI", "Modena": "MO", "Monza e Brianza": "MB", "Monza": "MB", "Napoli": "NA", "Naples": "NA",
    "Novara": "NO", "Nuoro": "NU", "Oristano": "OR", "Padova": "PD", "Padua": "PD", "Palermo": "PA", "Parma": "PR",
    "Pavia": "PV", "Perugia": "PG", "Pesaro e Urbino": "PU", "Pesaro": "PU", "Pescara": "PE", "Piacenza": "PC",
    "Pisa": "PI", "Pistoia": "PT", "Pordenone": "PN", "Potenza": "PZ", "Prato": "PO", "Ragusa": "RG",
    "Ravenna": "RA", "Reggio Calabria": "RC", "Reggio di Calabria": "RC", "Reggio Emilia": "RE",
    "Reggio nell'Emilia": "RE", "Rieti": "RI", "Rimini": "RN", "Roma": "RM", "Rome": "RM", "Rovigo": "RO",
    "Salerno": "SA", "Sassari": "SS", "Savona": "SV", "Siena": "SI", "Siracusa": "SR", "Sondrio": "SO",
    "Sud Sardegna": "SU", "Taranto": "TA", "Teramo": "TE", "Terni": "TR", "Torino": "TO", "Turin": "TO",
    "Trapani": "TP", "Trento": "TN", "Treviso": "TV", "Trieste": "TS", "Udine": "UD", "Varese": "VA",
    "Venezia": "VE", "Venice": "VE", "Verbano-Cusio-Ossola": "VB", "Vercelli": "VC", "Verona": "VR",
    "Vibo Valentia": "VV", "Vicenza": "VI", "Viterbo": "VT",
}.items()}


def it_province_code(comps):
    for k in ("district", "region", "city"):
        code = IT_PROVINCES.get(comps.get(k, "").casefold())
        if code:
            return code
    return None


# Unit styles the generic "<word> <n>" form never produces
def special_unit(cc, rng):
    floor = rng.randrange(1, 10)
    if cc in ("ES", "PT"):
        door = rng.choice(["A", "B", "C", "D", "E", "F", "1", "2", "3", "4", "Izda", "Izq.", "Dcha", "Dcha.", "Dch",
                           "Esq", "Esq.", "Dto", "Dto.", "Frt", "Fte", "Ctro", "Int", "Ext"]
                          if cc == "ES" else ["A", "B", "C", "D", "Esq", "Esq.", "Dto", "Dto.", "Frt", "Frente", "Trás"])
        ordm = rng.choice(["º", "º", "°", "ª", ".º", "o"])
        r = rng.random()
        if r < 0.55:
            return f"{floor}{ordm}{rng.choice([' ', '', ' ', '-'])}{door}"
        if r < 0.7:
            return f"{floor}{ordm}"
        if r < 0.8:
            return rng.choice(["Bajo", "Bajo", "Entlo.", "Entresuelo", "Ático", "R/C", "Cave", "Sótano"]) + \
                rng.choice(["", " " + door])
        if r < 0.9:
            return f"{rng.choice(['Piso', 'Planta', 'Pl.'])} {floor}" + \
                rng.choice(["", f"{rng.choice([', ', ' '])}{rng.choice(['Puerta', 'Pta.', 'Pta'])} {door}"])
        return f"Esc. {rng.choice('ABCD12')}, {floor}{ordm} {door}"
    if cc in ("FR", "BE", "LU", "MC"):
        parts = []
        if rng.random() < 0.6:
            parts.append(rng.choice(["Bât.", "Bât", "Bâtiment", "Bat.", "BAT"]) + " " + rng.choice("ABCDEFG123"))
        if rng.random() < 0.4:
            parts.append(rng.choice(["Esc.", "Escalier", "Esc"]) + " " + rng.choice("ABCD1234"))
        if rng.random() < 0.4 or not parts:
            parts.append(rng.choice([f"{floor}e étage", f"{floor}ème étage", f"Étage {floor}", f"Apt {rng.randrange(1, 80)}",
                                     f"Appt {rng.randrange(1, 80)}", f"Appartement {rng.randrange(1, 80)}", "RDC"]))
        return rng.choice([" ", ", "]).join(parts)
    if cc in ("IT", "SM"):
        parts = []
        if rng.random() < 0.5:
            parts.append(rng.choice(["Scala", "scala", "Sc.", "sc."]) + " " + rng.choice("ABCDEF123"))
        if rng.random() < 0.3:
            parts.append(rng.choice(["Piano", "piano", "P."]) + " " + str(floor))
        if rng.random() < 0.6 or not parts:
            parts.append(rng.choice(["Int.", "int.", "Interno", "interno", "Int"]) + " " + str(rng.randrange(1, 40)))
        return rng.choice([" ", ", "]).join(parts)
    return None


# prefixes written before the house number (kept inside the house_number span)
NUMBER_PREFIXES = {
    "BG": (0.5, ["№", "№ ", "бр. ", "No "]), "RU": (0.3, ["д. ", "д.", "дом ", "№ "]), "UA": (0.3, ["буд. ", "б. ", "№ "]),
    "BY": (0.3, ["д. ", "№ "]), "KZ": (0.2, ["д. ", "№ "]), "RS": (0.15, ["бр. ", "br. "]), "MK": (0.2, ["бр. ", "№ "]),
    "TR": (0.6, ["No:", "No: ", "No.", "NO:", "no:"]), "ID": (0.6, ["No. ", "No.", "No ", "NO. "]),
    "MY": (0.3, ["No. ", "No "]), "PH": (0.1, ["No. "]),
    "IT": (0.12, ["n. ", "N. ", "n.", "n° ", "nr. "]), "SM": (0.12, ["n. "]),
    "ES": (0.12, ["nº ", "Nº ", "n.º ", "No. "]), "PT": (0.15, ["nº ", "n.º ", "Nº "]), "BR": (0.15, ["nº ", "n° ", "N. "]),
    "MX": (0.15, ["No. ", "#", "Núm. ", "N° "]), "AR": (0.08, ["N° ", "Nº "]), "CL": (0.15, ["N° ", "#", "Nº "]),
    "CO": (0.15, ["# ", "No. ", "N° "]), "PE": (0.15, ["N° ", "Nro. ", "No. "]), "UY": (0.1, ["N° "]),
    "GR": (0.08, ["αρ. "]), "PL": (0.05, ["nr "]), "DE": (0.02, ["Nr. "]), "NL": (0.02, ["nr. "]),
}
NUMBER_SUFFIX_CC = {"FR", "BE", "LU", "MC", "IT", "MA", "TN", "SN", "CI"}


# OSM tags some countries' streets without the type word that real strings carry
STREET_TYPE = {"BG": (0.7, ["ул. ", "ул.", "улица ", "УЛ. "], re.compile(r"^(ул|бул|ж\.?к|пл|кв|м-т|местност|площад|булевард|улица)\b", re.I))}


def add_street_type(street, cc, rng):
    st = STREET_TYPE.get(cc)
    if street and st and not st[2].match(street) and rng.random() < st[0]:
        return rng.choice(st[1]) + street
    return street


def decorate_number(num, cc, rng):
    if not num:
        return num
    if cc in NUMBER_SUFFIX_CC and re.fullmatch(r"\d+", num) and rng.random() < 0.05:
        num += rng.choice([" bis", "bis", " ter", " BIS", "B", " quater"])
    p, prefixes = NUMBER_PREFIXES.get(cc, (0.01, ["No. ", "No "]))
    if rng.random() < p:
        num = rng.choice(prefixes) + num
    return num


# --------------------------------------------------------------------------- template rendering

def pick_template(cc, cjk, has_road):
    if cjk and cc in CJK_TEMPLATES:
        return CJK_TEMPLATES[cc]
    t = templates()
    key = cc
    if not cjk and f"{cc}_en" in t:
        key = f"{cc}_en"
    if key not in t:
        key = "default"
    entry = t[key]
    seen = 0
    while "use_country" in entry and seen < 5:
        entry = t.get(entry["use_country"], t["default"])
        seen += 1
    tmpl = entry.get("address_template") or t["default"]["address_template"]
    if not has_road and entry.get("fallback_template"):
        tmpl = entry["fallback_template"]
    return tmpl


def fill(tmpl, values):
    def first(m):
        for alt in m.group(1).split("||"):
            r = VAR.sub(lambda v: values.get(v.group(1), ""), alt).strip()
            if r:
                return r
        return ""
    t = SEC.sub(first, tmpl)
    return VAR.sub(lambda v: values.get(v.group(1), ""), t)


def clean_lines(text):
    lines, seen_ph = [], set()
    for line in text.split("\n"):
        # drop repeated placeholders (a var reachable through two #first sections)
        chars = []
        for c in line:
            if PH_BASE <= ord(c) < PH_BASE + 64:
                if c in seen_ph:
                    continue
                seen_ph.add(c)
            chars.append(c)
        line = "".join(chars)
        line = re.sub(r"[ \t]+", " ", line)
        line = re.sub(r"\s*,(\s*,)+", ",", line)
        line = re.sub(r"\s+,", ",", line)
        line = re.sub(r"^[\s,\-]+|[\s,\-]+$", "", line)
        line = re.sub(r"\s+-\s*$", "", line)
        if line:
            lines.append(line)
    return lines


# --------------------------------------------------------------------------- main entry point

class Renderer:
    def __init__(self, names_by_country=None, seed=None):
        self.rng = random.Random(seed)
        self.names = names_by_country or {}

    def render(self, rec):
        rng = self.rng
        cc = (rec.get("country") or "").upper()
        comps = clean_record(rec)
        langs = country_langs().get(cc, ["en"])
        cjk = bool(CJK_RE.search(comps["street"] + comps["city"] + comps["region"]))

        self._drop_components(comps, cc, rng)
        if not any(comps.values()):
            return None

        # value-level augmentation
        comps["street"] = add_street_type(comps["street"], cc, rng)
        if comps["street"]:
            comps["street"] = toggle_abbreviations(recase_value(comps["street"], rng), langs, rng)
        for k in ("city", "district", "name"):
            comps[k] = recase_value(comps[k], rng)
        comps["region"] = format_region(recase_value(comps["region"], rng), cc, rng)
        comps["postcode"] = format_postcode(comps["postcode"], cc, rng)
        if comps["unit"] or (comps["street"] and rng.random() < (0.15 if cc == "US" else 0.07)):
            special = special_unit(cc, rng) if not cjk and rng.random() < 0.5 else None
            comps["unit"] = special or make_unit(comps["unit"], cc, langs, cjk, rng)
        if not cjk:
            comps["house_number"] = decorate_number(comps["house_number"], cc, rng)
        if cjk and comps["house_number"].isdigit() and cc in ("HK", "TW", "MO", "CN") and rng.random() < 0.5:
            comps["house_number"] += "号" if cc == "CN" else "號"
        if comps.get("country"):
            comps["country"] = self._country_name(cc, rng)
        if rng.random() < 0.04:
            keys = [k for k in ("street", "city", "district", "region", "name") if len(comps[k]) > 4]
            if keys:
                k = rng.choice(keys)
                comps[k] = typo(comps[k], rng)

        segments = self._layout(comps, cc, cjk, rng)
        if not segments:
            return None
        if cc in ("IT", "SM") and rng.random() < 0.35 and not any(sg[1] == "region" for sg in segments):
            code = it_province_code(comps)
            ci = next((i for i, sg in enumerate(segments) if sg[1] == "city"), None)
            if code and ci is not None:   # "00186 Roma RM", "Milano (MI)"
                add = [[" ", None], [code, "region"]] if rng.random() < 0.6 else [[" (", None], [code, "region"], [")", None]]
                segments[ci + 1:ci + 1] = add
        if not cjk:
            segments = self._vary_layout(segments, cc, rng)
        segments = self._style(segments, cc, cjk, rng)
        return assemble(segments)

    def _drop_components(self, c, cc, rng):
        if rng.random() < 0.06 and (c["city"] or c["postcode"] or c["region"]):
            c["house_number"] = c["street"] = c["unit"] = ""     # admin-only query
        elif rng.random() < 0.05 and c["street"]:
            for k in ("district", "city", "region", "postcode"):  # street-only query
                c[k] = ""
        if rng.random() > (0.1 if cc in COUNTY_LIKE else 0.45):
            c["district"] = ""
        if rng.random() > 0.65:
            c["postcode"] = ""
        if rng.random() > 0.7:
            c["region"] = ""
        if rng.random() > 0.92:
            c["city"] = ""
        if rng.random() > 0.97:
            c["house_number"] = ""
        c["country"] = "x" if rng.random() < 0.15 else ""
        names = self.names.get(cc)
        if not c["name"] and names and rng.random() < 0.06:
            c["name"] = rng.choice(names)
        elif c["name"] and rng.random() < 0.5:
            c["name"] = ""

    def _country_name(self, cc, rng):
        names, extra = country_names(cc)
        r = rng.random()
        if r < 0.85 or not extra:
            return rng.choice(names) if names else cc
        return rng.choice(extra)

    def _layout(self, comps, cc, cjk, rng):
        tmpl = pick_template(cc, cjk, bool(comps["street"]))
        values, ph_label = {}, {}
        for i, (label, var) in enumerate(COMPONENT_VAR.items()):
            if not comps.get(label) or label == "unit":
                continue
            v = var
            if label == "district" and cc in COUNTY_LIKE and not cjk and "{{{county}}}" in tmpl:
                v = "county"
            ph = chr(PH_BASE + i)
            values[v] = ph
            ph_label[ph] = label
        lines = clean_lines(fill(tmpl, values))
        # place the unit (templates don't have one, except our CJK ones)
        if comps.get("unit"):
            ph = chr(PH_BASE + 63)
            ph_label[ph] = "unit"
            road_ph = next((p for p, l in ph_label.items() if l == "street"), None)
            num_ph = next((p for p, l in ph_label.items() if l == "house_number"), None)
            anchor = [i for i, ln in enumerate(lines) if road_ph and road_ph in ln or num_ph and num_ph in ln]
            if cjk and anchor or cc == "FI" and re.fullmatch(r"[A-H] \d+", comps["unit"]):
                lines[anchor[0] if anchor else 0] = (lines[anchor[0]] + " " + ph) if anchor else ph
            elif anchor:
                i = anchor[0]
                if cc in ("AU", "NZ") and num_ph and rng.random() < 0.35 and lines[i].startswith(num_ph):
                    lines[i] = ph + "/" + lines[i]
                elif rng.random() < 0.2 and cc not in ("US",):
                    lines.insert(i, ph)
                else:
                    lines[i] = lines[i] + rng.choice([" ", ", ", ", "]) + ph
            else:
                lines.insert(0, ph)
        # expand into segments
        segs = []
        for li, line in enumerate(lines):
            if li:
                segs.append(["\n", None])
            buf = ""
            for ch in line:
                if ch in ph_label:
                    if buf:
                        segs.append([buf, None])
                        buf = ""
                    segs.append([comps[ph_label[ch]], ph_label[ch]])
                else:
                    buf += ch
            if buf:
                segs.append([buf, None])
        return segs

    def _vary_layout(self, segs, cc, rng):
        """Layouts the templates never produce but real strings use."""
        sep_re = re.compile(r"^[\s,;\-]*$")
        # "Via Roma 1, 20121, Milano": a comma between postcode and city
        if rng.random() < (0.35 if cc in COMMA_POSTCODE_CC else 0.12):
            for i in range(len(segs) - 2):
                a, mid, b = segs[i], segs[i + 1], segs[i + 2]
                if {a[1], b[1]} == {"postcode", "city"} and mid[1] is None and mid[0] == " ":
                    mid[0] = ", "
                    break
        # "Дупница ул. ... №90": city first
        if rng.random() < (0.4 if cc in CITY_FIRST_CC else 0.04):
            ci = next((i for i, s in enumerate(segs) if s[1] == "city"), None)
            si = next((i for i, s in enumerate(segs) if s[1] in ("street", "house_number")), None)
            if ci is not None and si is not None and ci > si:
                city = segs.pop(ci)
                if ci < len(segs) and segs[ci][1] is None and sep_re.match(segs[ci][0]):
                    segs.pop(ci)
                elif ci - 1 >= 0 and segs[ci - 1][1] is None and sep_re.match(segs[ci - 1][0]):
                    segs.pop(ci - 1)
                while segs and segs[-1][1] is None and sep_re.match(segs[-1][0]):
                    segs.pop()
                segs[:0] = [city, [rng.choice([" ", ", ", "\n"]), None]]
        return segs

    def _style(self, segs, cc, cjk, rng):
        # line separators
        r = rng.random()
        line_sep = ", " if r < 0.7 else " " if r < 0.85 else " - " if r < 0.88 else "; " if r < 0.9 else ","
        drop_commas = rng.random() < 0.15
        nospace = cjk and rng.random() < CJK_NOSPACE_P.get(cc, 0)
        for i, s in enumerate(segs):
            if s[1] is not None:
                continue
            t = s[0].replace("\n", line_sep)
            if drop_commas:
                t = t.replace(",", " ")
            if nospace:
                t = t.strip() if t.strip() else ""
                t = t.replace(", ", "").replace(",", "")
                # never glue a numeric unit onto the house number ("5-57" + "383号室")
                prev_l = segs[i - 1][1] if i > 0 else None
                nxt = segs[i + 1] if i + 1 < len(segs) else None
                if prev_l == "house_number" and nxt and nxt[1] == "unit" and nxt[0][:1].isdigit():
                    t = rng.choice([" ", "-"])
            s[0] = re.sub(r"\s+", " ", t)
        # whole-string casing
        r = rng.random()
        if r < 0.1:
            segs = [[s.lower(), l] for s, l in segs]
        elif r < 0.16:
            segs = [[s.upper(), l] for s, l in segs]
        # occasional trailing/leading noise
        if rng.random() < 0.03:
            segs.append([rng.choice([".", ",", " "]), None])
        return segs


def assemble(segs):
    text, spans, pos = [], [], 0
    for s, label in segs:
        if not s:
            continue
        if label is not None:
            spans.append((pos, pos + len(s), label))
        text.append(s)
        pos += len(s)
    text = "".join(text)
    if not spans:
        return None
    return text, spans


if __name__ == "__main__":
    r = Renderer(seed=0, names_by_country={"US": ["Starbucks", "Joe's Diner"]})
    samples = [
        {"country": "US", "house_number": "1600", "street": "PENNSYLVANIA AVE NW", "city": "Washington", "region": "District of Columbia", "postcode": "20500", "district": "District of Columbia"},
        {"country": "DE", "house_number": "230", "street": "Saarbrückener Straße", "city": "Braunschweig, Stadt", "postcode": "38116", "region": "Niedersachsen"},
        {"country": "JP", "house_number": "315", "street": "大野町", "city": "松江市", "region": "島根県", "postcode": "6900262"},
        {"country": "BR", "house_number": "74", "street": "RUA PERIMETRAL", "city": "Araguaína", "district": "Centro", "region": "TO", "postcode": "77823-380"},
        {"country": "KR", "house_number": "33-1", "street": "봉황로", "city": "경주시", "district": "노서동", "region": "경상북도", "postcode": "38155"},
        {"country": "GR", "house_number": "13", "street": "ÄÇÌÇÔÑÉÏÕ & ÊÁÑÁÏËÇ"},
        {"country": "FR", "house_number": "12a", "street": "Rue des Rosiers", "city": "Abbecourt", "postcode": "60430"},
        {"country": "AU", "house_number": "12", "street": "Haugh Street", "city": "LOVELY BANKS", "region": "VIC", "postcode": "3213", "unit": "4"},
        {"country": "TW", "house_number": "232號", "street": "溪心路", "city": "丸山村", "district": "冬山鄉"},
    ]
    for rec in samples:
        for _ in range(3):
            out = r.render(rec)
            if out:
                text, spans = out
                print(repr(text), " | ", " ".join(f"{l}={text[a:b]!r}" for a, b, l in spans))
