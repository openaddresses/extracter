"""Non-address text for training: whole negative strings, and addresses embedded in other text.

Every character of negative text is tagged outside ('.'), so the model learns to leave it
out of components, and the string-level address score learns that a string with no tagged
component is not an address.

Pools come from training/extract_negatives.py (ATP phone/hours/url/email, Tatoeba
sentences); this module adds synthetic junk. Pools are split by a hash of the text so test
negatives never appear in training.
"""

import gzip
import hashlib
import json
import os
import random
import string

DATA = os.path.join(os.path.dirname(__file__), "..", "data", "negatives")

# lead-ins and connectors that surround addresses in real text
PREFIXES = [
    "Address:", "Our address:", "Visit us at", "Find us at", "Located at", "Ship to:", "Deliver to:",
    "Mailing address:", "Send to", "Meet me at", "We moved to", "Store location:", "Location:", "Head office:",
    "Adresse :", "Adresse:", "Anschrift:", "Besuchen Sie uns:", "Dirección:", "Direccion:", "Indirizzo:",
    "Endereço:", "Adres:", "Adresa:", "Osoite:", "Adresse", "Адрес:", "Адреса:", "Адрес на доставка:",
    "住所：", "所在地：", "地址：", "주소:", "Địa chỉ:", "Alamat:", "Διεύθυνση:", "Adres dostawy:", "Cím:",
    "العنوان:", "כתובת:", "ที่อยู่:",
]
SUFFIX_LEADS = ["Tel:", "Tel.", "Phone:", "Ph:", "Call", "Fax:", "Telefon:", "Tél. :", "Teléfono:", "Тел.:",
                "電話：", "Email:", "E-mail:", "Web:", "Open", "Hours:", "Öffnungszeiten:", "Horaires :", "Horario:"]
SEPARATORS = [", ", " - ", ". ", " | ", "\n", "; ", " – ", " · ", " "]
WORDS = ["lorem", "ipsum", "dolor", "sit", "amet", "test", "hello", "thanks", "please", "asap", "ok", "lol",
         "urgent", "sample", "foo", "bar", "baz", "todo", "fixme", "n/a", "tbd", "none", "null", "unknown"]


def _bucket(text):
    return hashlib.blake2b(text.encode(), digest_size=4).digest()[0] % 20


def load_pools():
    """{"train": {kind: [text]}, "test": {kind: [text]}} from the extracted files."""
    pools = {"train": {}, "test": {}}
    for name in ("atp.jsonl.gz", "tatoeba.jsonl.gz"):
        path = os.path.join(DATA, name)
        if not os.path.exists(path):
            continue
        with gzip.open(path, "rt", encoding="utf-8") as f:
            for line in f:
                r = json.loads(line)
                split = "test" if _bucket(r["text"]) == 0 else "train"
                pools[split].setdefault(r["kind"], []).append(r["text"])
    return pools


def _digits(rng, n):
    return "".join(rng.choice(string.digits) for _ in range(n))


def synthetic(rng):
    """One piece of synthetic non-address text."""
    k = rng.randrange(16)
    if k == 0:
        cur = rng.choice(["$", "€", "£", "¥", "R$", "CHF ", ""])
        amt = f"{rng.randrange(1, 9999)}{rng.choice(['.', ','])}{rng.randrange(100):02d}"
        return rng.choice([cur + amt, amt + " " + rng.choice(["€", "zł", "kr", "Kč", "руб.", "USD"])])
    if k == 1:
        return rng.choice(["Order", "Order #", "Invoice", "Ticket", "Ref:", "Bestellung", "Commande n°", "Pedido"]) + \
            rng.choice([" ", ""]) + rng.choice(["", "A", "INV-", "2024-"]) + _digits(rng, rng.randrange(4, 9))
    if k == 2:
        y, m, d = rng.randrange(1990, 2031), rng.randrange(1, 13), rng.randrange(1, 29)
        return rng.choice([f"{y}-{m:02d}-{d:02d}", f"{d:02d}/{m:02d}/{y}", f"{m}/{d}/{y}", f"{d}.{m}.{y}",
                           f"{['Jan','Feb','Mar','Apr','May','Jun','Jul','Aug','Sep','Oct','Nov','Dec'][m-1]} {d}, {y}"])
    if k == 3:
        user = "".join(rng.choice(string.ascii_lowercase) for _ in range(rng.randrange(3, 10)))
        return f"{user}{rng.choice(['', '.', '_'])}{rng.randrange(100) if rng.random() < .4 else ''}@" + \
            rng.choice(["gmail.com", "example.org", "mail.ru", "web.de", "yahoo.co.jp", "outlook.com"])
    if k == 4:
        host = "".join(rng.choice(string.ascii_lowercase) for _ in range(rng.randrange(4, 12)))
        return rng.choice(["https://", "http://", "www.", ""]) + host + rng.choice([".com", ".de", ".co.uk", ".fr", ".io"]) + \
            rng.choice(["", "/", "/about", "/contact", "/stores?id=" + _digits(rng, 4)])
    if k == 5:
        n = rng.randrange(1, 5)
        return " ".join("".join(rng.choice(string.ascii_letters) for _ in range(rng.randrange(2, 8))) for _ in range(n))
    if k == 6:
        return " ".join(rng.choice(WORDS) for _ in range(rng.randrange(1, 6)))
    if k == 7:
        return rng.choice(["SKU", "Item", "Art.-Nr.", "Model", "Part", "Serial"]) + " " + \
            "".join(rng.choice(string.ascii_uppercase + string.digits) for _ in range(rng.randrange(5, 11)))
    if k == 8:
        return f"{rng.uniform(-90, 90):.{rng.randrange(3, 7)}f}, {rng.uniform(-180, 180):.{rng.randrange(3, 7)}f}"
    if k == 9:
        return f"{rng.randrange(1, 12)}{rng.choice(['am', ' AM', ':00', 'h'])} - {rng.randrange(1, 12)}{rng.choice(['pm', ' PM', ':30', 'h'])}"
    if k == 10:
        return f"+{rng.randrange(1, 99)} {_digits(rng, 3)} {_digits(rng, 3)} {_digits(rng, 4)}"
    if k == 11:
        return f"({_digits(rng, 3)}) {_digits(rng, 3)}-{_digits(rng, 4)}"
    if k == 12:
        return rng.choice(["#", "@"]) + "".join(rng.choice(string.ascii_lowercase) for _ in range(rng.randrange(4, 12)))
    if k == 13:
        return f"{rng.randrange(1, 100)}%" + rng.choice(["", " off", " discount", " Rabatt"])
    if k == 14:
        return "".join(rng.choice("qwertyuiopasdfghjklzxcvbnm") for _ in range(rng.randrange(4, 14)))
    return rng.choice(["N/A", "n/a", "TBD", "none", "-", "?", "...", "unknown", "null", "test", "Test 123", "xxx", "asdf"])


class Negatives:
    def __init__(self, pools, split="train", seed=0):
        self.pool = pools.get(split, {})
        self.kinds = [k for k, v in self.pool.items() if v]
        self.rng = random.Random(seed)

    def snippet(self):
        rng = self.rng
        if self.kinds and rng.random() < 0.65:
            kind = rng.choice(self.kinds)
            return rng.choice(self.pool[kind])
        return synthetic(rng)

    def pure(self):
        """A whole string with no address in it (one to three snippets)."""
        rng = self.rng
        parts = [self.snippet() for _ in range(1 if rng.random() < 0.7 else rng.randrange(2, 4))]
        text = rng.choice(SEPARATORS[:4]).join(parts)
        return text[:200]

    def embed(self, text, spans):
        """Surround an address with non-address text; returns (text, spans) with spans shifted."""
        rng = self.rng
        before = ""
        r = rng.random()
        if r < 0.45:
            before = rng.choice(PREFIXES) + " "
        elif r < 0.7:
            before = self.snippet() + rng.choice(SEPARATORS)
        after = ""
        if rng.random() < 0.65 or not before:
            lead = rng.choice(SUFFIX_LEADS) + " " if rng.random() < 0.5 else ""
            after = rng.choice(SEPARATORS) + lead + self.snippet()
        if rng.random() < 0.3:
            after += rng.choice(SEPARATORS) + self.snippet()
        shift = len(before)
        out = before + text + after
        return out[:240], [(a + shift, b + shift, l) for a, b, l in spans if b + shift <= 240]
