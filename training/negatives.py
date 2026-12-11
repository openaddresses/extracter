"""Non-address text for training: whole negative strings, and addresses embedded in other text.

Every character of negative text is tagged outside ('.') except phone numbers, which get the
phone label (they are a component, though not an address one), so the model learns to leave it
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


def synthetic_phone(rng):
    d = lambda n: _digits(rng, n)  # noqa: E731
    return rng.choice([
        f"+{rng.randrange(1, 99)} {d(3)} {d(3)} {d(4)}", f"({d(3)}) {d(3)}-{d(4)}", f"{d(3)}-{d(3)}-{d(4)}",
        f"{d(3)}.{d(3)}.{d(4)}", f"+1 {d(3)}-{d(3)}-{d(4)}", f"0{d(2)} {d(8)}", f"+49 {d(2)} {d(7)}",
        f"0{d(1)} {d(2)} {d(2)} {d(2)} {d(2)}", f"+33 {d(1)} {d(2)} {d(2)} {d(2)} {d(2)}",
        f"+44 (0){d(2)} {d(4)} {d(4)}", f"0{d(4)} {d(6)}", f"+7 {d(3)} {d(3)}-{d(2)}-{d(2)}",
        f"8 ({d(3)}) {d(3)}-{d(2)}-{d(2)}", f"0{d(2)}-{d(4)}-{d(4)}", f"+81 {d(2)}-{d(4)}-{d(4)}",
        f"+39 0{d(2)} {d(7)}", f"+34 {d(3)} {d(3)} {d(3)}", f"+61 {d(1)} {d(4)} {d(4)}", f"1-800-{d(3)}-{d(4)}",
        f"0800 {d(3)} {d(3)}", f"+55 {d(2)} {d(5)}-{d(4)}", f"+91 {d(5)} {d(5)}",
    ])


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
    if k in (10, 11):   # phone formats live in synthetic_phone (tagged as phone, not outside)
        return f"{rng.randrange(1, 60)} min"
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
        """(text, is_phone)"""
        rng = self.rng
        if self.kinds and rng.random() < 0.65:
            kind = rng.choice(self.kinds)
            return rng.choice(self.pool[kind]), kind == "phone"
        if rng.random() < 0.12:
            return synthetic_phone(rng), True
        t = synthetic(rng)
        return t, False

    def _join(self, pieces):
        """pieces: [(text, is_phone)] -> (text, phone spans)"""
        out, spans = "", []
        for t, phone in pieces:
            if phone:
                spans.append((len(out), len(out) + len(t), "phone"))
            out += t
        return out, spans

    def pure(self):
        """A whole string with no address in it (one to three snippets); returns (text, spans)."""
        rng = self.rng
        sep = rng.choice(SEPARATORS[:4])
        pieces = []
        for i in range(1 if rng.random() < 0.7 else rng.randrange(2, 4)):
            if i:
                pieces.append((sep, False))
            pieces.append(self.snippet())
        text, spans = self._join(pieces)
        return text[:200], [sp for sp in spans if sp[1] <= 200]

    def embed(self, text, spans):
        """Surround an address with non-address text; returns (text, spans) with spans shifted."""
        rng = self.rng
        before = []
        r = rng.random()
        if r < 0.45:
            before = [(rng.choice(PREFIXES) + " ", False)]
        elif r < 0.7:
            before = [self.snippet(), (rng.choice(SEPARATORS), False)]
        after = []
        if rng.random() < 0.65 or not before:
            after.append((rng.choice(SEPARATORS), False))
            if rng.random() < 0.5:
                after.append((rng.choice(SUFFIX_LEADS) + " ", False))
            after.append(self.snippet())
        if rng.random() < 0.3:
            after += [(rng.choice(SEPARATORS), False), self.snippet()]
        pre, pre_spans = self._join(before)
        post, post_spans = self._join(after)
        shift, tail = len(pre), len(pre) + len(text)
        out = pre + text + post
        spans = pre_spans + [(a + shift, b + shift, l) for a, b, l in spans] + \
            [(a + tail, b + tail, l) for a, b, l in post_spans]
        return out[:240], [sp for sp in spans if sp[1] <= 240]


# ---------------------------------------------------------------------------------------
# Hard negatives: short non-address text that contains numbers and capitalised words, the
# shape the model otherwise mistakes for an address fragment ("Episode 4 starts at 9").

# nouns that are commonly followed by a number outside addresses (several languages)
COUNTED = [
    "Version", "Release", "Build", "Patch", "Update", "Chapter", "Page", "Step", "Lesson", "Episode",
    "Season", "Volume", "Issue", "Round", "Game", "Match", "Week", "Day", "Year", "Quarter", "Q",     "Item", "Order", "Invoice", "Ticket", "Case", "Bug", "Task", "Error", "Code", "Exam", "Test", "Question", "Table",
    "Seat", "Row", "Gate", "Bus", "Train", "Flight", "Car", "Team", "Player",
    "Group", "Class", "Grade", "Size", "Model", "Batch", "Shift", "Slide", "Figure", "Fig.", "Note", "Tip",
    "Server", "Node", "Port", "Channel", "Account", "Slot", "Hole", "Lap", "Day", "Kapitel", "Seite",
    "Woche", "Spiel", "Runde", "Klasse", "Gruppe", "Tisch", "Bestellung", "Rechnung", "Fehler",
    "Chapitre", "Partie", "Semaine", "Commande", "Facture", "Erreur", "Capítulo", "Página",
    "Semana", "Mesa", "Pedido", "Factura", "Capitolo", "Pagina", "Settimana", "Tavolo",
    "Hoofdstuk", "Pagina", "Week", "Rozdział", "Strona", "Tydzień", "Глава", "Страница", "Неделя", "Заказ", "Ошибка", "Bölüm", "Sayfa", "Hafta", "Kapitola", "Strana", "Luku", "Sivu", "Viikko", "Kapittel",
]
# words that sit around numbers in non-address text
GLUE = {
    "en": ["is", "was", "will be", "has", "starts at", "ends at", "at", "on", "until", "by", "for", "left", "late",
           "closed", "open", "done", "released", "cancelled", "delayed", "unlocked", "completed", "attached", "won",
           "lost", "in stock", "minutes", "hours", "days", "items", "people", "points", "percent", "off", "only",
           "please", "today", "tomorrow", "tonight", "now", "again", "per person", "each", "total", "remaining"],
    "de": ["ist", "war", "wird", "um", "bis", "ab", "am", "für", "Uhr", "Minuten", "Stunden", "Tage", "Stück",
           "Punkte", "Prozent", "heute", "morgen", "fertig", "abgesagt", "verspätet", "frei", "noch", "nur"],
    "fr": ["est", "était", "sera", "à", "jusqu'à", "dès", "le", "pour", "minutes", "heures", "jours", "pièces",
           "points", "pour cent", "aujourd'hui", "demain", "terminé", "annulé", "en retard", "libre", "encore"],
    "es": ["es", "era", "será", "a las", "hasta", "desde", "el", "para", "minutos", "horas", "días", "unidades",
           "puntos", "por ciento", "hoy", "mañana", "listo", "cancelado", "retrasado", "libre", "solo"],
    "it": ["è", "era", "sarà", "alle", "fino a", "dal", "per", "minuti", "ore", "giorni", "pezzi", "punti",
           "per cento", "oggi", "domani", "pronto", "annullato", "in ritardo", "libero", "solo"],
    "ru": ["в", "до", "с", "на", "минут", "часов", "дней", "штук", "очков", "процентов", "сегодня", "завтра",
           "готово", "отменён", "опаздывает", "свободно", "только"],
}
DAYS = ["Monday", "Tuesday", "Wednesday", "Thursday", "Friday", "Saturday", "Sunday", "Montag", "Dienstag",
        "Freitag", "Samstag", "lundi", "mardi", "vendredi", "samedi", "lunes", "martes", "viernes", "sábado",
        "lunedì", "venerdì", "понедельник", "пятницу", "January", "March", "June", "October", "December"]
TITLE_WORDS = ["The", "A", "Long", "Last", "First", "New", "Old", "Winter", "Summer", "Night", "Day", "Return",
               "Rise", "Fall", "Road", "Home", "House", "Story", "Secret", "Garden", "Light", "Dark", "Great",
               "Little", "King", "Queen", "War", "Peace", "End", "Beginning", "Lost", "Found", "River", "Fire"]


def number_like(rng):
    """A number as it appears in ordinary (non-address) text. Shapes that are common in
    addresses (ranges like 12-14, 3/7, ordinals like 25. or 1º, "No. 5", "#5", short
    alphanumeric codes, spaced digit groups like 403 00) are deliberately excluded:
    teaching the model those are "outside" costs parsing accuracy."""
    k = rng.randrange(9)
    n = rng.choice([rng.randrange(1, 13), rng.randrange(1, 100), rng.randrange(1, 2000)])
    if k == 0:
        return f"{n}.{rng.randrange(100):02d}"                                    # price / decimal
    if k == 1:
        return f"{rng.randrange(24)}:{rng.choice(['00', '15', '30', '45', f'{rng.randrange(60):02d}'])}"  # time
    if k == 2:
        return f"{rng.randrange(1, 13)}{rng.choice(['am', 'pm', ' am', ' pm', 'h30', 'h12'])}"
    if k == 3:
        return ".".join(str(rng.randrange(0, 20)) for _ in range(3))             # version x.y.z
    if k == 4:
        return f"{n}{rng.choice(['%', ' %', 'x', ' kg', ' km', ' min', 'GB', ' MB', '€', ' €', ' USD', ' euro'])}"
    if k == 5:
        return rng.choice(["$", "€", "£", "v"]) + str(n)
    if k == 6:   # long tracking / serial codes only (short ones look like postcodes)
        return "".join(rng.choice("ABCDEFGHJKLMNPRSTUVWXYZ0123456789") for _ in range(rng.randrange(11, 20)))
    if k == 7:
        return f"{rng.randrange(1, 10)},{rng.randrange(1000):03d}.{rng.randrange(100):02d}"   # 1,234.56
    return str(n)


def _cap(w):
    return w[:1].upper() + w[1:]


def hard_negative(rng, sentences=()):
    """One piece of short non-address text with numbers and/or capitalised words."""
    k = rng.random()
    if sentences and k < 0.4:
        # an everyday sentence with a number inserted or substituted
        words = rng.choice(sentences).split()[:12]
        if len(words) > 1 and rng.random() < 0.5:
            words[rng.randrange(len(words))] = number_like(rng)
        else:
            words.insert(rng.randrange(len(words) + 1), number_like(rng))
        if rng.random() < 0.25:
            words.insert(rng.randrange(len(words) + 1), number_like(rng))
        if rng.random() < 0.2:
            words = [_cap(w) for w in words]
        return " ".join(words)
    if k < 0.75:
        # noun + number + a few words: "Episode 4 starts at 9", "Runde 2 ab Samstag"
        lang = rng.choice(list(GLUE))
        parts = [rng.choice(COUNTED), number_like(rng) if rng.random() < .5 else str(rng.randrange(1, 300))]
        for _ in range(rng.randrange(1, 5)):
            r = rng.random()
            parts.append(rng.choice(GLUE[lang]) if r < 0.6 else rng.choice(DAYS) if r < 0.75 else number_like(rng))
        if rng.random() < 0.3:
            parts = parts[1:] + parts[:1] if rng.random() < .5 else [rng.choice(GLUE[lang])] + parts
        sep = rng.choice([" ", " ", " ", ": ", ", "])
        return parts[0] + " " + parts[1] + sep + " ".join(parts[2:])
    if k < 0.87:
        # headings: "Chapter 7: The Long Winter", "Season 2 Episode 5"
        head = f"{rng.choice(COUNTED)} {number_like(rng) if rng.random() < .3 else rng.randrange(1, 40)}"
        if rng.random() < 0.3:
            head += f" {rng.choice(COUNTED)} {rng.randrange(1, 40)}"
        title = " ".join(rng.choice(TITLE_WORDS) for _ in range(rng.randrange(1, 5)))
        return head + rng.choice([": ", " - ", " – ", ". ", " "]) + title
    if k < 0.94 and sentences:
        # a short sentence fragment in title case, no numbers ("I Love Pizza")
        words = rng.choice(sentences).split()[: rng.randrange(2, 6)]
        return " ".join(_cap(w) for w in words) if rng.random() < .5 else " ".join(words)
    # bare number-ish text; never a plain integer, which may be a house number or postcode
    while True:
        out = " ".join(number_like(rng) for _ in range(rng.randrange(1, 4)))
        if not out.replace(" ", "").isdigit():
            return out
