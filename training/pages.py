"""Synthetic page-like documents for training and evaluating the stage-1 finder.

A page is a sequence of blocks (paragraphs, headings, menus, prices, opening hours, URLs,
emails, hard negatives, addresses, phone numbers, sentences with an address or number
inline) joined by newlines or spaces, as text copied from a web page or an email looks.
About a quarter of pages contain no address.

PageGenerator(split).page() returns (text, char_labels, gold) where char_labels has one
character per text character: "." none, "a" address, "p" phone; gold is a list of
(start, end, kind) spans. Addresses come from a built dataset's address rows (train or test
split), negatives from the train or test pools, so test pages share nothing with training.
"""

import glob
import os
import random

import pyarrow.parquet as pq

from negatives import (DATA as NEG_DATA, PREFIXES, TITLE_WORDS, Negatives, ShapeFilter, hard_negative,  # noqa: F401
                       load_pools, synthetic)

ROOT = os.path.join(os.path.dirname(__file__), "..")
DATASET = os.environ.get("ADDRESSPARSER_DATA", os.path.join(ROOT, "data", "dataset-v6"))

NAV = ["Home", "About", "About us", "Shop", "Menu", "Products", "Services", "Blog", "News", "Contact", "Contact us",
       "Careers", "FAQ", "Help", "Login", "Sign in", "Cart", "Locations", "Stores", "Order online", "Gift cards",
       "Accueil", "Contact", "Startseite", "Kontakt", "Inicio", "Contacto", "Chi siamo", "Contatti", "Над нами"]
HEADINGS = ["Contact us", "Visit us", "Find us", "Our locations", "Opening hours", "Get in touch", "About us",
            "Where to find us", "Store details", "Kontakt", "Anfahrt", "Nous contacter", "Accès", "Contacto",
            "Dónde estamos", "Contatti", "Dove siamo", "Контакты", "アクセス", "Location", "Directions", "Hours"]
INFO_LEADS = {"hours": ["Hours:", "Opening hours:", "Open", "Öffnungszeiten:", "Horaires :", "Horario:", "Orari:", ""],
              "url": ["Web:", "Website:", "www:", ""], "email": ["Email:", "E-mail:", "Mail:", "E-Mail:", "Courriel :", ""]}
INLINE = [("Visit us at {a}", "Come see us at {a}", "We're located at {a}", "Our office is at {a}",
           "The event takes place at {a}", "Pick up your order at {a}", "Besuchen Sie uns in {a}",
           "Retrouvez-nous au {a}", "Estamos en {a}", "Ci trovate in {a}", "Send your application to {a}",
           "Meet us at {a}", "Parking is available behind {a}", "Find us at {a}"),
          (". ", "! ", ", ", " – ", " and ", ".\n")]
PHONE_INLINE = ["call us at {p}", "call {p}", "phone {p}", "ring {p}", "text {p}", "rufen Sie {p} an",
                "appelez le {p}", "llame al {p}", "chiamate il {p}", "or call {p}", "Tel. {p}"]


def load_addresses(split, limit):
    """Rendered address strings (with tags) from a built dataset; no negatives or context rows."""
    out = []
    for f in sorted(glob.glob(os.path.join(DATASET, split, "*.parquet"))):
        t = pq.read_table(f, columns=["text", "tags", "source"]).to_pydict()
        for text, tags, src in zip(t["text"], t["tags"], t["source"]):
            if src == "negative" or src.endswith("+context") or not any(c not in ".jJ" for c in tags):
                continue
            # trim to the labelled extent
            a = next(i for i, c in enumerate(tags) if c != ".")
            b = len(tags) - next(i for i, c in enumerate(reversed(tags)) if c != ".")
            out.append(text[a:b])
            if len(out) >= limit:
                return out
    return out


def load_names(split, limit):
    """Venue names (the name label) from a dataset's address rows."""
    out = []
    for f in sorted(glob.glob(os.path.join(DATASET, split, "*.parquet"))):
        t = pq.read_table(f, columns=["text", "tags"]).to_pydict()
        for text, tags in zip(t["text"], t["tags"]):
            if tags[:1] == "A":   # starts with a name span
                end = next((i for i, c in enumerate(tags[1:], 1) if c != "a"), len(tags))
                out.append(text[:end])
                if len(out) >= limit:
                    return out
    return out


def job_block(text, tags):
    """A jobs.py (text, tags) piece -> page pieces: phone components are phones, the extent of
    the other components the address."""
    marks = [None] * len(text)
    idx = [i for i, c in enumerate(tags) if c != "." and c.lower() != "j"]
    # one address per run of components; a long gap or a line break starts the next (store lists)
    for k, i in enumerate(idx):
        marks[i] = "a"
        if k + 1 < len(idx):
            gap = text[i + 1: idx[k + 1]]
            if len(gap) <= 8 and "\n" not in gap:
                for j in range(i + 1, idx[k + 1]):
                    marks[j] = "a"
    for i, c in enumerate(tags):
        if c.lower() == "j":
            marks[i] = "p"
    out, i = [], 0
    while i < len(text):
        j = i
        while j < len(text) and marks[j] == marks[i]:
            j += 1
        out.append((text[i:j], marks[i]))
        i = j
    return out


class PageGenerator:
    def __init__(self, split="train", seed=0, n_addresses=None, p_jobs=0.0):
        self.rng = random.Random(seed)
        self.p_jobs = p_jobs
        self.jobs = None
        if p_jobs:
            from jobs import JobText
            self.jobs = JobText(split, seed=seed + 2, names=load_names("train" if split == "train" else "test", 20_000))
        dsplit = "train" if split == "train" else "test"
        self.addresses = load_addresses(dsplit, n_addresses or (400_000 if split == "train" else 30_000))
        self.real = load_addresses("atp_real_train" if split == "train" else "atp_real_test", 10_000)
        pools = load_pools()
        self.neg = Negatives(pools, split, seed=seed + 1)
        self.pool = pools[split]
        self.sentences = self.pool.get("sentence", [])
        self.langs = [k for k in self.pool if k.startswith("sentence:") and len(self.pool[k]) > 50]
        self.names = [n for n in load_names(dsplit, 20_000)]
        self.shapes = ShapeFilter()

    # ------------------------------------------------------------------ pieces
    def address(self, multiline):
        rng = self.rng
        a = rng.choice(self.real) if self.real and rng.random() < 0.15 else rng.choice(self.addresses)
        if multiline and "\n" not in a and ", " in a and rng.random() < 0.7:
            parts = a.split(", ")
            cut = rng.randrange(1, len(parts)) if len(parts) > 1 else 1
            a = ", ".join(parts[:cut]) + "\n" + ", ".join(parts[cut:]) if rng.random() < 0.5 else "\n".join(parts)
        if not multiline:
            a = a.replace("\n", ", ")
        return a

    def sentence(self):
        pool = self.pool.get(self.lang) or self.sentences
        return self.rng.choice(pool) if pool else "Thank you for visiting."

    def hard(self):
        for _ in range(8):
            h = hard_negative(self.rng, self.sentences)
            if self.shapes.ok(h):
                return h
        return h

    def filler(self):
        rng = self.rng
        k = rng.random()
        if k < 0.35:
            return " ".join(self.sentence() for _ in range(rng.randrange(1, 5)))
        if k < 0.45:
            return rng.choice(HEADINGS + [" ".join(rng.choice(TITLE_WORDS) for _ in range(rng.randrange(1, 4)))])
        if k < 0.52:
            return rng.choice([" | ", " · ", "  ", " / ", " • "]).join(rng.sample(NAV, rng.randrange(3, 7)))
        if k < 0.62:
            kind = rng.choice(["hours", "url", "email"])
            vals = self.pool.get(kind)
            v = rng.choice(vals) if vals else synthetic(rng)
            lead = rng.choice(INFO_LEADS[kind])
            return (lead + " " if lead else "") + v
        if k < 0.72:
            items = [f"{rng.choice(TITLE_WORDS)} {rng.choice(['$', '€', '£', ''])}{rng.randrange(1, 60)}.{rng.randrange(100):02d}"
                     f"{rng.choice(['', ' €', ''])}" for _ in range(rng.randrange(1, 5))]
            return rng.choice([" · ", ", ", " | ", "\n"]).join(items)
        if k < 0.9:
            return self.hard()
        return synthetic(rng)

    # ------------------------------------------------------------------ page
    def page(self, max_chars=2400):
        rng = self.rng
        # one language per page for prose (English more often, as on the web)
        self.lang = "sentence:eng" if rng.random() < 0.35 else (rng.choice(self.langs) if self.langs else "sentence")
        if self.jobs and rng.random() < self.p_jobs:
            return self.job_page(max_chars)
        n_addr = 0 if rng.random() < 0.25 else rng.choice([1, 1, 1, 2, 2, 3, 4])
        n_phone = rng.choice([0, 0, 1, 1, 1, 2, 3])
        n_fill = rng.randrange(2, 16)
        kinds = ["a"] * n_addr + ["p"] * n_phone + ["f"] * n_fill
        rng.shuffle(kinds)
        pieces = []   # (text, kind or None)
        for k in kinds:
            if k == "f":
                pieces.append([(self.filler(), None)])
            elif k == "p":
                t, sp = self.neg.phone_line()
                a, b, _ = sp[0]
                pieces.append([(t[:a], None), (t[a:b], "p"), (t[b:], None)])
            else:
                r = rng.random()
                if r < 0.55:      # address block, maybe with a lead and a phone line under it
                    block = []
                    if rng.random() < 0.3:
                        block.append((rng.choice(PREFIXES) + rng.choice([" ", "\n"]), None))
                    multiline = rng.random() < 0.6
                    if self.names and rng.random() < 0.3:   # business name line, part of the address
                        name = rng.choice(self.names)
                        block.append((name + ("\n" if multiline else ", ") + self.address(multiline), "a"))
                    else:
                        block.append((self.address(multiline), "a"))
                    if rng.random() < 0.35:
                        t, sp = self.neg.phone_line()
                        a, b, _ = sp[0]
                        block += [("\n", None), (t[:a], None), (t[a:b], "p"), (t[b:], None)]
                    pieces.append(block)
                elif r < 0.85:    # inline in a sentence
                    tmpl = rng.choice(INLINE[0])
                    pre, post = tmpl.split("{a}")
                    block = [(pre, None), (self.address(multiline=False), "a"), (post, None)]
                    if rng.random() < 0.4:
                        pt = rng.choice(PHONE_INLINE)
                        ppre, ppost = pt.split("{p}")
                        t, sp = self.neg.phone_line()
                        a, b, _ = sp[0]
                        block += [(rng.choice([", ", " or ", " – ", ". "]) + ppre, None), (t[a:b], "p"), (ppost, None)]
                    block.append((rng.choice(INLINE[1]), None))
                    pieces.append(block)
                else:             # bare address on its own
                    pieces.append([(self.address(multiline=rng.random() < 0.5), "a")])
        return self.assemble(pieces, max_chars)

    def job_page(self, max_chars):
        """One or more job postings (training/jobs.py), maybe with ordinary page text between."""
        rng = self.rng
        self.lang = "sentence:eng"
        pieces, target = [], rng.randrange(300, max_chars)
        while sum(len(t) for b in pieces for t, _ in b) < target:
            for t, g in self.jobs.page_pieces(self.pool.get(self.lang) or self.sentences):
                pieces.append(job_block(t, g))
            if rng.random() < 0.3:
                pieces.append([(self.filler(), None)])
            if rng.random() < 0.2:
                t, sp = self.neg.phone_line()
                a, b, _ = sp[0]
                pieces.append([(t[:a], None), (t[a:b], "p"), (t[b:], None)])
        return self.assemble(pieces, max_chars)

    def assemble(self, pieces, max_chars):
        rng = self.rng
        text, labels, gold = "", [], []
        for i, block in enumerate(pieces):
            if i:
                sep = rng.choice(["\n", "\n", "\n\n", " ", "\n", " · "])
                text += sep
                labels.append("." * len(sep))
            for t, k in block:
                if not t:
                    continue
                if k:
                    gold.append((len(text), len(text) + len(t), "address" if k == "a" else "phone"))
                text += t
                labels.append((k or ".") * len(t))
            if len(text) > max_chars:
                break
        return text, "".join(labels), gold


if __name__ == "__main__":
    g = PageGenerator("test", seed=1, n_addresses=2000)
    for _ in range(3):
        text, labels, gold = g.page()
        print("-" * 60)
        print(text)
        print("gold:", [(text[a:b], k) for a, b, k in gold])
