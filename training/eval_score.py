"""Evaluate the address score and whether parsing leaves non-address text out.

Uses the held-out score_test split (addresses, addresses embedded in other text, and pure
non-address text, all from test-only pools) plus a hand-written set of tricky inputs.

Usage: uv run python training/eval_score.py checkpoints/tok-v4/model.bin [--data data/dataset-v4]
"""

import argparse
import collections
import os
import sys

sys.path[:0] = [os.path.dirname(__file__), os.path.join(os.path.dirname(__file__), "..", "src")]
from addressparser_native import Parser  # noqa: E402
from evaluate import as_counter, spans_from_tags  # noqa: E402
from train import load_split  # noqa: E402

# (text, contains an address?) — hand-written, never used in training
TRICKY = [
    ("hello, how are you doing today?", False), ("The quick brown fox jumps over the lazy dog", False),
    ("Call me at 555-123-4567 after 5pm", False), ("Open Mon-Fri 9am-5pm", False),
    ("https://example.com/about", False), ("I love pizza", False), ("asdf qwer zxcv", False),
    ("Order #12345 shipped", False), ("Meeting moved to Thursday at 3", False), ("Total: $42.50", False),
    ("jane.doe@example.com", False), ("Lorem ipsum dolor sit amet", False), ("Bitte rufen Sie mich zurück", False),
    ("Merci beaucoup pour votre aide", False), ("今日はいい天気ですね", False), ("Спасибо за покупку!", False),
    ("Room 12 is booked until Friday", False), ("Version 2.3.1 released", False), ("10 items in your cart", False),
    ("Flight BA 286 departs 10:40", False),
    ("1600 Pennsylvania Ave NW, Washington, DC 20500", True), ("Flat 3, 221B Baker St, London NW1 6XE", True),
    ("Saarbrückener Str. 230, 38116 Braunschweig", True), ("東京都千代田区千代田1-1", True),
    ("Via Roma 15, 00184 Roma", True), ("ул. Тверская, 7, Москва, 125009", True),
    ("Visit us at 12 Main St, Springfield! Open 9-5", True), ("Ship to: 4 Rue de Rivoli, 75004 Paris. Tel 01 23 45 67 89", True),
    ("Main Street", True), ("Paris", True), ("90210", True), ("Apt 4B", True),
]

# A second hand-written set, written before the hard-negative templates in negatives.py and
# never used to design them: the honest check that those templates generalise.
TRICKY2 = [
    ("Lunch with Sarah on Tuesday at noon", False), ("Your package will arrive in 3 days", False),
    ("Bus 42 is running 10 minutes late", False), ("Python 3.12 adds faster startup", False),
    ("Subtotal 19.99 plus tax", False), ("Chapter 7: The Long Winter", False), ("Page 4 of 12", False),
    ("Seat 14C, boarding at 9:15", False), ("Pick up 2 dozen eggs and milk", False),
    ("Server 3 restarted at 04:00 UTC", False), ("We won 3-1 against the Tigers", False),
    ("Dinner for 4 at 7pm, Friday", False), ("Patch notes for build 1042", False),
    ("Meine Bestellung 4711 ist noch nicht da", False), ("Le train de 8h12 est annulé", False),
    ("Hemos vendido 25 entradas hoy", False), ("Il prezzo è 12 euro al chilo", False),
    ("Zimmer 5 ist frei ab Montag", False), ("Встреча в 15:00 во вторник", False),
    ("会議は3時からです", False), ("Kup 2 litry mleka", False), ("Happy 30th birthday, Tom!", False),
    ("Error 404: page not found", False), ("Level 3 unlocked", False), ("Only 5 left in stock", False),
    ("Monday 9 to 5, Saturday 10 to 2", False), ("Tracking number 1Z999AA10123456784", False),
    ("Thanks again for the help yesterday", False), ("Size 10 in blue please", False),
    ("Week 23 report attached", False),
    ("742 Evergreen Terrace, Springfield", True), ("Rue du Marché 12, 1000 Bruxelles", True),
    ("Kungsgatan 4, 111 43 Stockholm", True), ("Calle Mayor 5, 28013 Madrid", True),
    ("Unit 5, 10 High Street, Oxford OX1 4AA", True), ("PO Box 1234, Anchorage AK 99501", True),
    ("Suite 200, 500 Market St, San Francisco", True), ("Room 12, Building 3, 1 Science Park Rd", True),
    ("Please deliver to 27 Oak Lane, Leeds LS6 2AB, thanks!", True),
    ("Our new office: Neue Straße 8, 10117 Berlin. See you there", True),
    ("Berlin", True), ("Oak Lane", True), ("SW1A 1AA", True), ("Floor 3", True), ("12 Main St", True),
]

# (text, expected phone values) — hand-written
PHONES = [
    ("Visit us at 12 Main St, Springfield! Call 555-0100", ["555-0100"]),
    ("Call 555-123-4567", ["555-123-4567"]),
    ("Joe's Pizza, 221 Main St, Boston MA 02110, (617) 555-0134", ["(617) 555-0134"]),
    ("Ship to: 4 Rue de Rivoli, 75004 Paris. Tel 01 23 45 67 89", ["01 23 45 67 89"]),
    ("Tel: 030 1234567 - 030 7654321", ["030 1234567", "030 7654321"]),
    ("Hauptstraße 5, 10115 Berlin, Telefon +49 30 9876543", ["+49 30 9876543"]),
    ("Ring me on 07700 900123 when you're outside", ["07700 900123"]),
    ("Reservations: +33 1 42 68 53 00", ["+33 1 42 68 53 00"]),
    ("WhatsApp +55 11 98765-4321", ["+55 11 98765-4321"]),
    ("1600 Pennsylvania Ave NW, Washington, DC 20500", []),
    ("Order #12345 shipped", []),
]


def check_phones(p):
    print("\nphone numbers (hand-written):")
    right = 0
    for text, want in PHONES:
        got = [c[1] for c in p.parse(text) if c[0] == "phone"]
        ok = got == want
        right += ok
        print(f"  {'ok ' if ok else 'BAD'} {text!r:62s} {got}")
    print(f"  {right}/{len(PHONES)} right")


def check_set(p, name, items):
    print(f"\n{name}:")
    right = 0
    for text, pos in items:
        s = p.address_score(text)
        ok = (s >= 0.5) == pos
        right += ok
        print(f"  {'ok ' if ok else 'BAD'} {s:.3f} {'addr' if pos else 'not '}  {text!r:58s} {p.parse(text)}")
    neg = [t for t, pos in items if not pos]
    fp = sum(p.address_score(t) >= 0.5 for t in neg)
    fn = sum(p.address_score(t) < 0.5 for t, pos in items if pos)
    print(f"  {right}/{len(items)} right at 0.5 ({fp}/{len(neg)} non-addresses flagged, {fn} addresses missed)")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("model")
    ap.add_argument("--data")
    args = ap.parse_args()
    p = Parser(args.model)
    if not p.has_score:
        sys.exit("this model has no address-score head")

    rows = load_split("score_test", columns=("text", "tags", "source"), data=args.data)
    groups = collections.defaultdict(list)  # kind -> [(score, positive)]
    exact = collections.Counter()
    total = collections.Counter()
    phone = collections.Counter()   # gold phone spans found exactly / missed; predicted phones that are wrong
    for text, tags, src in zip(rows["text"], rows["tags"], rows["source"]):
        pos = any(c not in ".jJ" for c in tags)   # j = phone, which is not an address component
        kind = "negative" if src == "negative" else "embedded" if src.endswith("+context") else "address"
        s = p.address_score(text)
        groups[kind].append((s, pos))
        total[kind] += 1
        pred = p.parse(text)
        gold = spans_from_tags(text, tags)
        exact[kind] += as_counter(pred) == as_counter(gold)
        gp = as_counter([x for x in gold if x[0] == "phone"])
        pp = as_counter([x for x in pred if x[0] == "phone"])
        phone["gold"] += sum(gp.values())
        phone["found"] += sum((gp & pp).values())
        phone["predicted"] += sum(pp.values())

    allp = [s for g in groups.values() for s, pos in g if pos]
    alln = [s for g in groups.values() for s, pos in g if not pos]
    order = sorted([(s, 1) for s in allp] + [(s, 0) for s in alln])
    rank = sum(i + 1 for i, (_, l) in enumerate(order) if l)
    auc = (rank - len(allp) * (len(allp) + 1) / 2) / (len(allp) * len(alln))
    print(f"score_test: {len(allp)} with an address, {len(alln)} without; AUC {auc:.4f}\n")
    print("components exactly right (non-address text must be left out):")
    for k in ("address", "embedded", "negative"):
        print(f"  {k:9s} {exact[k] / max(1, total[k]):.3f}  (n={total[k]})")
    if phone["gold"]:
        print(f"\nphone numbers: {phone['found'] / phone['gold']:.3f} of {phone['gold']} found exactly, "
              f"{phone['found'] / max(1, phone['predicted']):.3f} of {phone['predicted']} predicted phones right")
    print("\nthreshold  precision  recall  false-positive rate  | addresses  embedded  negatives flagged")
    for th in (0.1, 0.3, 0.5, 0.7, 0.9, 0.95):
        tp = sum(s >= th for s in allp)
        fp = sum(s >= th for s in alln)
        rate = {k: sum(s >= th for s, _ in g) / max(1, len(g)) for k, g in groups.items()}
        print(f"  {th:4.2f}     {tp / max(1, tp + fp):.4f}    {tp / len(allp):.4f}   {fp / len(alln):.4f}"
              f"               |  {rate.get('address', 0):.3f}      {rate.get('embedded', 0):.3f}     {rate.get('negative', 0):.3f}")

    check_set(p, "hand-written inputs (set 1)", TRICKY)
    check_set(p, "hand-written inputs (set 2, held out from template design)", TRICKY2)
    if "phone" in p.labels():
        check_phones(p)


if __name__ == "__main__":
    main()
