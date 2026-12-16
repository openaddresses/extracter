# addressparser

A small, fast, multilingual address parser trained on [OpenAddresses](https://openaddresses.io)
and [All the Places](https://alltheplaces.xyz) data.

```
"1600 Pennsylvania Ave, Washington, DC"
  -> house_number=1600, street=Pennsylvania Ave, city=Washington, region=DC
```

Labels: `name`, `house_number`, `street`, `unit`, `district`, `city`, `region`, `postcode`,
`country`, and `phone`. A phone number is extracted as a component but doesn't count as an
address for the address score.

The goal is to match or beat [libpostal](https://github.com/openvenues/libpostal) on accuracy
while being far smaller (libpostal's parser model alone is 1.7 GB) and faster. The model is
an 18 MB file and parses an address in about 50–60 µs on one CPU core.

It also tells you whether text is an address at all. Words that aren't part of an address
(greetings, opening hours, URLs) are left out of the result, phone numbers come out as their
own `phone` component, and an **address score** gives the probability that a string contains
an address.

```
"Visit us at 12 Main St, Springfield! Open 9-5"
  -> house_number=12, street=Main St, city=Springfield                     address score 1.00
"Joe's Pizza, 221 Main St, Boston MA 02110, (617) 555-0134"
  -> name=Joe's Pizza, house_number=221, street=Main St, city=Boston,
     region=MA, postcode=02110, phone=(617) 555-0134                       address score 1.00
"hello, how are you doing today?"
  -> (nothing)                                                             address score 0.00
```

It can also find every address and phone number in a long text such as a web page, an email
or a pasted document, and parse each one: see [Extracting from long text](#extracting-from-long-text).

Try it in the browser at <https://openaddresses.github.io/extracter/>, or download the model:

```sh
mkdir -p ~/.local/share/addressparser
curl -L -o ~/.local/share/addressparser/model.bin https://openaddresses.github.io/extracter/model.bin
```

## Results

Exact-match rate (every component right), native runtime:

| | tok-v4 | tok-v5 | tok-v7 | tok-v8 | tok-v11 (published) |
|---|---|---|---|---|---|
| Gold set (60 hand-labeled messy addresses) | **0.867** | 0.850 | 0.817 | **0.867** | **0.867** |
| Real ATP `addr:full` strings, held-out spiders | 0.909 | 0.894 | 0.911 | **0.918** | 0.915 |
| Held-out synthetic test, 76 countries (v6 set) | **0.878** | n/a | n/a | 0.874 | 0.872 |
| Hand-written tricky non-addresses flagged (set 2, of 30) | 25 | **2** | 3 | 5 | 3 |
| Hand-written addresses and fragments missed (set 2, of 15) | 0 | 0 | 0 | 0 | 0 |
| Hand-written phone cases right (of 11) | n/a | n/a | 8 | **10** | **10** |
| Generated job-posting text parsed exactly (`training/eval_jobs.py`) | | | | 0.140 | **0.889** |

- tok-v4: the first model with an address score.
- tok-v5: tok-v4 fine-tuned on hard negatives (short text with numbers). Its negatives
  included address-like shapes (postcode-like codes, ordinals, `3/7`), which cost parsing
  accuracy.
- tok-v7: tok-v4 fine-tuned with those shapes removed and a new `phone` label.
- tok-v8: tok-v4 fine-tuned on tok-v7's data plus:
  - Spanish/Portuguese, French and Italian unit styles (`3º B`, `Bât. B Esc. 2`, `Scala B Int. 7`);
  - Italian province codes (`Roma RM`);
  - phone numbers after lead words (`Call 555-0100`) and in short local formats;
  - a filter that drops generated negatives containing token shapes far more common in
    addresses than in ordinary text.

  It parses best of all, at the cost of slightly weaker rejection of tricky non-addresses
  than tok-v5 and tok-v7.
- tok-v11: tok-v8 fine-tuned with job-posting and store-listing text mixed in
  (`training/jobs.py`): addresses after template fields (`Work Location:`, `Job Schedule Full
  time Locations`) or before them (`Schedule: Days`, `Benefits include`), store numbers and
  brands around an address (`6082 - Bristol - …`, `Store #1234 -`), coded site strings
  (`US-CA-GOLETA-H01 ~ 6380 Hollister Ave ~ BLDG H01`), a city and state named in prose, and
  negatives: template field runs, comma and bullet lists, counts and money, hospital unit names
  (`8 W Medical Surgical`). Ordinary parsing is within 0.3 points of tok-v8.
  **tok-v11 is the model served at the download link**, together with the finder-v5 finder that
  `extract()` uses (see [Extracting from long text](#extracting-from-long-text)).

### Autocomplete

For a search box that parses an address while it is typed, use the autocomplete model,
`model-autocomplete.bin` (<https://openaddresses.github.io/extracter/model-autocomplete.bin>).
It is tok-v11 fine-tuned with 30% of the training addresses cut short at a word end, after the
separator that follows a word, or part-way into a word (`training/train_tok.py --prefix-frac`),
and no finder. `training/eval_autocomplete.py` cuts held-out addresses every way and scores each cut
against the full address's labels clipped to it ("exact": every component right; the last word
being typed can legitimately be a street or a city, so 1.0 isn't reachable):

| Cut addresses, exact match | tok-v11 (`model.bin`) | tok-v12 (`model-autocomplete.bin`) |
|---|---|---|
| Real ATP strings, all cuts | 0.773 | **0.884** |
| Real ATP strings, part-way into a word | 0.622 | **0.859** |
| Synthetic test, all cuts | 0.749 | **0.801** |
| Synthetic test, part-way into a word | 0.526 | **0.689** |
| Whole addresses: gold set / synthetic test / real ATP | **0.867** / **0.872** / 0.915 | 0.850 / 0.864 / 0.915 |
| Generated job-posting text, parsed exactly | 0.889 | **0.910** |

It is the better parser for short, partial input, but not for finding addresses in long text.
A number followed by words is a good partial address, so on prose it reports a few more
look-alikes (`2024 Joe's Pizza`, `HRB 123456`, a comma list of tasks): on the hand-written pages
extraction precision falls from 0.92 to 0.80, and with the finder the hand-written job pages
from 1.00 to 0.94. That is why `model.bin`, which `extract()` uses, stays tok-v11 + finder-v5.

## How it works

1. **Sample OpenAddresses.** `training/sample_global.py` reads the global OA collection
   (`collection-global-processed.parquet`, ~660M addresses with backfilled region/district),
   assigns each point a country with a rasterized Natural Earth grid lookup, and draws a
   country-balanced sample (~24M rows, 73 countries).
2. **Sample OpenStreetMap.** `training/fetch_osm.sh` streams Geofabrik extracts through
   osmium, keeping only address objects and place nodes, and `training/extract_osm.py` samples
   up to 400k addresses per country for 18 countries OA covers thinly (TR, IN, ID, VN, MY, PH,
   CN, HU, IE, BG, ...), filling missing cities from the nearest OSM place.
3. **Extract All the Places.** `training/extract_atp.py` pulls structured addresses and venue
   names from an ATP run. Countries OA lacks (GB, IN, TR, ...) come from here, and real
   `addr:full` strings aligned to their structured fields become a real-world eval set.
4. **Collect non-address text.** `training/extract_negatives.py` takes the phone numbers,
   opening hours, websites and emails that ATP scrapes alongside addresses, plus everyday
   sentences in 36 languages from [Tatoeba](https://tatoeba.org); `training/negatives.py` adds
   synthetic junk (prices, order numbers, dates, random strings) and *hard negatives*: short
   text with numbers and capitalised words ("Episode 4 starts at 9") that otherwise looks like
   an address fragment.
5. **Render labeled strings.** `training/render.py` formats records with per-country templates
   (OpenCage address-formatting, plus big-to-small orderings for CJK scripts) and augments them:
   street-type abbreviations from libpostal's dictionaries, region names/codes, casing, dropped
   components, synthetic units, venue names, typos, missing commas, CJK without spaces.
   `training/build_dataset.py` writes shuffled parquet shards, holding out whole places
   (by country + city) for testing. About 6% of training rows are pure non-address text and
   8% are addresses wrapped in it, all tagged "outside"; negatives are split by hash so test
   negatives never appear in training.
6. **Train.**
   - `training/train_tok.py` trains the shipping model: a token-level tagger whose token
     embeddings are sums of hashed features (token, character 2-4-grams, shape, neighbouring
     tokens and bigrams) followed by a few dilated convolutions. ~120k dense parameters plus a
     hashed embedding table (int8 on disk). A small head over the pooled token states gives the
     address score; `--hard-frac`/`--hard-embed-frac` mix freshly generated hard negatives into
     each batch, and `--init` fine-tunes from an earlier checkpoint.
   - `training/train.py` trains a larger character-level BiLSTM/Transformer used as an accuracy
     reference.
7. **Run natively.** `rust/` is a dependency-light Rust runtime (with Python bindings) for the
   token tagger. `training/export_native.py` writes its `model.bin`;
   `training/check_parity.py` checks it matches the PyTorch model exactly.

## Usage

```sh
uv sync --all-groups
uv run maturin develop --release --uv -m rust/Cargo.toml
```

```python
import addressparser_native
p = addressparser_native.Parser("model.bin")
p.parse("Saarbrückener Str. 230, 38116 Braunschweig")
# [('street', 'Saarbrückener Str.'), ('house_number', '230'), ('postcode', '38116'), ('city', 'Braunschweig')]
p.address_score("Saarbrückener Str. 230, 38116 Braunschweig")   # 1.0
p.address_score("Bitte rufen Sie mich zurück")                    # ~0.01
p.parse("Ship to: 4 Rue de Rivoli, 75004 Paris. Tel 01 23 45 67 89")
# [('house_number', '4'), ('street', 'Rue de Rivoli'), ('postcode', '75004'), ('city', 'Paris'), ('phone', '01 23 45 67 89')]
```

### Extracting from long text

`parse` handles one address and reads at most 256 characters. For a web page, an email or any
longer text, `extract` finds the addresses and phone numbers wherever they are:

```python
page = open("store-page.txt").read()
for m in p.extract(page):                  # min_score=0.5 by default
    print(m["kind"], repr(m["text"]), m["score"])
# address "Joe's Pizza Downtown\n221 Main St\nBoston, MA 02110" 1.0
# phone '(617) 555-0134' None
# address "Joe's Pizza Cambridge\n1450 Massachusetts Ave, Cambridge MA 02138" 1.0
# phone '617-555-0199' None
```

Each match has `kind` (`address` or `phone`), its `text`, `start`/`end` offsets into the
input, an address `score` (None for phone numbers), and its parsed `components` with offsets
into the whole input.

How it works: a small **finder** (16 channels, 4 dilated conv layers over the parser's own
token embeddings, about 7,000 extra parameters) reads the whole text and marks the tokens that
may be part of an address or a phone number. The full tagger then runs only over those regions,
plus 4 tokens of context either side, in overlapping windows of 48 tokens (the length it was
trained on). Address components close together become one match, which is re-parsed on its own
for its components and score. A match needs two kinds of component including a house number or
postcode, three kinds, or a city with its region or country ("a nursing job in Nashville,
Tennessee"), so a stray capitalised word or a lone number isn't reported as an address.

The finder was trained on generated web-page-like text (prose in 36 languages, menus, prices,
opening hours, links, near-miss numbers, with addresses and phone numbers in blocks, in
sentences and on their own, `training/pages.py`). On a 20,000-word document that is mostly
prose, extraction takes 32 ms instead of 419 ms when the tagger reads everything, and it finds
the same addresses:

| | Full pass | With finder |
|---|---|---|
| Time, 20,000 words of mostly prose | 419 ms | 32 ms |
| Hand-written pages (`tests/pages.jsonl`): address recall / precision | 1.000 / 0.923 | 1.000 / 0.923 |
| Hand-written pages: phone recall / precision | 1.000 / 1.000 | 1.000 / 1.000 |
| Hand-written job postings (`tests/jobs.jsonl`): address recall / precision | 1.000 / 1.000 | 1.000 / 1.000 |
| 500 generated test pages: address recall / precision | 0.853 / 0.926 | 0.859 / 0.918 |
| 500 generated test pages: phone recall / precision | 0.960 / 0.969 | 0.962 / 0.956 |
| 500 generated job postings: address recall / precision | 0.948 / 0.957 | 0.956 / 0.948 |

(tok-v11 with finder-v5. With tok-v8 and finder-v2, the previous release, generated job postings
scored 0.896 / 0.461: template fields, lists and unit names were reported as addresses.)

In Python, `extract(text, finder=False)` runs the tagger over the whole text instead.

Coming from libpostal? Each library also offers libpostal's parser interface (`parse_address`
with lowercased values and libpostal's label names), so switching is an import or link change:
see [Switching from libpostal](bindings/README.md#switching-from-libpostal).

### Normalizing abbreviations

A dictionary step after the parser expands abbreviations to one canonical, expanded form, using
the parser's labels to know which span is a street, unit or region. Other components are unchanged.

```python
from addressparser_native import Parser, normalize
parts = Parser("model.bin").parse("221B N Baker St. Apt 4B, London")
normalize(parts)                          # street "N Baker St." -> "North Baker Street", unit "Apt 4B" -> "Apartment 4B"
normalize([("region", "CA")], country="US")         # "California"
normalize([("street", "Hauptstr.")], country="DE")   # "Hauptstraße", as are "Hauptstrasse" and "Str."
```

- Expanded forms and abbreviations come from libpostal's dictionaries (street types,
  directionals, unit and level types, "saint"), built into `normalize.tsv` by
  `training/build_normalize.py`. Abbreviate the expanded form back down if you need to.
- Position decides what a word is: "St Johns Rd" is Saint Johns Road, "E St" stays a street named
  E, "N Main St NW" is North Main Street Northwest. German `…str.` / `…strasse` become `…straße`.
- Pass `lang` or `country` for non-English or short input ("Av. Mayor" needs Spanish). Without
  one, a two-letter `country` component is used, else the language is guessed from the words
  and English wins ties.
- Regions: a code or abbreviation ("CA", "Calif.", "N.Y.") becomes the name ("California") given a
  `country`, a country component, a code used in only one country ("NSW"), or a postcode shape
  that picks the country. Otherwise it is left alone.
- Not covered yet: city names ("St. Louis" is left alone).
- Every library has it (`parseNormalized` and the like; see [bindings/README.md](bindings/README.md#expanding-abbreviations)),
  and the playground shows a column of expanded values.
- `src/addressparser/normalize.py` is the reference and `rust/src/normalize.rs` mirrors it;
  `training/check_normalize.py` runs the shared cases in `tests/normalize.jsonl` through both and
  round-trips real streets.

## Reproducing

```sh
curl -L -o data/global/global.parquet https://v2.openaddresses.io/batch-prod/collection-global-processed.parquet
curl -L -o data/ne/countries.geojson https://raw.githubusercontent.com/nvkelso/natural-earth-vector/master/geojson/ne_10m_admin_0_countries.geojson
curl -L -o data/atp/output.zip "$(curl -s https://data.alltheplaces.xyz/runs/latest.json | jq -r .output_url)"
git clone --depth 1 https://github.com/OpenCageData/address-formatting vendor/address-formatting
git clone --depth 1 --filter=blob:none --sparse https://github.com/openvenues/libpostal vendor/libpostal \
  && git -C vendor/libpostal sparse-checkout set resources/dictionaries

uv run python training/sample_global.py
training/fetch_osm.sh                                  # needs `brew install osmium-tool`
uv run python training/extract_osm.py
uv run python training/extract_atp.py data/atp/output.zip
uv run python training/extract_negatives.py data/atp/output.zip
uv run python training/build_dataset.py --out data/dataset-v4
export ADDRESSPARSER_DATA=data/dataset-v4
uv run python training/train_tok.py --run tok-v4 --steps 30000
uv run python training/build_dataset.py --out data/dataset-v6   # phone numbers labeled
uv run python -c "import sys; sys.path.insert(0, 'training'); import negatives; negatives.build_shape_stats('data/dataset-v6')"
export ADDRESSPARSER_DATA=data/dataset-v6
uv run python training/train_tok.py --run tok-v8 --init checkpoints/tok-v4/model.pt --steps 12000 \
  --lr 1e-3 --warmup 300 --hard-frac 0.03 --hard-embed-frac 0.025
uv run python training/export_native.py checkpoints/tok-v8
uv run python training/check_parity.py checkpoints/tok-v8
# the stage-1 finder for extract(), stored in the same model file
uv run python training/train_tok.py --run tok-v11 --init checkpoints/tok-v8/model.pt --steps 12000 \
  --lr 1e-3 --warmup 300 --hard-frac 0.03 --hard-embed-frac 0.025 --jobs-frac 0.06
uv run python training/export_native.py checkpoints/tok-v11
uv run python training/train_finder.py --parser checkpoints/tok-v11 --run finder-v5 --conv 16 --dilations 1,2,4,8 --p-jobs 0.25
uv run python training/export_native.py checkpoints/tok-v11 --finder checkpoints/finder-v5 --out checkpoints/finder-v5/model.bin
# the autocomplete model: tok-v11 fine-tuned on addresses cut short, no finder
uv run python training/train_tok.py --run tok-v12 --init checkpoints/tok-v11/model.pt --steps 12000 \
  --lr 1e-3 --warmup 300 --hard-frac 0.03 --hard-embed-frac 0.025 --jobs-frac 0.06 --prefix-frac 0.3
uv run python training/export_native.py checkpoints/tok-v12
```

## Evaluating

```sh
uv run --group bench python training/evaluate.py checkpoints/tok-v11 --engine native
uv run --group bench python training/evaluate.py --engine libpostal   # needs `brew install libpostal`
uv run python training/eval_score.py checkpoints/tok-v11/model.bin --data data/dataset-v6
uv run python training/eval_jobs.py checkpoints/tok-v11/model.bin   # job-posting text
uv run python training/eval_autocomplete.py checkpoints/tok-v12/model.bin   # addresses cut short
uv run python training/check_normalize.py   # abbreviation expansion, Python vs native
uv run python training/eval_extract.py checkpoints/finder-v5/model.bin --synthetic 500 --jobs 500 --bench 20000   # extract()
```

Three test sets:

- `tests/gold.jsonl`: hand-labeled, messy, international addresses
- held-out OA places, stratified to 300 per country
- real `addr:full` strings from held-out ATP spiders

Matching ignores case, spacing and punctuation, because libpostal normalizes its output.

`training/eval_score.py` checks the address score: precision and recall at several thresholds
on a held-out set of addresses, addresses inside other text, and non-address text, plus two
hand-written sets of tricky inputs. The second set was written before the hard-negative
generator and never used to design it, so it is the honest check on unfamiliar text.

## Data and licences

Training data: [OpenAddresses](https://openaddresses.io) (per-source licences),
[All the Places](https://alltheplaces.xyz) (CC0), © [OpenStreetMap](https://www.openstreetmap.org/copyright)
contributors (ODbL), and [Tatoeba](https://tatoeba.org) sentences (CC BY 2.0 FR).

## Libraries

Python, JavaScript, Rust, C, C++, Go and Java libraries all run the same Rust core and model
file; see [bindings/README.md](bindings/README.md).

## Browser playground

<https://openaddresses.github.io/extracter/> runs the parser in the browser through the
JavaScript library: parse an address (with its token confidences and address score), parse a
batch, or paste a web page into "Extract from text" to find every address and phone number in it. `web/build.sh` builds it into `web/dist` (page, library, wasm and
`model.bin`); `web/publish_pages.sh` builds it and pushes `web/dist` to the `gh-pages` branch.
