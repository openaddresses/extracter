# addressparser

A small, fast, multilingual address parser trained on [OpenAddresses](https://openaddresses.io)
and [All the Places](https://alltheplaces.xyz) data.

```
"1600 Pennsylvania Ave, Washington, DC"
  -> house_number=1600, street=Pennsylvania Ave, city=Washington, region=DC
```

Labels: `name`, `house_number`, `street`, `unit`, `district`, `city`, `region`, `postcode`, `country`.

The goal is to match or beat [libpostal](https://github.com/openvenues/libpostal) on accuracy
while being far smaller (libpostal's parser model alone is 1.7 GB) and faster.

## How it works

1. **Sample OpenAddresses.** `training/sample_global.py` reads the global OA collection
   (`collection-global-processed.parquet`, ~660M addresses with backfilled region/district),
   assigns each point a country with a rasterized Natural Earth grid lookup, and draws a
   country-balanced sample (~24M rows, 73 countries).
2. **Extract All the Places.** `training/extract_atp.py` pulls structured addresses and venue
   names from an ATP run. Countries OA lacks (GB, IN, TR, ...) come from here, and real
   `addr:full` strings aligned to their structured fields become a real-world eval set.
3. **Render labeled strings.** `training/render.py` formats records with per-country templates
   (OpenCage address-formatting, plus big-to-small orderings for CJK scripts) and augments them:
   street-type abbreviations from libpostal's dictionaries, region names/codes, casing, dropped
   components, synthetic units, venue names, typos, missing commas, CJK without spaces.
   `training/build_dataset.py` writes shuffled parquet shards, holding out whole places
   (by country + city) for testing.
4. **Train.**
   - `training/train_tok.py` trains the shipping model: a token-level tagger whose token
     embeddings are sums of hashed features (token, character 2-4-grams, shape, neighbouring
     tokens and bigrams) followed by a few dilated convolutions. ~120k dense parameters plus a
     hashed embedding table (int8 on disk).
   - `training/train.py` trains a larger character-level BiLSTM/Transformer used as an accuracy
     reference.
5. **Run natively.** `rust/` is a dependency-light Rust runtime (with Python bindings) for the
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
```

## Reproducing

```sh
curl -L -o data/global/global.parquet https://v2.openaddresses.io/batch-prod/collection-global-processed.parquet
curl -L -o data/ne/countries.geojson https://raw.githubusercontent.com/nvkelso/natural-earth-vector/master/geojson/ne_10m_admin_0_countries.geojson
curl -L -o data/atp/output.zip "$(curl -s https://data.alltheplaces.xyz/runs/latest.json | jq -r .output_url)"
git clone --depth 1 https://github.com/OpenCageData/address-formatting vendor/address-formatting
git clone --depth 1 --filter=blob:none --sparse https://github.com/openvenues/libpostal vendor/libpostal \
  && git -C vendor/libpostal sparse-checkout set resources/dictionaries

uv run python training/sample_global.py
uv run python training/extract_atp.py data/atp/output.zip
uv run python training/build_dataset.py
uv run python training/train_tok.py --run tok
uv run python training/export_native.py checkpoints/tok
uv run python training/check_parity.py checkpoints/tok
```

## Evaluating

```sh
uv run --group bench python training/evaluate.py checkpoints/tok --engine native
uv run --group bench python training/evaluate.py --engine libpostal   # needs `brew install libpostal`
```

Three test sets:

- `tests/gold.jsonl`: hand-labeled, messy, international addresses
- held-out OA places, stratified to 300 per country
- real `addr:full` strings from held-out ATP spiders

Matching ignores case, spacing and punctuation, because libpostal normalizes its output.

## Libraries

Python, JavaScript, Rust, C, C++, Go and Java libraries all run the same Rust core and model
file; see [bindings/README.md](bindings/README.md).

## Browser playground

<https://openaddresses.github.io/extracter/> runs the parser in the browser through the
JavaScript library. `web/build.sh` builds it into `web/dist` (page, library, wasm and
`model.bin`); `web/publish_pages.sh` builds it and pushes `web/dist` to the `gh-pages` branch.
