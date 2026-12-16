# Libraries

Every library runs the same Rust core (`rust/`) and the same `model.bin`. Download the model
from <https://openaddresses.github.io/extracter/model.bin>, or export your own with
`training/export_native.py`.

Each returns the components of an address in input order. A component has a label (`name`,
`house_number`, `street`, `unit`, `district`, `city`, `region`, `postcode` or `country`), the
value (the exact input text it covers) and offsets into the input. A loaded parser is safe to
share between threads.

Prebuilt native libraries (with headers), Python wheels and the JavaScript package are attached
to each [GitHub release](https://github.com/openaddresses/extracter/releases); the
`libraries` workflow builds and tests them all on Linux, macOS and Windows.

| Language | Where | How it calls the core |
|---|---|---|
| Rust | `rust/` (crate `addressparser`) | directly |
| Python | `rust/` built with maturin (`addressparser_native`) | PyO3 |
| JavaScript (browser, Node) | `bindings/js` | WebAssembly |
| C | `bindings/c/addressparser.h` | C interface |
| C++ | `bindings/cpp/addressparser.hpp` (header-only) | C interface |
| Go | `bindings/go` | cgo over the C interface |
| Java | `bindings/java` (Java 8+) | JNA over the C interface |

## Is it an address?

The published model (tok-v11, at https://openaddresses.github.io/extracter/model.bin) gives an
**address score**: the
probability that a string contains an address at all. Text around an address (greetings,
phone numbers, opening hours, URLs, order numbers) is left out of the parsed components, so
`Visit us at 12 Main St, Springfield! Call 555-0100` gives just the street and city.

Older models (before tok-v4) have no score head; the calls then return:

| Language | Call | Model without a score head |
|---|---|---|
| Rust | `parser.address_score(text) -> Option<f32>` | `None` |
| Python | `parser.address_score(text)`, `parser.has_score` | `None` |
| JavaScript | `parser.addressScore(text)` (also `explain(text).score`) | `null` |
| C | `float ap_address_score(p, text, len)` | `-1` |
| C++ | `parser.address_score(text) -> std::optional<float>` | `std::nullopt` |
| Go | `score, ok := parser.AddressScore(text)` | `ok == false` |
| Java | `Float parser.addressScore(text)` | `null` |

It also has a `phone` label: telephone and fax numbers come out as their
own component (`(617) 555-0134`), including after lead words like "Tel:" or "Call", which
stay outside the number. Phone numbers don't count toward the address score, and the
libpostal-compatible interfaces leave them out because libpostal has no such label.

A threshold of 0.5 suits most uses; see the precision and recall table in the main README
to choose a stricter one. Short fragments that are plausible parts of an address (`Paris`,
`Main Street`, `90210`) score as addresses, because geocoder queries look like that.

## Finding addresses in long text

`parse` handles a single address and reads at most 256 characters. To pull every address and
phone number out of a web page, an email or a pasted document, use `extract`. Each match has
its kind (`address` or `phone`), text, offsets into the input, address score (none for phone
numbers) and parsed components, whose offsets also point into the whole input. Address
matches scoring below the minimum score (0.5 by default) are dropped.

| Language | Call | Returns |
|---|---|---|
| Rust | `parser.extract(text, 0.5)` | `Vec<Match>` |
| Python | `parser.extract(text, min_score=0.5)` | list of dicts: `kind`, `text`, `start`, `end`, `score`, `components` |
| JavaScript | `parser.extract(text, { minScore: 0.5 })` | `[{kind, text, start, end, score, components}]` (string indices) |
| C | `ap_extract(p, text, len, 0.5f)`, then `ap_matches_len` / `ap_matches_get` / `ap_matches_free` | `ap_match` with an `ap_result *components` |
| C++ | `parser.extract(text, 0.5f)` | `std::vector<Match>` |
| Go | `parser.Extract(text, 0.5)` | `[]Match` (`Score` is -1 for phone numbers) |
| Java | `parser.extract(text, 0.5f)` | `List<Match>` (UTF-16 offsets; `score` null for phones) |

`bindings/c/extract_example.c` prints every match in a text file; the Java
`ExtractExample` does the same. A small first-stage finder in the model file picks out the
parts of the text worth parsing, so extraction takes under 2 ms per 1,000 words of ordinary
prose natively (about 13 times faster than parsing everything).

## Expanding abbreviations

After parsing, a dictionary step expands abbreviations in the `street`, `unit` and `region` to
one canonical, expanded form: `N Main St.` becomes `North Main Street`, `Hauptstr.` and
`Hauptstrasse` become `Hauptstraße`, `Apt 4B` becomes `Apartment 4B`, and `CA` becomes
`California`. The parser's labels say which span is a street, so `St Johns Rd` is Saint Johns
Road and `E St` stays a street named E. Other components come back unchanged, and the original
value is always kept.

It needs a language to know what an abbreviation means and a country to expand a region code.
Pass `lang` (a code like `es`, or several separated by commas) and/or `country` (`US`, or a
name like `Deutschland`). Each is optional: a country component in the parse is used, a region
code can be placed by its postcode's shape or by being used in only one country, and the
language is otherwise guessed from the words, with English winning ties. See
[the README](../README.md#normalizing-abbreviations) for the rules.

| Language | Parse and expand | One value, no model |
|---|---|---|
| Rust | `normalize::normalize(&pairs, lang, country)` | same; `normalize::expand(text, "street", langs)` |
| Python | `normalize(parser.parse(text), country="US")` | `normalize([("street", "Hauptstr.")], country="DE")`; returns `(label, value, normalized)` |
| JavaScript | `parser.parseNormalized(text, { country })` | `parser.normalize(components, { lang, country })`; adds `normalized` |
| C | `ap_result_normalize(r, lang, country)`, a new `ap_result` with the same offsets | `ap_normalize_value(label, text, len, lang, country, postcode)` |
| C++ | `parser.parse_normalized(text, lang, country)`; fills `Component::normalized` | `Parser::normalize(label, value, lang, country, postcode)` |
| Go | `p.ParseNormalized(text, lang, country)`; fills `Component.Normalized` | `Normalize(label, value, lang, country, postcode)` |
| Java | `parser.parseNormalized(text, lang, country)`; sets `Component.normalized` | `AddressParser.normalize(label, value, lang, country, postcode)` |

`bindings/c/normalize_example.c` prints the normalized street, unit and region of an address.
The abbreviation table (`normalize.tsv`) is built into the library from libpostal's
dictionaries, so there is nothing more to download.

## Switching from libpostal

Each library also offers libpostal's parser interface, so existing code can switch with an
import (or link) change. Results have libpostal's shape: values lowercased with whitespace
collapsed, and libpostal's label names (`house`, `house_number`, `road`, `unit`, `suburb`,
`city`, `state`, `postcode`, `country`). Language and country options are accepted and
ignored, since the model is multilingual. Only the parser is provided, not `expand_address`.

The model is found at `$ADDRESSPARSER_MODEL`, else `model.bin` in `$ADDRESSPARSER_DATA_DIR`,
else `~/.local/share/addressparser/model.bin` (`%LOCALAPPDATA%\addressparser` on Windows):

```sh
mkdir -p ~/.local/share/addressparser
curl -L -o ~/.local/share/addressparser/model.bin https://openaddresses.github.io/extracter/model.bin
```

| libpostal binding | Before | After |
|---|---|---|
| C (libpostal) | `#include <libpostal/libpostal.h>`, `-lpostal` | same include with `-I bindings/c`, link `-laddressparser` |
| Python (pypostal) | `from postal.parser import parse_address` | `from addressparser_native.postal.parser import parse_address` |
| Go (gopostal) | `import "github.com/openvenues/gopostal/parser"` | `import "github.com/openaddresses/extracter/bindings/go/postal/parser"` |
| Java (jpostal) | `import com.mapzen.jpostal.AddressParser;` | `import org.openaddresses.addressparser.postal.AddressParser;` (and `ParsedComponent`, `ParserOptions`) |
| Node (node-postal) | `const postal = require("node-postal")` | `const postal = await loadPostal({ model })` from `addressparser.mjs` |

`bindings/c/libpostal_example.c` is libpostal's usual parser example, unchanged, and builds
against either library. Python also has `addressparser_native.download_model()`.

## Building the native library

C, C++, Go and Java link against `libaddressparser` (`.so`, `.dylib` or `.dll`, plus a static `.a`):

```sh
cargo build --release --manifest-path rust/Cargo.toml
# -> rust/target/release/libaddressparser.{dylib,so,a}
```

## Rust

```toml
[dependencies]
addressparser = { git = "https://github.com/openaddresses/extracter" }
```

```rust
let parser = addressparser::Parser::from_file("model.bin")?;
for c in parser.parse("10 Downing Street, London SW1A 2AA") {
    println!("{} = {}", c.label, c.value); // c.start/c.end (code points), c.start_byte/c.end_byte
}
```

## Python

```sh
pip install maturin
maturin develop --release -m rust/Cargo.toml   # or: maturin build --release -m rust/Cargo.toml
```

```python
from addressparser_native import Parser

parser = Parser("model.bin")
parser.parse_dict("10 Downing Street, London SW1A 2AA")
# {'house_number': '10', 'street': 'Downing Street', 'city': 'London', 'postcode': 'SW1A 2AA'}
parser.components("10 Downing Street, London SW1A 2AA")  # dicts with label, value, start, end
parser.parse("...")            # [(label, value), ...]
parser.parse_many(addresses)   # releases the GIL
```

## JavaScript

`bindings/js/addressparser.mjs` plus `addressparser.wasm` (build it with `web/build.sh --wasm-only`).
Both are also served from the playground site, so a page can import them directly:

```js
import { AddressParser } from "https://openaddresses.github.io/extracter/addressparser.mjs";

const parser = await AddressParser.load({ model: "https://openaddresses.github.io/extracter/model.bin" });
parser.parseMap("10 Downing Street, London SW1A 2AA");
parser.parse("10 Downing Street, London SW1A 2AA");   // [{label, value, start, end}] (string indices)
parser.explain("10 Downing Street");                  // plus per-token tag probabilities
```

In Node pass bytes: `AddressParser.load({ wasm: fs.readFileSync("addressparser.wasm"), model: fs.readFileSync("model.bin") })`.
Test: `cd bindings/js && node test.mjs ../../model.bin`.

## C

```c
#include "addressparser.h"   /* bindings/c */

char *err = NULL;
ap_parser *p = ap_parser_open("model.bin", &err);
if (!p) { fprintf(stderr, "%s\n", err); ap_string_free(err); return 1; }
const char *s = "10 Downing Street, London SW1A 2AA";
ap_result *r = ap_parse(p, s, strlen(s));
for (size_t i = 0; i < ap_result_len(r); i++) {
    ap_component c = ap_result_get(r, i);
    printf("%s = %s\n", c.label, c.value);
}
ap_result_free(r);
ap_parser_free(p);
```

```sh
cc example.c -Ibindings/c -Lrust/target/release -laddressparser
```

## C++

```cpp
#include "addressparser.hpp"   // bindings/cpp, C++17

addressparser::Parser parser("model.bin");   // throws addressparser::Error
for (const auto &c : parser.parse("10 Downing Street, London SW1A 2AA"))
    std::cout << c.label << " = " << c.value << "\n";
auto fields = parser.parse_map("10 Downing Street, London SW1A 2AA");
```

```sh
c++ -std=c++17 bindings/cpp/example.cpp -Ibindings/cpp -Lrust/target/release -laddressparser
```

## Go

```sh
export CGO_LDFLAGS="-L$PWD/rust/target/release"
go get github.com/openaddresses/extracter/bindings/go
```

```go
import addressparser "github.com/openaddresses/extracter/bindings/go"

p, err := addressparser.Open("model.bin")
if err != nil {
    log.Fatal(err)
}
defer p.Close()
fmt.Println(p.ParseMap("10 Downing Street, London SW1A 2AA"))
for _, c := range p.Parse("10 Downing Street, London SW1A 2AA") {
    fmt.Println(c.Label, c.Value, c.StartByte, c.EndByte)
}
```

Test: `cd bindings/go && AP_MODEL=../../model.bin go test -bench .`

## Java

`bindings/java` is a Maven project depending on JNA. The native library must be on
`jna.library.path` (or the system library path).

```java
import org.openaddresses.addressparser.AddressParser;
import org.openaddresses.addressparser.Component;

try (AddressParser parser = AddressParser.open("model.bin")) {
    Map<String, String> fields = parser.parseMap("10 Downing Street, London SW1A 2AA");
    for (Component c : parser.parse("10 Downing Street, London SW1A 2AA"))
        System.out.println(c.label + " = " + c.value);  // c.start/c.end are String indices
}
```

```sh
cd bindings/java && mvn package
java -Djna.library.path=../../rust/target/release -cp target/classes:... YourApp
```
