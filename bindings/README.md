# Libraries

Every library runs the same Rust core (`rust/`) and the same `model.bin`. Download the model
from <https://openaddresses.github.io/extracter/model.bin>, or export your own with
`training/export_native.py`.

Each returns the components of an address in input order. A component has a label (`name`,
`house_number`, `street`, `unit`, `district`, `city`, `region`, `postcode` or `country`), the
value (the exact input text it covers) and offsets into the input. A loaded parser is safe to
share between threads.

| Language | Where | How it calls the core |
|---|---|---|
| Rust | `rust/` (crate `addressparser`) | directly |
| Python | `rust/` built with maturin (`addressparser_native`) | PyO3 |
| JavaScript (browser, Node) | `bindings/js` | WebAssembly |
| C | `bindings/c/addressparser.h` | C interface |
| C++ | `bindings/cpp/addressparser.hpp` (header-only) | C interface |
| Go | `bindings/go` | cgo over the C interface |
| Java | `bindings/java` (Java 8+) | JNA over the C interface |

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
