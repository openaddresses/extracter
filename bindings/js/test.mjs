// node test.mjs [model.bin]  (needs addressparser.wasm here: npm run build)
import fs from "node:fs";
import assert from "node:assert/strict";
import { AddressParser } from "./addressparser.mjs";

const model = process.argv[2] || process.env.AP_MODEL;
if (!model) { console.log("skip: pass a model.bin or set AP_MODEL"); process.exit(0); }
const parser = await AddressParser.load({ wasm: fs.readFileSync(new URL("addressparser.wasm", import.meta.url)), model: fs.readFileSync(model) });
assert.deepEqual(parser.parseMap("1600 Pennsylvania Ave NW, Washington, DC 20500"),
  { house_number: "1600", street: "Pennsylvania Ave NW", city: "Washington", region: "DC", postcode: "20500" });
for (const t of ["😀 Straße 5\n10115 Berlin", "東京都千代田区千代田1-1"])
  for (const c of parser.parse(t)) assert.equal(t.slice(c.start, c.end), c.value);
assert.ok(parser.explain("10 Downing St").tokens.length === 3);
console.log("ok", parser.parse("Flat 3, 221B Baker St, London NW1 6XE"));

// node-postal-style interface
import { loadPostal } from "./addressparser.mjs";
const postal = await loadPostal({ wasm: fs.readFileSync(new URL("addressparser.wasm", import.meta.url)), model: fs.readFileSync(model) });
assert.deepEqual(postal.parser.parse_address("Flat 3, 221B Baker St., London NW1 6XE"), [
  { value: "flat 3", component: "unit" }, { value: "221b", component: "house_number" },
  { value: "baker st.", component: "road" }, { value: "london", component: "city" }, { value: "nw1 6xe", component: "postcode" }]);
console.log("ok node-postal interface");

// address score (only models trained with non-address text have one)
const sAddr = parser.addressScore("1600 Pennsylvania Ave NW, Washington, DC 20500");
if (sAddr !== null) {
  assert.ok(sAddr > 0.5 && parser.addressScore("hello, how are you doing today?") < 0.5);
  console.log("ok address score");
}

// extract() over a long text
const page = "Welcome! Large pizza $14.99. Visit us:\nJoe's Pizza\n221 Main St\nBoston, MA 02110\nPhone: (617) 555-0134\nOpen daily 11am-10pm. ".repeat(3);
const found = parser.extract(page);
for (const m of found) assert.equal(page.slice(m.start, m.end), m.text);
assert.ok(found.some(m => m.kind === "address" && m.components.some(c => c.label === "postcode" && c.value === "02110")));
assert.equal(found.filter(m => m.kind === "address").length, 3);
console.log("ok extract");

// abbreviation expansion
const norm = parser.parseNormalized("221B N Baker St. Apt 4B, Sacramento, CA 95814", { country: "US" });
const by = Object.fromEntries(norm.map(c => [c.label, c.normalized]));
assert.equal(by.street, "North Baker Street");
assert.equal(by.unit, "Apartment 4B");
assert.equal(by.region, "California");
assert.equal(parser.normalize([{ label: "street", value: "Hauptstr." }], { country: "DE" })[0].normalized, "Hauptstraße");
assert.equal(parser.normalize([{ label: "street", value: "Av. Mayor" }], { lang: "es" })[0].normalized, "Avenida Mayor");
console.log("ok normalize");
