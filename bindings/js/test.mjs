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
