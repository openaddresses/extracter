// addressparser: split a postal address into labelled components, in the browser or Node.
//
//   import { AddressParser } from "./addressparser.mjs";
//   const parser = await AddressParser.load({ wasm: "addressparser.wasm", model: "model.bin" });
//   parser.parse("10 Downing Street, London SW1A 2AA");
//   // [{label: "house_number", value: "10", start: 0, end: 2}, ...]
//   parser.parseMap("10 Downing Street, London SW1A 2AA");
//   // {house_number: "10", street: "Downing Street", city: "London", postcode: "SW1A 2AA"}
//
// `wasm` and `model` may each be a URL (string or URL, fetched), a Response, or the bytes
// (ArrayBuffer / Uint8Array; in Node read them with fs.readFile). Offsets are JavaScript
// string indices, so text.slice(start, end) === value.

const enc = new TextEncoder();
const dec = new TextDecoder();

async function bytesOf(src, onProgress) {
  if (src instanceof Uint8Array) return src;
  if (src instanceof ArrayBuffer) return new Uint8Array(src);
  const res = src instanceof Response ? src : await fetch(src);
  if (!res.ok) throw new Error(`addressparser: ${res.url || src}: HTTP ${res.status}`);
  const total = +res.headers.get("content-length") || 0;
  if (!onProgress || !res.body) return new Uint8Array(await res.arrayBuffer());
  const reader = res.body.getReader(), parts = [];
  let got = 0;
  for (;;) {
    const { done, value } = await reader.read();
    if (done) break;
    parts.push(value);
    got += value.length;
    onProgress(got, total);
  }
  const out = new Uint8Array(got);
  let o = 0;
  for (const p of parts) { out.set(p, o); o += p.length; }
  return out;
}

// code point offset -> UTF-16 index, for each code point boundary of text
function utf16Index(text) {
  const idx = [0];
  let i = 0;
  for (const ch of text) { i += ch.length; idx.push(i); }
  return idx;
}

export class AddressParser {
  #x;

  constructor(exports) { this.#x = exports; }

  /** Load the wasm runtime and a model. `onProgress(bytesReceived, bytesTotal)` reports the model download. */
  static async load({ wasm = new URL("addressparser.wasm", import.meta.url), model, onProgress } = {}) {
    if (!model) throw new Error("addressparser: pass {model: url-or-bytes}");
    const [w, m] = await Promise.all([bytesOf(wasm), bytesOf(model, onProgress)]);
    const { instance } = await WebAssembly.instantiate(w, {});
    const x = instance.exports;
    const p = x.ap_alloc(m.length);
    new Uint8Array(x.memory.buffer, p, m.length).set(m);
    const err = x.ap_load(p, m.length);
    x.ap_free(p, m.length);
    if (err) throw new Error("addressparser: " + dec.decode(new Uint8Array(x.memory.buffer, x.ap_out_ptr(), err)));
    return new AddressParser(x);
  }

  #raw(text) {
    const x = this.#x, b = enc.encode(text), p = x.ap_alloc(Math.max(1, b.length));
    new Uint8Array(x.memory.buffer, p, b.length).set(b);
    const n = x.ap_parse(p, b.length);
    x.ap_free(p, Math.max(1, b.length));
    return JSON.parse(dec.decode(new Uint8Array(x.memory.buffer, x.ap_out_ptr(), n)));
  }

  /** Components in input order: [{label, value, start, end}]. */
  parse(text) {
    const idx = utf16Index(text);
    return this.#raw(text).components.map(([label, value, s, e]) => ({ label, value, start: idx[s], end: idx[e] }));
  }

  /** {label: value}; a repeated label's values are joined with a space. */
  parseMap(text) {
    const m = {};
    for (const { label, value } of this.parse(text)) m[label] = label in m ? m[label] + " " + value : value;
    return m;
  }

  /** Components plus each token's top three tags with probabilities, for debugging. */
  explain(text) {
    const idx = utf16Index(text), r = this.#raw(text);
    return {
      components: r.components.map(([label, value, s, e]) => ({ label, value, start: idx[s], end: idx[e] })),
      tokens: r.tokens.map(([s, e, top]) => ({
        text: text.slice(idx[s], idx[e]), start: idx[s], end: idx[e],
        tags: top.map(([tag, p]) => ({ tag, p })),
      })),
    };
  }
}
