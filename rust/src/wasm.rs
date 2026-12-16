//! Minimal C-ABI exports for wasm32-unknown-unknown (no wasm-bindgen).
//!
//! JS: ptr = ap_alloc(n); write bytes; ap_load(ptr, n) / ap_parse(ptr, n)
//! returns the length of a UTF-8 JSON result at ap_out_ptr().

use crate::{Parser, Scratch};
use std::cell::RefCell;

struct State {
    parser: Parser,
    scratch: Scratch,
}

thread_local! {
    static STATE: RefCell<Option<State>> = const { RefCell::new(None) };
    static OUT: RefCell<Vec<u8>> = const { RefCell::new(Vec::new()) };
}

#[no_mangle]
pub extern "C" fn ap_alloc(n: usize) -> *mut u8 {
    let mut v = Vec::<u8>::with_capacity(n);
    let p = v.as_mut_ptr();
    std::mem::forget(v);
    p
}

/// # Safety
/// `p` must come from `ap_alloc(n)`.
#[no_mangle]
pub unsafe extern "C" fn ap_free(p: *mut u8, n: usize) {
    drop(Vec::from_raw_parts(p, 0, n));
}

#[no_mangle]
pub extern "C" fn ap_out_ptr() -> *const u8 {
    OUT.with(|o| o.borrow().as_ptr())
}

fn set_out(s: String) -> usize {
    OUT.with(|o| {
        let mut o = o.borrow_mut();
        *o = s.into_bytes();
        o.len()
    })
}

/// Load a model.bin. Returns 0 on success, else the length of an error message at ap_out_ptr().
///
/// # Safety
/// `p..p+n` must be readable.
#[no_mangle]
pub unsafe extern "C" fn ap_load(p: *const u8, n: usize) -> usize {
    let bytes = std::slice::from_raw_parts(p, n);
    match Parser::from_bytes(bytes) {
        Ok(parser) => {
            STATE.with(|s| *s.borrow_mut() = Some(State { parser, scratch: Scratch::default() }));
            0
        }
        Err(e) => set_out(e),
    }
}

/// Load the model compiled into this module (build with `--features embed-model` and
/// AP_MODEL=/path/to/model.bin). Same return convention as `ap_load`.
#[cfg(feature = "embed-model")]
#[no_mangle]
pub extern "C" fn ap_load_embedded() -> usize {
    static MODEL: &[u8] = include_bytes!(env!("AP_MODEL"));
    unsafe { ap_load(MODEL.as_ptr(), MODEL.len()) }
}

/// Parse UTF-8 text. Result JSON:
/// {"components":[[label,value,start,end],...],
///  "tokens":[[start,end,[[tag,prob],...top 3]],...]}
/// Offsets count Unicode code points of the text as given.
///
/// # Safety
/// `p..p+n` must be readable UTF-8.
#[no_mangle]
pub unsafe extern "C" fn ap_parse(p: *const u8, n: usize) -> usize {
    let text = String::from_utf8_lossy(std::slice::from_raw_parts(p, n)).into_owned();
    let json = STATE.with(|st| {
        let mut st = st.borrow_mut();
        let Some(State { parser, scratch }) = st.as_mut() else {
            return r#"{"error":"model not loaded"}"#.to_string();
        };
        let comps: Vec<serde_json::Value> = parser
            .parse_with(&text, scratch)
            .into_iter()
            .map(|c| serde_json::json!([c.label, c.value, c.start, c.end]))
            .collect();
        let labels = parser.labels();
        let n_tags = 1 + 2 * labels.len();
        let tag_name = |t: usize| -> String {
            if t == 0 {
                "O".into()
            } else {
                format!("{}-{}", if t % 2 == 1 { "B" } else { "I" }, labels[(t - 1) / 2])
            }
        };
        let logits = &scratch.work.logits;
        let toks: Vec<serde_json::Value> = scratch
            .toks
            .iter()
            .enumerate()
            .map(|(i, &(a, b))| {
                // token offsets in input code points, like the components
                let (a, b) = (scratch.orig[a].0, scratch.orig[b - 1].0 + 1);
                let row = &logits[i * n_tags..(i + 1) * n_tags];
                let m = row.iter().cloned().fold(f32::NEG_INFINITY, f32::max);
                let z: f32 = row.iter().map(|x| (x - m).exp()).sum();
                let mut idx: Vec<usize> = (0..n_tags).collect();
                idx.sort_by(|&x, &y| row[y].partial_cmp(&row[x]).unwrap());
                let top: Vec<serde_json::Value> = idx[..3]
                    .iter()
                    .map(|&t| serde_json::json!([tag_name(t), ((row[t] - m).exp() / z * 1000.0).round() / 1000.0]))
                    .collect();
                serde_json::json!([a, b, top])
            })
            .collect();
        serde_json::json!({ "components": comps, "tokens": toks, "score": scratch.work.score }).to_string()
    });
    set_out(json)
}

/// Find addresses and phone numbers in `n` bytes of UTF-8 text. Returns the length of a
/// JSON document at `ap_out_ptr()`:
/// {"matches": [[kind, text, start, end, score|null, [[label, value, start, end], ...]], ...]}
/// with offsets in code points of the input.
///
/// # Safety
/// `p..p+n` must be readable UTF-8.
#[no_mangle]
pub unsafe extern "C" fn ap_extract(p: *const u8, n: usize, min_score: f32) -> usize {
    let text = String::from_utf8_lossy(std::slice::from_raw_parts(p, n)).into_owned();
    let json = STATE.with(|st| {
        let st = st.borrow();
        let Some(State { parser, .. }) = st.as_ref() else {
            return r#"{"error":"model not loaded"}"#.to_string();
        };
        let matches: Vec<serde_json::Value> = parser
            .extract(&text, min_score)
            .into_iter()
            .map(|m| {
                let comps: Vec<serde_json::Value> = m
                    .components
                    .iter()
                    .map(|c| serde_json::json!([c.label, c.value, c.start, c.end]))
                    .collect();
                serde_json::json!([m.kind, m.text, m.start, m.end, m.score, comps])
            })
            .collect();
        serde_json::json!({ "matches": matches }).to_string()
    });
    set_out(json)
}

/// Expand abbreviations in street, unit and region values. Input JSON (`n` bytes at `p`):
/// {"components": [[label, value], ...], "lang": null | "de" | ["de", "en"], "country": null | "DE"}
/// Returns the length of {"values": [normalized, ...]} at `ap_out_ptr()`. Needs no model.
///
/// # Safety
/// `p..p+n` must be readable UTF-8.
#[no_mangle]
pub unsafe extern "C" fn ap_normalize(p: *const u8, n: usize) -> usize {
    let text = String::from_utf8_lossy(std::slice::from_raw_parts(p, n)).into_owned();
    let Ok(req) = serde_json::from_str::<serde_json::Value>(&text) else {
        return set_out(r#"{"error":"bad request"}"#.to_string());
    };
    let comps: Vec<(String, String)> = req["components"]
        .as_array()
        .map(|a| a.iter().filter_map(|c| Some((c[0].as_str()?.to_string(), c[1].as_str()?.to_string()))).collect())
        .unwrap_or_default();
    let refs: Vec<(&str, &str)> = comps.iter().map(|(a, b)| (a.as_str(), b.as_str())).collect();
    let lang: Option<Vec<String>> = match &req["lang"] {
        serde_json::Value::String(s) => Some(vec![s.clone()]),
        serde_json::Value::Array(a) => Some(a.iter().filter_map(|x| x.as_str().map(String::from)).collect()),
        _ => None,
    };
    let values = crate::normalize::normalize(&refs, lang.as_deref(), req["country"].as_str());
    set_out(serde_json::json!({ "values": values }).to_string())
}
