//! C ABI for bindings in other languages (C, C++, Go, Java, ...). See bindings/c/addressparser.h.
//!
//! A parser is immutable after loading and safe to share between threads; each
//! `ap_parse` call uses its own scratch space. Results own their strings until
//! `ap_result_free`.

use std::ffi::{c_char, CStr, CString};
use std::ptr;
use std::sync::RwLock;

use crate::compat;
use crate::{Component, Parser};

pub struct ApParser(Parser);

pub struct ApResult {
    comps: Vec<Component>,
    labels: Vec<CString>,
    values: Vec<CString>,
}

/// One component. Strings are NUL-terminated UTF-8 owned by the result.
#[repr(C)]
pub struct ApComponent {
    pub label: *const c_char,
    pub value: *const c_char,
    /// offsets into the input, in Unicode code points
    pub start: usize,
    pub end: usize,
    /// offsets into the input, in UTF-8 bytes
    pub start_byte: usize,
    pub end_byte: usize,
}

pub struct ApMatches {
    matches: Vec<crate::Match>,
    kinds: Vec<CString>,
    texts: Vec<CString>,
    components: Vec<ApResult>,
}

/// One extracted match. Strings and `components` are owned by the ap_matches.
#[repr(C)]
pub struct ApMatch {
    /// "address" or "phone"
    pub kind: *const c_char,
    pub text: *const c_char,
    pub start: usize,
    pub end: usize,
    pub start_byte: usize,
    pub end_byte: usize,
    /// address score, or -1 for phone matches and models without a score head
    pub score: f32,
    /// read with ap_result_len / ap_result_get; do not free
    pub components: *const ApResult,
}

fn result_from(comps: Vec<Component>) -> ApResult {
    let labels = comps.iter().map(|c| CString::new(c.label).unwrap()).collect();
    let values = comps.iter().map(|c| CString::new(c.value.replace('\0', " ")).unwrap()).collect();
    ApResult { comps, labels, values }
}

fn set_err(err: *mut *mut c_char, msg: String) {
    if !err.is_null() {
        let msg = CString::new(msg.replace('\0', " ")).unwrap();
        unsafe { *err = msg.into_raw() };
    }
}

/// Library version, e.g. "0.1.0". Static string; do not free.
#[no_mangle]
pub extern "C" fn ap_version() -> *const c_char {
    concat!(env!("CARGO_PKG_VERSION"), "\0").as_ptr() as *const c_char
}

/// Load a model.bin from a file path. On failure returns NULL and, if `err` is not
/// NULL, sets `*err` to a message to release with `ap_string_free`.
///
/// # Safety
/// `path` must be a NUL-terminated string.
#[no_mangle]
pub unsafe extern "C" fn ap_parser_open(path: *const c_char, err: *mut *mut c_char) -> *mut ApParser {
    if path.is_null() {
        set_err(err, "path is NULL".into());
        return ptr::null_mut();
    }
    let path = CStr::from_ptr(path).to_string_lossy().into_owned();
    match Parser::from_file(&path) {
        Ok(p) => Box::into_raw(Box::new(ApParser(p))),
        Err(e) => {
            set_err(err, e);
            ptr::null_mut()
        }
    }
}

/// Load a model from bytes in memory (copied; the buffer can be freed afterwards).
///
/// # Safety
/// `data..data+len` must be readable.
#[no_mangle]
pub unsafe extern "C" fn ap_parser_from_bytes(data: *const u8, len: usize, err: *mut *mut c_char) -> *mut ApParser {
    if data.is_null() {
        set_err(err, "data is NULL".into());
        return ptr::null_mut();
    }
    match Parser::from_bytes(std::slice::from_raw_parts(data, len)) {
        Ok(p) => Box::into_raw(Box::new(ApParser(p))),
        Err(e) => {
            set_err(err, e);
            ptr::null_mut()
        }
    }
}

/// # Safety
/// `p` must come from `ap_parser_open`/`ap_parser_from_bytes` (or be NULL), freed once.
#[no_mangle]
pub unsafe extern "C" fn ap_parser_free(p: *mut ApParser) {
    if !p.is_null() {
        drop(Box::from_raw(p));
    }
}

/// Parse `len` bytes of UTF-8 text (invalid sequences are replaced). Never returns NULL
/// for a valid parser. Release with `ap_result_free`.
///
/// # Safety
/// `p` must be a live parser; `text..text+len` must be readable.
#[no_mangle]
pub unsafe extern "C" fn ap_parse(p: *const ApParser, text: *const c_char, len: usize) -> *mut ApResult {
    if p.is_null() {
        return ptr::null_mut();
    }
    let bytes = if text.is_null() { &[][..] } else { std::slice::from_raw_parts(text as *const u8, len) };
    let text = String::from_utf8_lossy(bytes);
    Box::into_raw(Box::new(result_from((*p).0.parse(&text))))
}

/// Find addresses and phone numbers anywhere in `len` bytes of UTF-8 text (a web page, an
/// email). Address matches scoring below `min_score` are dropped (0.5 is a good default).
/// Release with `ap_matches_free`.
///
/// # Safety
/// `p` must be a live parser; `text..text+len` must be readable.
#[no_mangle]
pub unsafe extern "C" fn ap_extract(p: *const ApParser, text: *const c_char, len: usize, min_score: f32) -> *mut ApMatches {
    if p.is_null() {
        return ptr::null_mut();
    }
    let bytes = if text.is_null() { &[][..] } else { std::slice::from_raw_parts(text as *const u8, len) };
    let text = String::from_utf8_lossy(bytes);
    let matches = (*p).0.extract(&text, min_score);
    let kinds = matches.iter().map(|m| CString::new(m.kind).unwrap()).collect();
    let texts = matches.iter().map(|m| CString::new(m.text.replace('\0', " ")).unwrap()).collect();
    let components = matches.iter().map(|m| result_from(m.components.clone())).collect();
    Box::into_raw(Box::new(ApMatches { matches, kinds, texts, components }))
}

/// Number of matches.
///
/// # Safety
/// `m` must be live or NULL.
#[no_mangle]
pub unsafe extern "C" fn ap_matches_len(m: *const ApMatches) -> usize {
    m.as_ref().map_or(0, |m| m.matches.len())
}

/// Match `i` (in text order). Out-of-range `i` gives NULL strings.
///
/// # Safety
/// `m` must be live.
#[no_mangle]
pub unsafe extern "C" fn ap_matches_get(m: *const ApMatches, i: usize) -> ApMatch {
    match m.as_ref().and_then(|m| m.matches.get(i).map(|x| (m, x))) {
        Some((m, x)) => ApMatch {
            kind: m.kinds[i].as_ptr(),
            text: m.texts[i].as_ptr(),
            start: x.start,
            end: x.end,
            start_byte: x.start_byte,
            end_byte: x.end_byte,
            score: x.score.unwrap_or(-1.0),
            components: &m.components[i],
        },
        None => ApMatch {
            kind: ptr::null(),
            text: ptr::null(),
            start: 0,
            end: 0,
            start_byte: 0,
            end_byte: 0,
            score: -1.0,
            components: ptr::null(),
        },
    }
}

/// # Safety
/// `m` must come from `ap_extract` (or be NULL), freed once.
#[no_mangle]
pub unsafe extern "C" fn ap_matches_free(m: *mut ApMatches) {
    if !m.is_null() {
        drop(Box::from_raw(m));
    }
}

/// Probability (0..1) that `len` bytes of UTF-8 text contain an address, or -1 if the
/// model has no address-score head (or `p` is NULL).
///
/// # Safety
/// `p` must be a live parser or NULL; `text..text+len` must be readable.
#[no_mangle]
pub unsafe extern "C" fn ap_address_score(p: *const ApParser, text: *const c_char, len: usize) -> f32 {
    if p.is_null() {
        return -1.0;
    }
    let bytes = if text.is_null() { &[][..] } else { std::slice::from_raw_parts(text as *const u8, len) };
    (*p).0.address_score(&String::from_utf8_lossy(bytes)).unwrap_or(-1.0)
}

/// Number of components in a result.
///
/// # Safety
/// `r` must be a live result or NULL.
#[no_mangle]
pub unsafe extern "C" fn ap_result_len(r: *const ApResult) -> usize {
    if r.is_null() {
        0
    } else {
        (*r).comps.len()
    }
}

/// Component `i` (0-based, in input order). Its strings live until `ap_result_free`.
/// Out-of-range `i` gives a component with NULL strings.
///
/// # Safety
/// `r` must be a live result.
#[no_mangle]
pub unsafe extern "C" fn ap_result_get(r: *const ApResult, i: usize) -> ApComponent {
    match r.as_ref().and_then(|r| r.comps.get(i).map(|c| (r, c))) {
        Some((r, c)) => ApComponent {
            label: r.labels[i].as_ptr(),
            value: r.values[i].as_ptr(),
            start: c.start,
            end: c.end,
            start_byte: c.start_byte,
            end_byte: c.end_byte,
        },
        None => ApComponent {
            label: ptr::null(),
            value: ptr::null(),
            start: 0,
            end: 0,
            start_byte: 0,
            end_byte: 0,
        },
    }
}

/// # Safety
/// `r` must come from `ap_parse` (or be NULL), freed once.
#[no_mangle]
pub unsafe extern "C" fn ap_result_free(r: *mut ApResult) {
    if !r.is_null() {
        drop(Box::from_raw(r));
    }
}

/// Optional NUL-terminated string argument: NULL or empty is None.
unsafe fn opt_str(p: *const c_char) -> Option<String> {
    if p.is_null() {
        return None;
    }
    let s = CStr::from_ptr(p).to_string_lossy().into_owned();
    (!s.is_empty()).then_some(s)
}

fn split_langs(lang: Option<String>) -> Option<Vec<String>> {
    lang.map(|l| l.split(',').map(|x| x.trim().to_string()).filter(|x| !x.is_empty()).collect())
}

/// Expand abbreviations in the street, unit and region values of a parse result: a new result
/// with the same labels and offsets whose values are normalized ("N Main St" becomes "North
/// Main Street", "CA" becomes "California"). `lang` (a code, or several separated by commas) and
/// `country` (a code or name) may be NULL: the country then comes from a country component, else
/// the language is guessed. Release with `ap_result_free`.
///
/// # Safety
/// `r` must be a live result; `lang` and `country` NULL or NUL-terminated.
#[no_mangle]
pub unsafe extern "C" fn ap_result_normalize(r: *const ApResult, lang: *const c_char, country: *const c_char) -> *mut ApResult {
    if r.is_null() {
        return ptr::null_mut();
    }
    let r = &*r;
    let pairs: Vec<(&str, &str)> = r.comps.iter().map(|c| (c.label, c.value.as_str())).collect();
    let lang = split_langs(opt_str(lang));
    let values = crate::normalize::normalize(&pairs, lang.as_deref(), opt_str(country).as_deref());
    let comps = r.comps.iter().zip(values).map(|(c, v)| Component { value: v, ..c.clone() }).collect();
    Box::into_raw(Box::new(result_from(comps)))
}

/// Normalize one value on its own: `label` is "street", "unit" or "region" (anything else comes
/// back unchanged); `lang` and `country` as for `ap_result_normalize` (NULL for none); `postcode`
/// (NULL for none) helps pick the country of an ambiguous region code. Returns a new string to
/// release with `ap_string_free`.
///
/// # Safety
/// `text..text+len` must be readable; the other arguments NULL or NUL-terminated.
#[no_mangle]
pub unsafe extern "C" fn ap_normalize_value(
    label: *const c_char, text: *const c_char, len: usize, lang: *const c_char, country: *const c_char,
    postcode: *const c_char,
) -> *mut c_char {
    let label = opt_str(label).unwrap_or_default();
    let text = String::from_utf8_lossy(if len == 0 { &[] } else { std::slice::from_raw_parts(text as *const u8, len) }).into_owned();
    let postcode = opt_str(postcode);
    let mut pairs = vec![(label.as_str(), text.as_str())];
    if let Some(pc) = postcode.as_deref() {
        pairs.push(("postcode", pc));
    }
    let lang = split_langs(opt_str(lang));
    let out = crate::normalize::normalize(&pairs, lang.as_deref(), opt_str(country).as_deref()).remove(0);
    CString::new(out.replace('\0', " ")).unwrap().into_raw()
}

/// Release an error string.
///
/// # Safety
/// `s` must come from this library (or be NULL), freed once.
#[no_mangle]
pub unsafe extern "C" fn ap_string_free(s: *mut c_char) {
    if !s.is_null() {
        drop(CString::from_raw(s));
    }
}

// ---------------------------------------------------------------------------------------
// libpostal-compatible interface (bindings/c/libpostal/libpostal.h): the parser half of
// libpostal's API, so C code can switch by linking -laddressparser instead of -lpostal.
// The model comes from compat::default_model_path() or libpostal_setup_parser_datadir().

static GLOBAL: RwLock<Option<Parser>> = RwLock::new(None);

#[repr(C)]
pub struct LibpostalResponse {
    pub num_components: usize,
    pub components: *mut *mut c_char,
    pub labels: *mut *mut c_char,
}

#[repr(C)]
#[derive(Clone, Copy)]
pub struct LibpostalOptions {
    pub language: *mut c_char,
    pub country: *mut c_char,
}

fn global_load(path: std::path::PathBuf) -> bool {
    let mut g = GLOBAL.write().unwrap_or_else(|e| e.into_inner());
    if g.is_some() {
        return true;
    }
    match Parser::from_file(&path) {
        Ok(p) => {
            *g = Some(p);
            true
        }
        Err(e) => {
            eprintln!("{}", compat::missing_model_message(&path, &e));
            false
        }
    }
}

/// libpostal loads several models here; we have nothing to do until the parser.
#[no_mangle]
pub extern "C" fn libpostal_setup() -> bool {
    true
}

/// # Safety
/// `datadir` is ignored; accepted for compatibility.
#[no_mangle]
pub unsafe extern "C" fn libpostal_setup_datadir(_datadir: *mut c_char) -> bool {
    true
}

#[no_mangle]
pub extern "C" fn libpostal_teardown() {}

/// Load the model from the default location (see compat::default_model_path).
#[no_mangle]
pub extern "C" fn libpostal_setup_parser() -> bool {
    global_load(compat::default_model_path())
}

/// Load `datadir`/model.bin (or `datadir` itself if it is a file).
///
/// # Safety
/// `datadir` must be NULL or a NUL-terminated string.
#[no_mangle]
pub unsafe extern "C" fn libpostal_setup_parser_datadir(datadir: *mut c_char) -> bool {
    if datadir.is_null() {
        return libpostal_setup_parser();
    }
    let dir = std::path::PathBuf::from(CStr::from_ptr(datadir).to_string_lossy().into_owned());
    global_load(if dir.is_file() { dir } else { dir.join("model.bin") })
}

#[no_mangle]
pub extern "C" fn libpostal_teardown_parser() {
    *GLOBAL.write().unwrap_or_else(|e| e.into_inner()) = None;
}

#[no_mangle]
pub extern "C" fn libpostal_get_address_parser_default_options() -> LibpostalOptions {
    LibpostalOptions { language: ptr::null_mut(), country: ptr::null_mut() }
}

fn c_strings(v: Vec<String>) -> *mut *mut c_char {
    let mut ptrs: Vec<*mut c_char> =
        v.into_iter().map(|s| CString::new(s.replace('\0', " ")).unwrap().into_raw()).collect();
    ptrs.shrink_to_fit();
    let p = ptrs.as_mut_ptr();
    std::mem::forget(ptrs);
    p
}

/// Parse an address; `options` (language, country) are accepted and ignored, since the
/// model is multilingual. Returns NULL if no parser is loaded. Free with
/// libpostal_address_parser_response_destroy.
///
/// # Safety
/// `address` must be a NUL-terminated string.
#[no_mangle]
pub unsafe extern "C" fn libpostal_parse_address(address: *mut c_char, _options: LibpostalOptions) -> *mut LibpostalResponse {
    if address.is_null() {
        return ptr::null_mut();
    }
    let g = GLOBAL.read().unwrap_or_else(|e| e.into_inner());
    let Some(parser) = g.as_ref() else {
        eprintln!("addressparser: call libpostal_setup_parser() before libpostal_parse_address()");
        return ptr::null_mut();
    };
    let text = CStr::from_ptr(address).to_string_lossy();
    let pairs = compat::to_libpostal(&parser.parse(&text));
    let n = pairs.len();
    let (values, labels): (Vec<String>, Vec<String>) = pairs.into_iter().map(|(v, l)| (v, l.to_string())).unzip();
    Box::into_raw(Box::new(LibpostalResponse { num_components: n, components: c_strings(values), labels: c_strings(labels) }))
}

/// # Safety
/// `r` must come from libpostal_parse_address (or be NULL), freed once.
#[no_mangle]
pub unsafe extern "C" fn libpostal_address_parser_response_destroy(r: *mut LibpostalResponse) {
    if r.is_null() {
        return;
    }
    let r = Box::from_raw(r);
    for arr in [r.components, r.labels] {
        let v = Vec::from_raw_parts(arr, r.num_components, r.num_components);
        for s in v {
            drop(CString::from_raw(s));
        }
    }
}
