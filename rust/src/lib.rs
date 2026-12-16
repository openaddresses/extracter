//! Fast multilingual address parser.
//!
//! Native runtime for the token-level tagger trained in `training/train_tok.py`.
//! Tokenization and feature hashing mirror `src/addressparser/tokens.py`
//! exactly; see that file for the rules.

use std::fs;
use std::path::Path;

use serde::Deserialize;
use unicode_general_category::{get_general_category, GeneralCategory as GC};
use unicode_normalization::UnicodeNormalization;

mod model;
pub mod compat;
pub mod extract;
pub mod normalize;
pub use extract::Match;
#[cfg(feature = "python")]
mod python;
#[cfg(target_arch = "wasm32")]
mod wasm;
#[cfg(not(target_arch = "wasm32"))]
pub mod capi;

pub use model::{Model, Work};

const FNV_OFFSET: u64 = 0xcbf2_9ce4_8422_2325;
const FNV_PRIME: u64 = 0x0000_0100_0000_01b3;
pub const MAX_LEN: usize = 256;

// ------------------------------------------------------------------ text helpers

/// Python's str.isspace(): Unicode White_Space plus the information separators.
#[inline]
pub fn is_space(c: char) -> bool {
    c.is_whitespace() || ('\u{1c}'..='\u{1f}').contains(&c)
}

#[inline]
fn is_ideo(c: char) -> bool {
    let cp = c as u32;
    (0x4E00..=0x9FFF).contains(&cp)
        || (0x3400..=0x4DBF).contains(&cp)
        || (0x20000..=0x2FFFF).contains(&cp)
        || (0xF900..=0xFAFF).contains(&cp)
        || (0x3040..=0x30FF).contains(&cp)
        || (0x31F0..=0x31FF).contains(&cp)
        || (0xFF66..=0xFF9F).contains(&cp)
}

#[inline]
fn is_letter(g: GC) -> bool {
    matches!(g, GC::UppercaseLetter | GC::LowercaseLetter | GC::TitlecaseLetter | GC::ModifierLetter | GC::OtherLetter)
}

#[inline]
fn is_mark(g: GC) -> bool {
    matches!(g, GC::NonspacingMark | GC::SpacingMark | GC::EnclosingMark)
}

#[inline]
fn is_number(g: GC) -> bool {
    matches!(g, GC::DecimalNumber | GC::LetterNumber | GC::OtherNumber)
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum Class {
    Space,
    Ideo,
    Digit,
    Letter,
    Other,
}

#[inline]
fn char_class(c: char) -> Class {
    if is_space(c) {
        return Class::Space;
    }
    if is_ideo(c) {
        return Class::Ideo;
    }
    let g = get_general_category(c);
    if g == GC::DecimalNumber {
        Class::Digit
    } else if is_letter(g) || is_mark(g) || is_number(g) {
        Class::Letter
    } else {
        Class::Other
    }
}

/// NFKC-normalize one character, keep its first char, lower-case it.
#[inline]
pub fn fold(c: char) -> char {
    if c.is_ascii() {
        return c.to_ascii_lowercase();
    }
    let n = std::iter::once(c).nfkc().next().unwrap_or(c);
    n.to_lowercase().next().unwrap_or(n)
}

/// Token (start, end) offsets in chars.
pub fn tokenize(chars: &[char], out: &mut Vec<(usize, usize)>) {
    out.clear();
    let mut start: Option<usize> = None;
    let mut prev = Class::Space;
    for (i, &c) in chars.iter().enumerate() {
        let cl = char_class(c);
        if let Some(s) = start {
            if cl != prev || cl == Class::Ideo || cl == Class::Other {
                out.push((s, i));
                start = None;
            }
        }
        prev = cl;
        if cl == Class::Space {
            continue;
        }
        if start.is_none() {
            start = Some(i);
        }
    }
    if let Some(s) = start {
        out.push((s, chars.len()));
    }
}

// ------------------------------------------------------------------ feature hashing

#[derive(Clone, Copy)]
struct Fnv(u64);

impl Fnv {
    #[inline]
    fn new() -> Self {
        Fnv(FNV_OFFSET)
    }
    #[inline]
    fn bytes(mut self, b: &[u8]) -> Self {
        for &x in b {
            self.0 = (self.0 ^ x as u64).wrapping_mul(FNV_PRIME);
        }
        self
    }
    #[inline]
    fn ch(self, c: char) -> Self {
        let mut buf = [0u8; 4];
        self.bytes(c.encode_utf8(&mut buf).as_bytes())
    }
}

fn shape_char(c: char) -> char {
    match get_general_category(c) {
        GC::DecimalNumber => 'd',
        GC::UppercaseLetter | GC::TitlecaseLetter => 'X',
        GC::LowercaseLetter => 'x',
        g if is_letter(g) || is_mark(g) => 'o',
        _ => c,
    }
}

pub struct FeatureConfig {
    pub table_size: u64,
    pub max_ngrams: usize,
    pub max_token_chars: usize,
}

/// Hashed feature ids for every token, flattened; `offsets[k]..offsets[k+1]` are token k's.
pub fn token_features(
    chars: &[char],
    toks: &[(usize, usize)],
    cfg: &FeatureConfig,
    folded: &mut Vec<char>,
    feats: &mut Vec<u32>,
    offsets: &mut Vec<usize>,
) {
    feats.clear();
    offsets.clear();
    offsets.push(0);
    let n = toks.len();
    let ts = cfg.table_size;
    let push = |h: Fnv, feats: &mut Vec<u32>| feats.push((h.0 % ts) as u32);
    // fold every token once; token k's folded chars are folded[fo[k]..fo[k + 1]]
    folded.clear();
    let mut fo = Vec::with_capacity(n + 1);
    fo.push(0);
    for &(a, b) in toks {
        folded.extend(chars[a..b].iter().take(cfg.max_token_chars).map(|&c| fold(c)));
        fo.push(folded.len());
    }
    let hash_chars = |h: Fnv, cs: &[char]| cs.iter().fold(h, |h, &c| h.ch(c));
    for (k, &(a, b)) in toks.iter().enumerate() {
        let raw = &chars[a..b];
        let cur = &folded[fo[k]..fo[k + 1]];
        let prev: &[char] = if k > 0 { &folded[fo[k - 1]..fo[k]] } else { &['^'] };
        let next: &[char] = if k + 1 < n { &folded[fo[k + 1]..fo[k + 2]] } else { &['$'] };

        push(hash_chars(Fnv::new().bytes(b"w:"), cur), feats);
        let mut h = Fnv::new().bytes(b"s:");
        let mut last = ['\0'; 3];
        let mut len = 0usize;
        for &c in raw.iter().take(cfg.max_token_chars) {
            let s = shape_char(c);
            if len >= 3 && last[0] == s && last[1] == s && last[2] == s {
                continue;
            }
            h = h.ch(s);
            last = [last[1], last[2], s];
            len += 1;
        }
        push(h, feats);
        push(hash_chars(Fnv::new().bytes(b"p:"), prev), feats);
        push(hash_chars(Fnv::new().bytes(b"n:"), next), feats);
        push(hash_chars(hash_chars(Fnv::new().bytes(b"pb:"), prev).ch('|'), cur), feats);
        push(hash_chars(hash_chars(Fnv::new().bytes(b"nb:"), cur).ch('|'), next), feats);

        if a > 0 && is_space(chars[a - 1]) {
            push(Fnv::new().bytes(b"sb"), feats);
        }
        if b < chars.len() && is_space(chars[b]) {
            push(Fnv::new().bytes(b"sa"), feats);
        }
        if k == 0 {
            push(Fnv::new().bytes(b"first"), feats);
        }
        if k + 1 == n {
            push(Fnv::new().bytes(b"last"), feats);
        }
        if cur.len() > 1 {
            // "<" + folded + ">" n-grams of sizes 2, 3, 4, in that order, capped
            let m = cur.len() + 2;
            let at = |i: usize| -> char {
                if i == 0 {
                    '<'
                } else if i == m - 1 {
                    '>'
                } else {
                    cur[i - 1]
                }
            };
            let mut count = 0;
            'outer: for size in 2..=4usize {
                if m < size {
                    continue;
                }
                for i in 0..=(m - size) {
                    if count >= cfg.max_ngrams {
                        break 'outer;
                    }
                    let mut h = Fnv::new().bytes(b"g:");
                    for j in i..i + size {
                        h = h.ch(at(j));
                    }
                    push(h, feats);
                    count += 1;
                }
            }
        }
        offsets.push(feats.len());
    }
}

// ------------------------------------------------------------------ decoding

/// Expand token tags to per-char tags; whitespace inside a span gets its inside tag.
fn char_tags(n_chars: usize, toks: &[(usize, usize)], tok_tags: &[usize], out: &mut Vec<usize>) {
    out.clear();
    out.resize(n_chars, 0);
    let mut prev: Option<(usize, usize)> = None; // (end, tag)
    for (&(a, b), &t) in toks.iter().zip(tok_tags) {
        if t != 0 {
            let lab = (t - 1) / 2;
            let begin = (t - 1) % 2 == 0;
            if let Some((pe, pt)) = prev {
                if !begin && pt != 0 && (pt - 1) / 2 == lab {
                    for x in out.iter_mut().take(a).skip(pe) {
                        *x = 2 + 2 * lab;
                    }
                }
            }
            out[a] = if begin { 1 + 2 * lab } else { 2 + 2 * lab };
            for x in out.iter_mut().take(b).skip(a + 1) {
                *x = 2 + 2 * lab;
            }
        }
        prev = Some((b, t));
    }
}

const EDGE: &[char] = &[' ', ',', ';', ':', '\t', '\n', '-', '–', '—', '/', '|', '(', ')', '.'];

/// The model sometimes starts a dotted or dashed phone number one group late in running text
/// ("line at 617.555.0150" -> "555.0150"). Take in up to two directly preceding digit groups
/// (1-4 digits) joined by the same separator the number already uses, back to `floor`.
fn extend_phone_back(chars: &[char], mut a: usize, b: usize, floor: usize) -> usize {
    for _ in 0..2 {
        if a < 2 || !matches!(chars[a - 1], '.' | '-') || !chars[a..b].contains(&chars[a - 1]) {
            break;
        }
        let mut s = a - 1;
        while s > floor && a - 1 - s < 4 && chars[s - 1].is_ascii_digit() {
            s -= 1;
        }
        let sep = chars[a - 1];
        if s == a - 1 || (s > 0 && (chars[s - 1].is_alphanumeric() || (matches!(chars[s - 1], '.' | '-' | ',') && chars[s - 1] != sep))) {
            break;
        }
        a = s;
    }
    a
}

/// Per-char tags -> (label index, start, end) spans, trimmed like parser.decode().
fn decode(chars: &[char], tags: &[usize], unit_label: usize, phone_label: usize, out: &mut Vec<(usize, usize, usize)>) {
    out.clear();
    let mut spans: Vec<(usize, usize, usize)> = Vec::new();
    let mut cur: Option<(usize, usize, usize)> = None;
    for (i, &t) in tags.iter().enumerate() {
        if t == 0 {
            if let Some(c) = cur {
                if !is_space(chars[i]) {
                    spans.push(c);
                    cur = None;
                }
            }
            continue;
        }
        let lab = (t - 1) / 2;
        let begin = (t - 1) % 2 == 0;
        if let Some(c) = cur {
            if c.0 != lab || begin {
                spans.push(c);
                cur = None;
            }
        }
        cur = match cur {
            None => Some((lab, i, i + 1)),
            Some((l, a, _)) => Some((l, a, i + 1)),
        };
    }
    if let Some(c) = cur {
        spans.push(c);
    }
    for (lab, mut a, mut b) in spans {
        while a < b
            && EDGE.contains(&chars[a])
            && !(lab == unit_label && chars[a] == '#')
            && !(lab == phone_label && chars[a] == '(')
        {
            a += 1;
        }
        while b > a
            && EDGE.contains(&chars[b - 1])
            && !(chars[b - 1] == '.' && b - a > 2 && chars[b - 2].is_alphabetic())
            && !(lab == phone_label && chars[b - 1] == ')' && chars[a..b].contains(&'('))
        {
            b -= 1;
        }
        if b <= a {
            continue;
        }
        // pieces of one phone number ("555-123-4567") split by a single space, dash or dot;
        // " - " and the like usually separate two numbers
        if let Some(last) = out.last_mut() {
            if lab == phone_label && last.0 == phone_label && a == last.2 + 1 && matches!(chars[last.2], ' ' | '-' | '.') {
                last.2 = b;
                continue;
            }
        }
        out.push((lab, a, b));
    }
    for k in 0..out.len() {
        if out[k].0 == phone_label {
            let floor = if k > 0 { out[k - 1].2 } else { 0 };
            out[k].1 = extend_phone_back(chars, out[k].1, out[k].2, floor);
        }
    }
}

// ------------------------------------------------------------------ public API

#[derive(Deserialize)]
pub(crate) struct Config {
    pub table_size: u64,
    pub dim: usize,
    pub conv: usize,
    pub layers: usize,
    pub dilations: Vec<usize>,
    pub max_ngrams: usize,
    pub max_token_chars: usize,
    pub labels: Vec<String>,
    /// optional stage-1 finder over the same embeddings (see Model::find)
    #[serde(default)]
    pub finder: Option<FinderConfig>,
}

#[derive(Deserialize)]
pub(crate) struct FinderConfig {
    pub conv: usize,
    pub dilations: Vec<usize>,
}

/// One parsed component: its label and the slice of the input it covers.
///
/// `start`/`end` count Unicode code points and `start_byte`/`end_byte` count UTF-8
/// bytes, both into the text exactly as given (`value == &text[start_byte..end_byte]`).
#[derive(Debug, Clone, PartialEq)]
pub struct Component {
    pub label: &'static str,
    pub value: String,
    pub start: usize,
    pub end: usize,
    pub start_byte: usize,
    pub end_byte: usize,
}

pub struct Parser {
    model: Model,
    labels: Vec<&'static str>,
    unit_label: usize,
    phone_label: usize,
}

/// Reusable buffers so parsing allocates almost nothing per call.
#[derive(Default)]
pub struct Scratch {
    chars: Vec<char>,
    /// for each char in `chars`: (code point index, byte index, byte length) of the input char it came from
    orig: Vec<(usize, usize, usize)>,
    toks: Vec<(usize, usize)>,
    folded: Vec<char>,
    feats: Vec<u32>,
    offsets: Vec<usize>,
    tok_tags: Vec<usize>,
    char_tags: Vec<usize>,
    spans: Vec<(usize, usize, usize)>,
    work: model::Work,
}

impl Parser {
    pub fn from_file(path: impl AsRef<Path>) -> Result<Self, String> {
        let bytes = fs::read(path.as_ref()).map_err(|e| format!("reading model: {e}"))?;
        Self::from_bytes(&bytes)
    }

    pub fn from_bytes(bytes: &[u8]) -> Result<Self, String> {
        let model = Model::load(bytes)?;
        let labels: Vec<&'static str> =
            model.cfg.labels.iter().map(|s| &*Box::leak(s.clone().into_boxed_str())).collect();
        let unit_label = labels.iter().position(|&l| l == "unit").unwrap_or(usize::MAX);
        let phone_label = labels.iter().position(|&l| l == "phone").unwrap_or(usize::MAX);
        Ok(Parser { model, labels, unit_label, phone_label })
    }

    pub fn model(&self) -> &Model {
        &self.model
    }

    /// Feature hashing settings of the loaded model.
    pub fn feature_config(&self) -> FeatureConfig {
        FeatureConfig {
            table_size: self.model.cfg.table_size,
            max_ngrams: self.model.cfg.max_ngrams,
            max_token_chars: self.model.cfg.max_token_chars,
        }
    }

    pub fn labels(&self) -> &[&'static str] {
        &self.labels
    }

    /// Parse into (label, start, end) char spans of the normalized text left in `s.chars`.
    pub fn parse_spans(&self, text: &str, s: &mut Scratch) -> usize {
        // newlines -> ", " (as the Python parser does), cap length
        extract::normalize(text, &mut s.chars, &mut s.orig, MAX_LEN);
        tokenize(&s.chars, &mut s.toks);
        if s.toks.is_empty() {
            s.spans.clear();
            s.work.score = self.model.has_score().then_some(0.0);
            return 0;
        }
        let fc = FeatureConfig {
            table_size: self.model.cfg.table_size,
            max_ngrams: self.model.cfg.max_ngrams,
            max_token_chars: self.model.cfg.max_token_chars,
        };
        token_features(&s.chars, &s.toks, &fc, &mut s.folded, &mut s.feats, &mut s.offsets);
        self.model.forward(&s.feats, &s.offsets, &mut s.work, &mut s.tok_tags);
        char_tags(s.chars.len(), &s.toks, &s.tok_tags, &mut s.char_tags);
        decode(&s.chars, &s.char_tags, self.unit_label, self.phone_label, &mut s.spans);
        s.spans.len()
    }

    pub fn debug_features(&self, text: &str) -> Vec<Vec<u32>> {
        let chars: Vec<char> = text.chars().collect();
        let mut toks = Vec::new();
        tokenize(&chars, &mut toks);
        let fc = FeatureConfig {
            table_size: self.model.cfg.table_size,
            max_ngrams: self.model.cfg.max_ngrams,
            max_token_chars: self.model.cfg.max_token_chars,
        };
        let (mut folded, mut feats, mut offsets) = (Vec::new(), Vec::new(), Vec::new());
        token_features(&chars, &toks, &fc, &mut folded, &mut feats, &mut offsets);
        offsets.windows(2).map(|w| feats[w[0]..w[1]].to_vec()).collect()
    }

    pub fn debug_logits(&self, text: &str) -> Vec<f32> {
        let mut s = Scratch::default();
        self.parse_spans(text, &mut s);
        s.work.logits.clone()
    }


    pub fn parse_with(&self, text: &str, s: &mut Scratch) -> Vec<Component> {
        self.parse_spans(text, s);
        s.spans
            .iter()
            .map(|&(l, a, b)| {
                let (start, start_byte, _) = s.orig[a];
                let (last, last_byte, last_len) = s.orig[b - 1];
                let end_byte = last_byte + last_len;
                Component {
                    label: self.labels[l],
                    value: text[start_byte..end_byte].to_string(),
                    start,
                    end: last + 1,
                    start_byte,
                    end_byte,
                }
            })
            .collect()
    }

    pub fn parse(&self, text: &str) -> Vec<Component> {
        let mut s = Scratch::default();
        self.parse_with(text, &mut s)
    }

    /// Whether this model has an address-score head (models trained with negatives).
    pub fn has_score(&self) -> bool {
        self.model.has_score()
    }

    /// Probability (0..1) that `text` contains an address, or None for models without a score head.
    /// Text that is not part of an address is also left out of `parse` results.
    pub fn address_score(&self, text: &str) -> Option<f32> {
        let mut s = Scratch::default();
        self.parse_spans(text, &mut s);
        s.work.score
    }

    /// Components and address score from one pass.
    pub fn parse_scored_with(&self, text: &str, s: &mut Scratch) -> (Vec<Component>, Option<f32>) {
        let comps = self.parse_with(text, s);
        (comps, s.work.score)
    }
}

#[cfg(test)]
mod tests {
    #[test]
    fn phone_takes_in_leading_groups() {
        let t: Vec<char> = "line at 617.555.0150.".chars().collect();
        assert_eq!(super::extend_phone_back(&t, 12, 20, 0), 8);
        let t: Vec<char> = "1.617.555.0150".chars().collect();
        assert_eq!(super::extend_phone_back(&t, 6, 14, 0), 0);
        // a different separator, or a group glued to a word, stays out
        let t: Vec<char> = "617 555.0150 A12.555.0150".chars().collect();
        assert_eq!(super::extend_phone_back(&t, 4, 12, 0), 4);
        assert_eq!(super::extend_phone_back(&t, 17, 25, 0), 17);
    }

    use super::*;

    #[test]
    fn offsets_point_into_the_original_text() {
        let path = std::env::var("ADDRESSPARSER_MODEL")
            .unwrap_or_else(|_| concat!(env!("CARGO_MANIFEST_DIR"), "/../checkpoints/finder-v5/model.bin").into());
        let Ok(p) = Parser::from_file(&path) else { return };  // no model available
        for text in ["10 Downing Street\nLondon SW1A 2AA", "Straße 5\r\n\r\n10115 Berlin", "東京都千代田区千代田1-1"] {
            for c in p.parse(text) {
                assert_eq!(&text[c.start_byte..c.end_byte], c.value);
                let cps: String = text.chars().skip(c.start).take(c.end - c.start).collect();
                assert_eq!(cps, c.value);
            }
        }
    }

    #[test]
    fn extract_finds_addresses_past_the_parse_limit() {
        let path = std::env::var("ADDRESSPARSER_MODEL")
            .unwrap_or_else(|_| concat!(env!("CARGO_MANIFEST_DIR"), "/../checkpoints/finder-v5/model.bin").into());
        let Ok(p) = Parser::from_file(&path) else { return };
        if !p.labels().contains(&"phone") {
            return;
        }
        let filler = "We love hearing from our customers and we are open every day of the week. ".repeat(20);
        let text = format!("{filler}\nJoe's Pizza\n221 Main St\nBoston, MA 02110\nPhone: (617) 555-0134\n{filler}");
        let ms = p.extract(&text, 0.5);
        for m in &ms {
            assert_eq!(&text[m.start_byte..m.end_byte], m.text);
            for c in &m.components {
                assert_eq!(&text[c.start_byte..c.end_byte], c.value);
            }
        }
        let addr: Vec<_> = ms.iter().filter(|m| m.kind == "address").collect();
        assert_eq!(addr.len(), 1, "{ms:?}");
        assert!(addr[0].components.iter().any(|c| c.label == "postcode" && c.value == "02110"));
        assert!(ms.iter().any(|m| m.kind == "phone" && m.text == "(617) 555-0134"));
        let dotted = p.extract("Questions? Call our catering line at 617.555.0150.", 0.5);
        assert!(dotted.iter().any(|m| m.kind == "phone" && m.text == "617.555.0150"), "{dotted:?}");
    }

    #[test]
    fn finder_keeps_what_the_full_pass_finds() {
        let path = std::env::var("ADDRESSPARSER_MODEL")
            .unwrap_or_else(|_| concat!(env!("CARGO_MANIFEST_DIR"), "/../checkpoints/finder-v5/model.bin").into());
        let Ok(p) = Parser::from_file(&path) else { return };
        if !p.has_finder() {
            return;
        }
        let filler = "We love hearing from our customers and we are open every day of the week. ".repeat(30);
        let text = format!(
            "{filler}\nJoe's Pizza Downtown\n221 Main St\nBoston, MA 02110\nPhone: (617) 555-0134\n{filler}\n\
             Joe's Pizza Cambridge\n1450 Massachusetts Ave, Cambridge MA 02138\nTel 617-555-0199\n{filler}"
        );
        let key = |ms: Vec<extract::Match>| -> Vec<(&'static str, String)> { ms.into_iter().map(|m| (m.kind, m.text)).collect() };
        let fast = key(p.extract(&text, 0.5));
        let full = key(p.extract_with(&text, 0.5, None));
        assert_eq!(fast.len(), 4, "{fast:?}");
        assert_eq!(fast, full);
        // the finder marks only a small part of mostly-prose text
        let probs = p.finder_probs(&text);
        let flagged = probs.iter().filter(|x| x.2 >= extract::FIND_THRESHOLD).count();
        assert!(flagged * 5 < probs.len(), "{flagged} of {}", probs.len());
    }

    #[test]
    fn address_score_separates_addresses_from_other_text() {
        let path = std::env::var("ADDRESSPARSER_MODEL")
            .unwrap_or_else(|_| concat!(env!("CARGO_MANIFEST_DIR"), "/../checkpoints/finder-v5/model.bin").into());
        let Ok(p) = Parser::from_file(&path) else { return };
        if !p.has_score() {
            assert_eq!(p.address_score("x"), None);
            return;
        }
        assert!(p.address_score("1600 Pennsylvania Ave NW, Washington, DC 20500").unwrap() > 0.5);
        assert!(p.address_score("hello, how are you doing today?").unwrap() < 0.5);
        assert_eq!(p.address_score("   "), Some(0.0));
    }

    #[test]
    fn tokenizes_like_python() {
        let t: Vec<char> = "Flat 3, 221B Baker St".chars().collect();
        let mut out = Vec::new();
        tokenize(&t, &mut out);
        let words: Vec<String> = out.iter().map(|&(a, b)| t[a..b].iter().collect()).collect();
        assert_eq!(words, ["Flat", "3", ",", "221", "B", "Baker", "St"]);
        let t: Vec<char> = "〒100-8111 東京".chars().collect();
        tokenize(&t, &mut out);
        let words: Vec<String> = out.iter().map(|&(a, b)| t[a..b].iter().collect()).collect();
        assert_eq!(words, ["〒", "100", "-", "8111", "東", "京"]);
    }

    #[test]
    fn fnv_known_vectors() {
        // standard FNV-1a 64 test vectors
        assert_eq!(Fnv::new().0, 0xcbf29ce484222325);
        assert_eq!(Fnv::new().bytes(b"a").0, 0xaf63dc4c8601ec8c);
        assert_eq!(Fnv::new().bytes(b"foobar").0, 0x85944171f73967e8);
    }
}
