//! Find addresses and phone numbers anywhere in a long text (a web page, an email, a
//! pasted document).
//!
//! The tagger was trained on single addresses up to ~48 tokens, and `Parser::parse` reads at
//! most `MAX_LEN` characters. `extract` instead tokenizes the whole text and runs the tagger
//! over overlapping windows of `WINDOW` tokens, keeping each window's centre predictions (a
//! token's tag depends on ~15 tokens either side). Address components that sit close together
//! become one address match, which is re-parsed on its own to get clean components and an
//! address score; each phone span becomes a phone match.

use crate::{char_tags, decode, token_features, tokenize, Component, FeatureConfig, Parser, Scratch};

/// Tokens per tagger window (the training length) and tokens of context discarded at each
/// window edge.
pub const WINDOW: usize = 48;
pub const MARGIN: usize = 12;
/// Address components further apart than this (in characters of separators) start a new match.
const MAX_GAP: usize = 6;

#[derive(Debug, Clone, PartialEq)]
pub struct Match {
    /// "address" or "phone"
    pub kind: &'static str,
    pub text: String,
    /// offsets into the text as given: code points and UTF-8 bytes
    pub start: usize,
    pub end: usize,
    pub start_byte: usize,
    pub end_byte: usize,
    /// address score of the match on its own (None for phone matches, or a model without one)
    pub score: Option<f32>,
    /// components, with offsets into the whole text (a phone match has one phone component)
    pub components: Vec<Component>,
}

/// Normalized chars (newlines -> ", " as in parsing, no length cap) and, per char, the
/// (code point, byte, byte length) of the input char it came from.
pub(crate) fn normalize(text: &str, chars: &mut Vec<char>, orig: &mut Vec<(usize, usize, usize)>, cap: usize) {
    chars.clear();
    orig.clear();
    let mut in_nl = false;
    let mut byte = 0;
    for (cp, c) in text.chars().enumerate() {
        let here = (cp, byte, c.len_utf8());
        byte += c.len_utf8();
        if c == '\r' || c == '\n' {
            if !in_nl {
                chars.push(',');
                chars.push(' ');
                orig.push(here);
                orig.push(here);
            }
            in_nl = true;
            continue;
        }
        in_nl = false;
        chars.push(c);
        orig.push(here);
        if chars.len() >= cap {
            break;
        }
    }
    chars.truncate(cap);
    orig.truncate(cap);
}

/// In running text a lone capitalised word ("Catering") parses as a plausible city or
/// street. An extracted address needs a house number or postcode, or three different
/// kinds of component (street + city + region, say).
fn substantial(comps: &[Component]) -> bool {
    let labels: Vec<&str> = comps.iter().map(|c| c.label).filter(|&l| l != "phone").collect();
    if labels.iter().any(|&l| l == "house_number" || l == "postcode") {
        return true;
    }
    let mut distinct = labels.clone();
    distinct.sort_unstable();
    distinct.dedup();
    distinct.len() >= 3
}

impl Parser {
    /// Per-token tags for the whole of `s.chars`/`s.toks`, by overlapping windows.
    fn tag_long(&self, s: &mut Scratch, all_tags: &mut Vec<usize>) {
        let n = s.toks.len();
        all_tags.clear();
        all_tags.resize(n, 0);
        let fc = FeatureConfig {
            table_size: self.model.cfg.table_size,
            max_ngrams: self.model.cfg.max_ngrams,
            max_token_chars: self.model.cfg.max_token_chars,
        };
        let stride = WINDOW - 2 * MARGIN;
        let mut ws = 0;
        loop {
            let we = (ws + WINDOW).min(n);
            let win = &s.toks[ws..we];
            token_features(&s.chars, win, &fc, &mut s.folded, &mut s.feats, &mut s.offsets);
            self.model.forward(&s.feats, &s.offsets, &mut s.work, &mut s.tok_tags);
            let keep_from = if ws == 0 { 0 } else { MARGIN };
            let keep_to = if we == n { we - ws } else { WINDOW - MARGIN };
            all_tags[ws + keep_from..ws + keep_to].copy_from_slice(&s.tok_tags[keep_from..keep_to]);
            if we == n {
                break;
            }
            ws += stride;
        }
    }

    /// Addresses and phone numbers found anywhere in `text`, in order. Address matches whose
    /// score is below `min_score` are dropped (pass 0.0 to keep all).
    pub fn extract(&self, text: &str, min_score: f32) -> Vec<Match> {
        let mut s = Scratch::default();
        normalize(text, &mut s.chars, &mut s.orig, usize::MAX);
        tokenize(&s.chars, &mut s.toks);
        if s.toks.is_empty() {
            return Vec::new();
        }
        let mut tags = Vec::new();
        self.tag_long(&mut s, &mut tags);
        char_tags(s.chars.len(), &s.toks, &tags, &mut s.char_tags);
        decode(&s.chars, &s.char_tags, self.unit_label, self.phone_label, &mut s.spans);

        let to_input = |a: usize, b: usize| -> (usize, usize, usize, usize) {
            let (start, start_byte, _) = s.orig[a];
            let (last, last_byte, last_len) = s.orig[b - 1];
            (start, last + 1, start_byte, last_byte + last_len)
        };
        let gap_ok = |a: usize, b: usize| -> bool {
            b - a <= MAX_GAP && s.chars[a..b].iter().all(|c| matches!(c, ' ' | ',' | ';' | '-' | '–' | '/' | '|' | '·' | '.'))
        };

        let mut out = Vec::new();
        let spans = s.spans.clone();
        let mut i = 0;
        while i < spans.len() {
            let (lab, a, b) = spans[i];
            if lab == self.phone_label {
                let (start, end, start_byte, end_byte) = to_input(a, b);
                let value = text[start_byte..end_byte].to_string();
                out.push(Match {
                    kind: "phone",
                    text: value.clone(),
                    start, end, start_byte, end_byte,
                    score: None,
                    components: vec![Component { label: self.labels[lab], value, start, end, start_byte, end_byte }],
                });
                i += 1;
                continue;
            }
            // a run of address components with only separators between them
            let mut j = i + 1;
            let mut last_end = b;
            while j < spans.len() && spans[j].0 != self.phone_label && gap_ok(last_end, spans[j].1) {
                last_end = spans[j].2;
                j += 1;
            }
            let (start, end, start_byte, end_byte) = to_input(a, last_end);
            let region = &text[start_byte..end_byte];
            // re-parse the match on its own for clean components and a score
            let mut rs = Scratch::default();
            let (comps, score) = self.parse_scored_with(region, &mut rs);
            if score.map_or(true, |sc| sc >= min_score) && substantial(&comps) {
                let components = comps
                    .into_iter()
                    .filter(|c| c.label != "phone")
                    .map(|c| Component {
                        start: c.start + start,
                        end: c.end + start,
                        start_byte: c.start_byte + start_byte,
                        end_byte: c.end_byte + start_byte,
                        ..c
                    })
                    .collect();
                out.push(Match { kind: "address", text: region.to_string(), start, end, start_byte, end_byte, score, components });
            }
            i = j;
        }
        out
    }
}
