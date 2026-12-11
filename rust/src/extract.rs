//! Find addresses and phone numbers anywhere in a long text (a web page, an email, a
//! pasted document).
//!
//! The tagger was trained on single addresses up to ~48 tokens, and `Parser::parse` reads at
//! most `MAX_LEN` characters. `extract` instead tokenizes the whole text and runs the tagger
//! over overlapping windows of `WINDOW` tokens, keeping each window's centre predictions (a
//! token's tag depends on ~15 tokens either side). Address components that sit close together
//! become one address match, which is re-parsed on its own to get clean components and an
//! address score; each phone span becomes a phone match.
//!
//! When the model file has a stage-1 finder, a cheap pass over the whole text first marks the
//! tokens that may belong to an address or phone number, and the tagger only runs over those
//! regions (plus `CONTEXT` tokens either side).

use crate::{char_tags, decode, token_features, tokenize, Component, Parser, Scratch};

/// Tokens per tagger window (the training length) and tokens of context discarded at each
/// window edge.
pub const WINDOW: usize = 48;
pub const MARGIN: usize = 12;
/// Finder probability at or above which a token is looked at by the tagger, and tokens of
/// context added either side of each such run.
pub const FIND_THRESHOLD: f32 = 0.2;
pub const CONTEXT: usize = 4;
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
/// street, and a lone number as a house number. An extracted address needs two different
/// kinds of component including a house number or postcode, three different kinds
/// (street + city + region, say), or a city with its region or country.
fn substantial(comps: &[Component]) -> bool {
    let mut distinct: Vec<&str> = comps.iter().map(|c| c.label).filter(|&l| l != "phone").collect();
    distinct.sort_unstable();
    distinct.dedup();
    let has = |x: &str| distinct.iter().any(|&l| l == x);
    let anchored = has("house_number") || has("postcode");
    // a place named in prose ("a nursing job in Nashville, Tennessee") is a city and its region
    let place = has("city") && (has("region") || has("country"));
    distinct.len() >= 3 || (anchored && distinct.len() >= 2) || place
}

fn is_separator(c: char) -> bool {
    matches!(c, ' ' | ',' | ';' | '-' | '–' | '/' | '|' | '·' | '.' | '~')
}

/// Whether two address components with `gap` between them belong to one match: a few
/// separators, or separators around one short code with a digit in it (the site code in
/// "US-CA-GOLETA-H01 ~ 6380 Hollister Ave").
fn gap_joins(gap: &[char]) -> bool {
    if gap.len() <= MAX_GAP && gap.iter().all(|&c| is_separator(c)) {
        return true;
    }
    if gap.len() > MAX_GAP + 4 {
        return false;
    }
    let code: Vec<char> = gap.iter().copied().skip_while(|&c| is_separator(c)).collect();
    let code: Vec<char> = code.into_iter().take_while(|&c| !is_separator(c)).collect();
    let seps = gap.iter().filter(|&&c| is_separator(c)).count();
    !code.is_empty()
        && code.len() <= 4
        && code.len() + seps == gap.len()
        && code.iter().all(|c| c.is_alphanumeric())
        && code.iter().any(|c| c.is_ascii_digit())
        && gap.first().map_or(false, |&c| is_separator(c))
        && gap.last().map_or(false, |&c| is_separator(c))
}

impl Parser {
    /// Per-token tags for tokens `from..to` of `s.toks`, by overlapping windows; written into
    /// `all_tags[from..to]`.
    fn tag_range(&self, s: &mut Scratch, from: usize, to: usize, all_tags: &mut [usize]) {
        let fc = self.feature_config();
        let stride = WINDOW - 2 * MARGIN;
        let mut ws = from;
        loop {
            let we = (ws + WINDOW).min(to);
            token_features(&s.chars, &s.toks[ws..we], &fc, &mut s.folded, &mut s.feats, &mut s.offsets);
            self.model.forward(&s.feats, &s.offsets, &mut s.work, &mut s.tok_tags);
            let keep_from = if ws == from { 0 } else { MARGIN };
            let keep_to = if we == to { we - ws } else { WINDOW - MARGIN };
            all_tags[ws + keep_from..ws + keep_to].copy_from_slice(&s.tok_tags[keep_from..keep_to]);
            if we == to {
                break;
            }
            ws += stride;
        }
    }

    /// Token ranges the finder marks (probability >= threshold), widened by CONTEXT and merged.
    fn find_regions(&self, s: &mut Scratch, threshold: f32, context: usize) -> Vec<(usize, usize)> {
        let n = s.toks.len();
        token_features(&s.chars, &s.toks, &self.feature_config(), &mut s.folded, &mut s.feats, &mut s.offsets);
        let mut probs = Vec::new();
        self.model.find(&s.feats, &s.offsets, &mut s.work, &mut probs);
        let mut regions: Vec<(usize, usize)> = Vec::new();
        for (t, &p) in probs.iter().enumerate() {
            if p < threshold {
                continue;
            }
            let (a, b) = (t.saturating_sub(context), (t + 1 + context).min(n));
            match regions.last_mut() {
                Some(last) if a <= last.1 => last.1 = last.1.max(b),
                _ => regions.push((a, b)),
            }
        }
        regions
    }

    /// Per-token finder probabilities for a long text, with each token's (start, end) code
    /// point offsets into the input; for evaluating the finder.
    pub fn finder_probs(&self, text: &str) -> Vec<(usize, usize, f32)> {
        let mut s = Scratch::default();
        normalize(text, &mut s.chars, &mut s.orig, usize::MAX);
        tokenize(&s.chars, &mut s.toks);
        if s.toks.is_empty() || !self.model.has_finder() {
            return Vec::new();
        }
        token_features(&s.chars, &s.toks, &self.feature_config(), &mut s.folded, &mut s.feats, &mut s.offsets);
        let mut probs = Vec::new();
        self.model.find(&s.feats, &s.offsets, &mut s.work, &mut probs);
        s.toks.iter().zip(probs).map(|(&(a, b), p)| (s.orig[a].0, s.orig[b - 1].0 + 1, p)).collect()
    }

    /// Tokens of a long text as `extract` sees them: (start, end) code point offsets into the
    /// input and hashed feature ids, for training the finder.
    pub fn long_text_features(&self, text: &str) -> Vec<(usize, usize, Vec<u32>)> {
        let mut s = Scratch::default();
        normalize(text, &mut s.chars, &mut s.orig, usize::MAX);
        tokenize(&s.chars, &mut s.toks);
        token_features(&s.chars, &s.toks, &self.feature_config(), &mut s.folded, &mut s.feats, &mut s.offsets);
        s.toks
            .iter()
            .enumerate()
            .map(|(k, &(a, b))| (s.orig[a].0, s.orig[b - 1].0 + 1, s.feats[s.offsets[k]..s.offsets[k + 1]].to_vec()))
            .collect()
    }

    pub fn has_finder(&self) -> bool {
        self.model.has_finder()
    }

    /// Addresses and phone numbers found anywhere in `text`, in order. Address matches whose
    /// score is below `min_score` are dropped (pass 0.0 to keep all).
    pub fn extract(&self, text: &str, min_score: f32) -> Vec<Match> {
        self.extract_with(text, min_score, Some((FIND_THRESHOLD, CONTEXT)))
    }

    /// `extract` with control over the finder: `Some((threshold, context tokens))` uses it (if
    /// the model has one), `None` runs the tagger over the whole text.
    pub fn extract_with(&self, text: &str, min_score: f32, finder: Option<(f32, usize)>) -> Vec<Match> {
        let mut s = Scratch::default();
        normalize(text, &mut s.chars, &mut s.orig, usize::MAX);
        tokenize(&s.chars, &mut s.toks);
        if s.toks.is_empty() {
            return Vec::new();
        }
        let n = s.toks.len();
        let mut tags = vec![0usize; n];
        match finder {
            Some((th, ctx)) if self.model.has_finder() => {
                for (a, b) in self.find_regions(&mut s, th, ctx) {
                    self.tag_range(&mut s, a, b, &mut tags);
                }
            }
            _ => self.tag_range(&mut s, 0, n, &mut tags),
        }
        char_tags(s.chars.len(), &s.toks, &tags, &mut s.char_tags);
        decode(&s.chars, &s.char_tags, self.unit_label, self.phone_label, &mut s.spans);

        let to_input = |a: usize, b: usize| -> (usize, usize, usize, usize) {
            let (start, start_byte, _) = s.orig[a];
            let (last, last_byte, last_len) = s.orig[b - 1];
            (start, last + 1, start_byte, last_byte + last_len)
        };
        let gap_ok = |a: usize, b: usize| gap_joins(&s.chars[a..b]);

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

#[cfg(test)]
mod tests {
    use super::gap_joins;

    fn joins(s: &str) -> bool {
        gap_joins(&s.chars().collect::<Vec<_>>())
    }

    #[test]
    fn gaps_that_join_components() {
        assert!(joins(", "));
        assert!(joins(" ~ "));
        assert!(joins("-H01 ~ "));
        assert!(joins("-906 ~ "));
        assert!(!joins(" or "));          // a word, not a code
        assert!(!joins(" Schedule: "));
        assert!(!joins("H01 ~ "));        // must sit between separators
        assert!(!joins(" - 12345 - "));   // too long a code
    }
}
