//! Expand abbreviations in parsed street and unit values ("N Main St." -> "North Main Street",
//! "Hauptstr." -> "Hauptstraße", "Apt 4B" -> "Apartment 4B").
//!
//! Mirrors `src/addressparser/normalize.py`, which documents the rules; `tests/normalize.jsonl`
//! holds the cases both must pass. The table (`normalize.tsv`) is built from libpostal's
//! dictionaries by `training/build_normalize.py`.

use std::collections::{BTreeSet, HashMap, HashSet};
use std::sync::OnceLock;

const PREFIX_LANGS: &[&str] = &[
    "fr", "es", "ca", "gl", "pt", "it", "ro", "ru", "uk", "be", "bg", "sr", "pl", "cs", "sk", "hr", "sl", "lt", "lv",
    "el",
];
/// Order that breaks ties between languages when guessing.
const PREFERRED: &[&str] = &["en", "de", "fr", "es", "it", "pt", "nl"];

const OPEN: &[char] = &['(', '[', '"', '\''];
const CLOSE: &[char] = &['.', '/', ',', ';', ':', ')', ']', '"', '\''];

struct Tables {
    /// kind -> lang -> abbreviation -> expanded
    kinds: HashMap<char, HashMap<String, HashMap<String, String>>>,
    /// kind -> lang -> expanded forms
    full: HashMap<char, HashMap<String, HashSet<String>>>,
    ambiguous: HashMap<String, HashSet<String>>,
    /// country -> region abbreviation -> name
    regions: HashMap<String, HashMap<String, String>>,
    /// country name -> country code
    names: HashMap<String, String>,
    countries: HashMap<String, Vec<String>>,
    /// every language with entries of a kind, sorted
    langs: HashMap<char, Vec<String>>,
}

fn tables() -> &'static Tables {
    static T: OnceLock<Tables> = OnceLock::new();
    T.get_or_init(|| {
        let mut t = Tables {
            kinds: HashMap::new(),
            full: HashMap::new(),
            ambiguous: HashMap::new(),
            regions: HashMap::new(),
            names: HashMap::new(),
            countries: HashMap::new(),
            langs: HashMap::new(),
        };
        for line in include_str!("normalize.tsv").lines() {
            let p: Vec<&str> = line.split('\t').collect();
            match p[0] {
                "c" => {
                    t.countries.insert(p[1].to_string(), p[2].split(',').map(String::from).collect());
                }
                "m" => {
                    t.names.insert(p[1].to_string(), p[2].to_string());
                }
                "r" => {
                    t.regions.entry(p[1].to_string()).or_default().insert(p[2].to_string(), p[3].to_string());
                }
                "a" => {
                    t.ambiguous.entry(p[1].to_string()).or_default().insert(p[2].to_string());
                }
                k => {
                    let kind = k.chars().next().unwrap();
                    t.kinds.entry(kind).or_default().entry(p[1].to_string()).or_default().insert(p[2].to_string(), p[3].to_string());
                    t.full.entry(kind).or_default().entry(p[1].to_string()).or_default().insert(p[3].to_string());
                }
            }
        }
        for (kind, by_lang) in &t.kinds {
            let langs: BTreeSet<&String> = by_lang.keys().collect();
            t.langs.insert(*kind, langs.into_iter().cloned().collect());
        }
        t
    })
}

fn has_abbr(kind: char, lang: &str, key: &str) -> bool {
    tables().kinds.get(&kind).and_then(|m| m.get(lang)).is_some_and(|m| m.contains_key(key))
}

fn has_full(kind: char, lang: &str, key: &str) -> bool {
    tables().full.get(&kind).and_then(|m| m.get(lang)).is_some_and(|m| m.contains(key))
}

/// Languages of a country (ISO code); Spanish first for Spain.
pub fn langs_for_country(country: &str) -> Vec<String> {
    let cc = country.to_uppercase();
    let mut langs = tables().countries.get(&cc).cloned().unwrap_or_default();
    if cc == "ES" && langs.iter().any(|l| l == "es") {
        langs.retain(|l| l != "es");
        langs.insert(0, "es".to_string());
    }
    langs
}

/// ISO country code for a code ("de") or a common country name ("Deutschland", "U.S.A."), else None.
pub fn country_code(value: &str) -> Option<String> {
    let t = tables();
    let v = value.trim().to_lowercase();
    if v.chars().count() == 2 && t.countries.contains_key(&v.to_uppercase()) {
        return Some(v.to_uppercase());
    }
    t.names.get(&v).or_else(|| t.names.get(&v.replace('.', ""))).cloned()
}

/// Shapes of postcodes (digit 9, letter A) that tell countries apart when a region code is ambiguous.
fn postcode_shapes(cc: &str) -> &'static [&'static str] {
    match cc {
        "US" => &["99999", "99999-9999"],
        "CA" => &["A9A 9A9", "A9A9A9", "A9A-9A9"],
        "AU" => &["9999"],
        "DE" => &["99999"],
        _ => &[],
    }
}

fn shape(s: &str) -> String {
    s.trim().to_uppercase().chars().map(|c| if c.is_numeric() { '9' } else if c.is_alphabetic() { 'A' } else { c }).collect()
}

/// Name of a region given by code or abbreviation ("CA", "Calif.", "N.Y."), else `value`. The country
/// is `country` (ISO code); without one the code must belong to one country, or the postcode's shape
/// must pick one of the countries that use it.
pub fn expand_region(value: &str, country: Option<&str>, postcode: Option<&str>) -> String {
    let regions = &tables().regions;
    let key: String = value.to_lowercase().replace('.', "").split_whitespace().collect();
    if let Some(cc) = country {
        return regions.get(&cc.to_uppercase()).and_then(|r| r.get(&key)).cloned().unwrap_or_else(|| value.to_string());
    }
    let mut cands: Vec<&String> = regions.iter().filter(|(_, r)| r.contains_key(&key)).map(|(cc, _)| cc).collect();
    cands.sort();
    if cands.len() > 1 {
        if let Some(pc) = postcode {
            let sh = shape(pc);
            let shaped: Vec<&String> = cands.iter().copied().filter(|cc| postcode_shapes(cc).contains(&sh.as_str())).collect();
            cands = if shaped.len() == 1 { shaped } else { Vec::new() };
        }
    }
    if cands.len() == 1 { regions[cands[0]][&key].clone() } else { value.to_string() }
}

fn key_of(core: &str) -> String {
    core.to_lowercase().replace('.', "")
}

fn case_like(core: &str, expanded: &str, whole_upper: bool) -> String {
    if whole_upper {
        return expanded.to_uppercase();
    }
    if core.chars().next().is_some_and(|c| c.is_uppercase()) {
        return expanded
            .split(' ')
            .map(|w| {
                let mut c = w.chars();
                match c.next() {
                    Some(f) => f.to_uppercase().collect::<String>() + c.as_str(),
                    None => String::new(),
                }
            })
            .collect::<Vec<_>>()
            .join(" ");
    }
    expanded.to_string()
}

/// (opening punctuation, word, closing punctuation); whitespace is (whitespace, "", "").
fn split(text: &str) -> Vec<(String, String, String)> {
    let mut out = Vec::new();
    let mut cur = String::new();
    let mut in_space = false;
    fn flush(piece: &mut String, space: bool, out: &mut Vec<(String, String, String)>) {
        if piece.is_empty() {
            return;
        }
        if space {
            out.push((std::mem::take(piece), String::new(), String::new()));
        } else {
            let p = std::mem::take(piece);
            let rest = p.trim_start_matches(OPEN);
            let pre = &p[..p.len() - rest.len()];
            let mid = rest.trim_end_matches(CLOSE);
            let suf = &rest[mid.len()..];
            out.push((pre.to_string(), mid.to_string(), suf.to_string()));
        }
    }
    for c in text.chars() {
        let sp = c.is_whitespace();
        if !cur.is_empty() && sp != in_space {
            flush(&mut cur, in_space, &mut out);
        }
        in_space = sp;
        cur.push(c);
    }
    flush(&mut cur, in_space, &mut out);
    out
}

/// (abbreviation, expanded) when `word` is a name with a street-type suffix glued on.
fn glue_suffix(word: &str, lang: &str) -> Option<(String, String)> {
    let low = word.to_lowercase();
    let low_len = low.chars().count();
    let mut best: Option<(&String, &String)> = None;
    let table = tables().kinds.get(&'k')?.get(lang)?;
    for (ab, full) in table {
        let ab_len = ab.chars().count();
        if (ab_len >= 3 || ab == "str")
            && low.ends_with(ab.as_str())
            && low_len - ab_len >= 3
            && best.is_none_or(|(b, _)| ab_len > b.chars().count())
        {
            best = Some((ab, full));
        }
    }
    best.map(|(a, f)| (a.clone(), f.clone()))
}

fn glued(word: &str, langs: &[String], whole_upper: bool) -> Option<String> {
    let (ab, full) = langs.iter().find_map(|l| glue_suffix(word, l))?;
    let keep = word.chars().count() - ab.chars().count();
    let head: String = word.chars().take(keep).collect();
    Some(head + &if whole_upper { full.to_uppercase() } else { full })
}

/// The languages that best explain `keys`; see `_guess` in normalize.py.
fn guess(keys: &[String], kinds: &str) -> Vec<String> {
    let t = tables();
    let all: BTreeSet<&String> = kinds.chars().filter_map(|k| t.langs.get(&k)).flatten().collect();
    let mut scores: Vec<(&String, i32)> = Vec::new();
    for lang in all {
        let mut n = 0;
        for k in keys {
            if k.chars().count() < 2 {
                continue;
            }
            if kinds.chars().any(|kind| has_full(kind, lang, k)) {
                n += 4;
            } else if kinds.chars().any(|kind| has_abbr(kind, lang, k)) || (kinds.contains('k') && glue_suffix(k, lang).is_some()) {
                n += if t.ambiguous.get(lang.as_str()).is_some_and(|a| a.contains(k)) { 1 } else { 2 };
            }
        }
        if n > 0 {
            scores.push((lang, n));
        }
    }
    if let Some(e) = scores.iter_mut().find(|(l, _)| l.as_str() == "en") {
        e.1 += 1;
    }
    let top = scores.iter().map(|s| s.1).max().unwrap_or(0);
    let rank = |l: &str| PREFERRED.iter().position(|p| *p == l).unwrap_or(99);
    let mut best: Vec<String> = scores.into_iter().filter(|s| s.1 == top).map(|s| s.0.clone()).collect();
    best.sort_by(|a, b| rank(a).cmp(&rank(b)).then_with(|| a.cmp(b)));
    best
}

fn lookup(kind: char, key: &str, langs: &[String]) -> Option<String> {
    let table = tables().kinds.get(&kind)?;
    langs.iter().find_map(|l| table.get(l.as_str())?.get(key).cloned())
}

/// Expanded form of one street or unit value. `langs`: language codes to use, else guessed.
pub fn expand(text: &str, label: &str, langs: Option<&[String]>) -> String {
    let t = tables();
    let parts = split(text);
    let words: Vec<usize> = (0..parts.len()).filter(|&i| !parts[i].1.is_empty()).collect();
    let keys: Vec<String> = words.iter().map(|&i| key_of(&parts[i].1)).collect();
    if keys.is_empty() {
        return text.to_string();
    }
    let street = label == "street";
    let langs: Vec<String> = match langs {
        Some(l) => l.to_vec(),
        None => guess(&keys, if street { "sdnk" } else { "u" }),
    };
    if langs.is_empty() {
        return text.to_string();
    }
    let n = words.len();
    let letters: Vec<char> = text.chars().filter(|c| c.is_alphabetic()).collect();
    let whole_upper = letters.len() > 3 && letters.iter().all(|c| c.is_uppercase());
    let mut out: Vec<String> = parts.iter().map(|(a, b, c)| format!("{a}{b}{c}")).collect();
    let ambiguous = |key: &str| langs.iter().any(|l| t.ambiguous.get(l.as_str()).is_some_and(|a| a.contains(key)));
    let prefix_style = PREFIX_LANGS.contains(&langs[0].as_str());
    let is_type = |j: usize| langs.iter().any(|l| has_abbr('s', l, &keys[j]) || has_full('s', l, &keys[j]));
    let is_direction = |j: usize| lookup('d', &keys[j], &langs).is_some();

    for (j, &i) in words.iter().enumerate() {
        let (pre, w, suf) = &parts[i];
        let key = keys[j].as_str();
        let mut new: Option<String> = None;
        if street {
            if if prefix_style { j == 0 && n > 1 } else { j > 0 } {
                new = lookup('s', key, &langs);
                if new.is_some() && key.chars().count() == 1 && !(prefix_style && suf.contains('/')) {
                    new = None; // "C/ Mayor", but not "Calle C"
                }
                if new.is_some() && ambiguous(key) && !prefix_style && !((j + 1..n).all(|x| is_direction(x))) {
                    new = None;
                }
            }
            if new.is_none() && ((j == 0 && n >= 3) || (j == n - 1 && n >= 2 && is_type(j - 1))) {
                new = lookup('d', key, &langs);
            }
            if new.is_none() && if prefix_style { 0 < j && j + 1 < n } else { j == 0 && n >= 2 } {
                new = lookup('n', key, &langs);
            }
            if new.is_none() && (!prefix_style || j > 0) {
                if let Some(g) = glued(w, &langs, whole_upper) {
                    out[i] = format!("{pre}{g}{}", suf.trim_start_matches('.'));
                    continue;
                }
            }
        } else {
            let follows_number = j + 1 < n && {
                let next = &parts[words[j + 1]].1;
                next.chars().any(char::is_numeric) || next.chars().count() <= 2
            };
            if follows_number || (!ambiguous(key) && j == n - 1) {
                new = lookup('u', key, &langs);
                if new.is_some() && ambiguous(key) && !follows_number {
                    new = None;
                }
            }
        }
        if let Some(new) = new {
            out[i] = format!("{pre}{}{}", case_like(w, &new, whole_upper), suf.trim_start_matches(&['.', '/'][..]));
        }
    }
    out.concat()
}

/// Expand the street, unit and region values of parsed components. `lang` picks the street and unit
/// dictionaries and `country` (a code or name) the region names; each defaults to the other's country,
/// then to a country component. Returns one normalized value per input component.
pub fn normalize(components: &[(&str, &str)], lang: Option<&[String]>, country: Option<&str>) -> Vec<String> {
    let mut cc: Option<String> = country.and_then(country_code);
    if cc.is_none() {
        cc = components.iter().filter(|(l, _)| *l == "country").find_map(|(_, v)| country_code(v));
    }
    let langs: Option<Vec<String>> = match lang {
        Some(l) => Some(l.to_vec()),
        None => cc.as_deref().map(langs_for_country).filter(|l| !l.is_empty()),
    };
    let postcode = components.iter().find(|(l, _)| *l == "postcode").map(|(_, v)| *v);
    components
        .iter()
        .map(|(label, value)| match *label {
            "street" | "unit" => expand(value, label, langs.as_deref()),
            "region" => expand_region(value, cc.as_deref(), postcode),
            _ => value.to_string(),
        })
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn shared_cases() {
        let mut bad = Vec::new();
        for line in include_str!("../../tests/normalize.jsonl").lines().filter(|l| !l.trim().is_empty()) {
            let c: serde_json::Value = serde_json::from_str(line).unwrap();
            let (label, text, want) = (c["label"].as_str().unwrap(), c["text"].as_str().unwrap(), c["want"].as_str().unwrap());
            let lang: Option<Vec<String>> = c["lang"].as_str().map(|l| vec![l.to_string()]);
            let got = normalize(&[(label, text)], lang.as_deref(), c["country"].as_str()).remove(0);
            if got != want {
                bad.push(format!("{text:?}: got {got:?}, want {want:?}"));
            }
        }
        assert!(bad.is_empty(), "{}", bad.join("\n"));
    }
}
