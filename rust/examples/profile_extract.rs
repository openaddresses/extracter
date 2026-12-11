//! Where does extract() spend its time? cargo run --release --example profile_extract model.bin text.txt
use addressparser::Parser;
use std::time::Instant;

fn best<T>(f: impl Fn() -> T) -> (std::time::Duration, T) {
    let mut out = None;
    let mut best = std::time::Duration::MAX;
    for _ in 0..5 {
        let t = Instant::now();
        let r = f();
        best = best.min(t.elapsed());
        out = Some(r);
    }
    (best, out.unwrap())
}

fn main() {
    let a: Vec<String> = std::env::args().collect();
    let p = Parser::from_file(&a[1]).unwrap();
    let text = std::fs::read_to_string(&a[2]).unwrap();
    let words = text.split_whitespace().count();
    let (t_feat, toks) = best(|| p.long_text_features(&text).len());
    let (t_find, _) = best(|| p.finder_probs(&text).len());
    let (t_full, m_full) = best(|| p.extract_with(&text, 0.5, None).len());
    let (t_fast, m_fast) = best(|| p.extract(&text, 0.5).len());
    println!("{words} words, {toks} tokens");
    println!("features {t_feat:?}  features+finder {t_find:?}  extract full {t_full:?} ({m_full})  extract with finder {t_fast:?} ({m_fast})");
}
