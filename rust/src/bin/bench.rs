//! Stage-by-stage timing: cargo run --release --bin bench -- model.bin texts.txt
use std::time::Instant;

use addressparser::{tokenize, token_features, FeatureConfig, Parser, Scratch, Work};

fn main() {
    let args: Vec<String> = std::env::args().collect();
    let parser = Parser::from_file(&args[1]).expect("model");
    let text = std::fs::read_to_string(&args[2]).expect("texts");
    let lines: Vec<&str> = text.lines().collect();
    let n = lines.len() as f64;
    let fc = FeatureConfig { table_size: 1 << 18, max_ngrams: 24, max_token_chars: 20 };

    let (mut chars, mut toks, mut folded, mut feats, mut offs) = (Vec::new(), Vec::new(), Vec::new(), Vec::new(), Vec::new());
    let t = Instant::now();
    let mut ntok = 0;
    for _ in 0..3 {
        for l in &lines {
            chars.clear();
            chars.extend(l.chars());
            tokenize(&chars, &mut toks);
            ntok += toks.len();
        }
    }
    println!("tokenize        {:6.2} us/addr  ({:.1} tokens/addr)", t.elapsed().as_secs_f64() * 1e6 / n / 3.0, ntok as f64 / n / 3.0);
    let t = Instant::now();
    for _ in 0..3 {
        for l in &lines {
            chars.clear();
            chars.extend(l.chars());
            tokenize(&chars, &mut toks);
            token_features(&chars, &toks, &fc, &mut folded, &mut feats, &mut offs);
        }
    }
    println!("+ features      {:6.2} us/addr  ({:.1} feats/addr)", t.elapsed().as_secs_f64() * 1e6 / n / 3.0, feats.len() as f64);
    // forward only, real vs cache-resident feature ids
    let mut all: Vec<(Vec<u32>, Vec<usize>)> = Vec::new();
    for l in &lines {
        chars.clear();
        chars.extend(l.chars());
        tokenize(&chars, &mut toks);
        if toks.is_empty() {
            continue;
        }
        token_features(&chars, &toks, &fc, &mut folded, &mut feats, &mut offs);
        all.push((feats.clone(), offs.clone()));
    }
    let nf: usize = all.iter().map(|(f, _)| f.len()).sum();
    println!("features/addr   {:6.1}", nf as f64 / n);
    let mut w = Work::default();
    let mut tags = Vec::new();
    for (label, remap) in [("forward real", false), ("forward cached", true), ("forward real", false)] {
        let t = Instant::now();
        for _ in 0..3 {
            for (f, o) in &all {
                if remap {
                    let g: Vec<u32> = f.iter().map(|x| x % 2048).collect();
                    parser.model().forward(&g, o, &mut w, &mut tags);
                } else {
                    parser.model().forward(f, o, &mut w, &mut tags);
                }
            }
        }
        println!("{label:15} {:6.2} us/addr", t.elapsed().as_secs_f64() * 1e6 / n / 3.0);
    }
    let mut s = Scratch::default();
    let reps: usize = std::env::var("REPS").ok().and_then(|v| v.parse().ok()).unwrap_or(3);
    let t = Instant::now();
    for _ in 0..reps {
        for l in &lines {
            parser.parse_spans(l, &mut s);
        }
    }
    println!("full parse      {:6.2} us/addr", t.elapsed().as_secs_f64() * 1e6 / n / reps as f64);
}
