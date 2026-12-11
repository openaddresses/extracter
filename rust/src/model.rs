//! TokenTagger forward pass: summed int8 feature embeddings -> LayerNorm/ReLU ->
//! projection -> dilated residual convs with LayerNorm -> per-token argmax.

use std::collections::HashMap;

use serde::Deserialize;

use crate::Config;

const LN_EPS: f32 = 1e-5;

#[derive(Deserialize)]
struct TensorInfo {
    dtype: String,
    shape: Vec<usize>,
    offset: usize,
}

#[derive(Deserialize)]
struct Header {
    config: Config,
    tensors: HashMap<String, TensorInfo>,
}

struct Layer {
    dilation: usize,
    w: Vec<f32>, // [3][in][out]
    b: Vec<f32>,
    ln_w: Vec<f32>,
    ln_b: Vec<f32>,
}

/// Stage-1 finder: a small conv stack over the parser's embeddings that marks tokens
/// likely to be part of an address or phone number, so long texts only need the full
/// tagger where something was found.
struct Finder {
    conv: usize,
    proj_w: Vec<f32>, // [dim][conv]
    proj_b: Vec<f32>,
    layers: Vec<Layer>,
    out_w: Vec<f32>, // [conv][3]: none, address, phone
    out_b: Vec<f32>,
}

pub struct Model {
    pub(crate) cfg: Config,
    emb_q: Vec<i8>, // [table+1][dim]
    emb_scale: Vec<f32>,
    norm0_w: Vec<f32>,
    norm0_b: Vec<f32>,
    proj_w: Vec<f32>, // [dim][conv]
    proj_b: Vec<f32>,
    layers: Vec<Layer>,
    out_w: Vec<f32>, // [conv][tags]
    out_b: Vec<f32>,
    n_tags: usize,
    /// optional "contains an address" head over [mean; max] of the final token states
    score_w: Option<Vec<f32>>, // [2 * conv]
    score_b: f32,
    finder: Option<Finder>,
}

#[derive(Default)]
pub struct Work {
    #[allow(dead_code)]
    pub(crate) logits: Vec<f32>,
    /// address score (probability) from the last forward pass; None if the model has no score head
    pub(crate) score: Option<f32>,
    e: Vec<f32>,
    x: Vec<f32>,
    y: Vec<f32>,
}

fn read_u32(b: &[u8], at: usize) -> usize {
    u32::from_le_bytes(b[at..at + 4].try_into().unwrap()) as usize
}

impl Model {
    pub fn load(bytes: &[u8]) -> Result<Self, String> {
        if bytes.len() < 12 || &bytes[..4] != b"OAAP" {
            return Err("not an addressparser model file".into());
        }
        let version = read_u32(bytes, 4);
        if version != 1 {
            return Err(format!("unsupported model version {version}"));
        }
        let hlen = read_u32(bytes, 8);
        let header: Header =
            serde_json::from_slice(&bytes[12..12 + hlen]).map_err(|e| format!("bad model header: {e}"))?;
        let data_start = (12 + hlen + 15) / 16 * 16;
        let data = &bytes[data_start..];
        let t = &header.tensors;
        let get = |name: &str| -> Result<&TensorInfo, String> { t.get(name).ok_or(format!("missing tensor {name}")) };
        let f32s = |name: &str| -> Result<Vec<f32>, String> {
            let info = get(name)?;
            if info.dtype != "f32" {
                return Err(format!("{name}: expected f32"));
            }
            let n: usize = info.shape.iter().product();
            let raw = data.get(info.offset..info.offset + 4 * n).ok_or(format!("{name}: truncated"))?;
            Ok(raw.chunks_exact(4).map(|c| f32::from_le_bytes(c.try_into().unwrap())).collect())
        };
        let cfg = header.config;
        let emb_info = get("emb.q")?;
        let n_emb: usize = emb_info.shape.iter().product();
        let emb_q: Vec<i8> = data
            .get(emb_info.offset..emb_info.offset + n_emb)
            .ok_or("emb.q truncated")?
            .iter()
            .map(|&b| b as i8)
            .collect();
        let mut layers = Vec::with_capacity(cfg.layers);
        for i in 0..cfg.layers {
            layers.push(Layer {
                dilation: cfg.dilations[i],
                w: f32s(&format!("conv{i}.w"))?,
                b: f32s(&format!("conv{i}.b"))?,
                ln_w: f32s(&format!("norm{i}.w"))?,
                ln_b: f32s(&format!("norm{i}.b"))?,
            });
        }
        let out_b = f32s("out.b")?;
        let (dim, conv) = (cfg.dim, cfg.conv);
        let expect = |name: &str, shape: &[usize]| -> Result<(), String> {
            let got = &get(name)?.shape;
            if got != shape {
                return Err(format!("{name}: shape {got:?}, expected {shape:?}"));
            }
            Ok(())
        };
        expect("emb.q", &[cfg.table_size as usize + 1, dim])?;
        expect("emb_norm.w", &[dim])?;
        expect("proj.w", &[dim, conv])?;
        for i in 0..cfg.layers {
            expect(&format!("conv{i}.w"), &[3, conv, conv])?; // [k][in][out]
            expect(&format!("norm{i}.w"), &[conv])?;
        }
        expect("out.w", &[conv, out_b.len()])?;
        let (score_w, score_b) = if t.contains_key("score.w") {
            expect("score.w", &[2 * conv])?;
            (Some(f32s("score.w")?), f32s("score.b")?.first().copied().unwrap_or(0.0))
        } else {
            (None, 0.0)
        };
        let finder = match &cfg.finder {
            None => None,
            Some(fc) => {
                let fcv = fc.conv;
                expect("finder.proj.w", &[dim, fcv])?;
                let mut layers = Vec::new();
                for (i, &d) in fc.dilations.iter().enumerate() {
                    expect(&format!("finder.conv{i}.w"), &[3, fcv, fcv])?;
                    layers.push(Layer {
                        dilation: d,
                        w: f32s(&format!("finder.conv{i}.w"))?,
                        b: f32s(&format!("finder.conv{i}.b"))?,
                        ln_w: f32s(&format!("finder.norm{i}.w"))?,
                        ln_b: f32s(&format!("finder.norm{i}.b"))?,
                    });
                }
                expect("finder.out.w", &[fcv, 3])?;
                Some(Finder {
                    conv: fcv,
                    proj_w: f32s("finder.proj.w")?,
                    proj_b: f32s("finder.proj.b")?,
                    layers,
                    out_w: f32s("finder.out.w")?,
                    out_b: f32s("finder.out.b")?,
                })
            }
        };
        Ok(Model {
            finder,
            score_w,
            score_b,
            emb_q,
            emb_scale: f32s("emb.scale")?,
            norm0_w: f32s("emb_norm.w")?,
            norm0_b: f32s("emb_norm.b")?,
            proj_w: f32s("proj.w")?,
            proj_b: f32s("proj.b")?,
            layers,
            out_w: f32s("out.w")?,
            n_tags: out_b.len(),
            out_b,
            cfg,
        })
    }

    /// Summed, dequantized feature embeddings per token, then LayerNorm + ReLU: [n][dim].
    fn embed(&self, feats: &[u32], offsets: &[usize], e: &mut Vec<f32>) {
        let n = offsets.len() - 1;
        let dim = self.cfg.dim;
        e.clear();
        e.resize(n * dim, 0.0);
        for t in 0..n {
            let acc = &mut e[t * dim..(t + 1) * dim];
            for &f in &feats[offsets[t]..offsets[t + 1]] {
                let f = f as usize;
                let s = self.emb_scale[f];
                let row = &self.emb_q[f * dim..(f + 1) * dim];
                for (a, &q) in acc.iter_mut().zip(row) {
                    *a += q as f32 * s;
                }
            }
            layer_norm(acc, &self.norm0_w, &self.norm0_b);
            for a in acc.iter_mut() {
                *a = a.max(0.0);
            }
        }
    }

    /// feats/offsets as produced by `token_features`; writes one tag id per token.
    pub fn forward(&self, feats: &[u32], offsets: &[usize], w: &mut Work, tags: &mut Vec<usize>) {
        let n = offsets.len() - 1;
        let c = self.cfg.conv;
        self.embed(feats, offsets, &mut w.e);
        conv_stack(&w.e, self.cfg.dim, &self.proj_w, &self.proj_b, &self.layers, c, n, &mut w.x, &mut w.y);

        // output layer + argmax
        tags.clear();
        w.logits.clear();
        w.logits.resize(n * self.n_tags, 0.0);
        for t in 0..n {
            let lo = &mut w.logits[t * self.n_tags..(t + 1) * self.n_tags];
            lo.copy_from_slice(&self.out_b);
            matvec_acc(&w.x[t * c..(t + 1) * c], &self.out_w, lo);
            let mut best = 0usize;
            for k in 1..self.n_tags {
                if lo[k] > lo[best] {
                    best = k;
                }
            }
            tags.push(best);
        }

        // address score: sigmoid(w · [mean_t x; max_t x] + b)
        w.score = self.score_w.as_ref().map(|sw| {
            let mut z = self.score_b;
            for j in 0..c {
                let (mut sum, mut mx) = (0.0f32, f32::NEG_INFINITY);
                for t in 0..n {
                    let v = w.x[t * c + j];
                    sum += v;
                    mx = mx.max(v);
                }
                z += sw[j] * sum / n as f32 + sw[c + j] * mx;
            }
            1.0 / (1.0 + (-z).exp())
        });
    }

    pub fn has_score(&self) -> bool {
        self.score_w.is_some()
    }

    pub fn has_finder(&self) -> bool {
        self.finder.is_some()
    }

    /// Stage-1 finder over a whole text: for each token, the probability that it is part
    /// of an address or a phone number. Empty if the model has no finder.
    pub fn find(&self, feats: &[u32], offsets: &[usize], w: &mut Work, probs: &mut Vec<f32>) {
        probs.clear();
        let Some(f) = &self.finder else { return };
        let n = offsets.len() - 1;
        self.embed(feats, offsets, &mut w.e);
        conv_stack(&w.e, self.cfg.dim, &f.proj_w, &f.proj_b, &f.layers, f.conv, n, &mut w.x, &mut w.y);
        let mut lo = [0f32; 3];
        for t in 0..n {
            lo.copy_from_slice(&f.out_b);
            matvec_acc(&w.x[t * f.conv..(t + 1) * f.conv], &f.out_w, &mut lo);
            let m = lo[0].max(lo[1]).max(lo[2]);
            let (a, b, c) = ((lo[0] - m).exp(), (lo[1] - m).exp(), (lo[2] - m).exp());
            probs.push((b + c) / (a + b + c));
        }
    }
}

/// Projection dim -> c, then dilated residual convs (each: x = LN(x + relu(conv(x)))).
/// Leaves the final token states in x: [n][c].
#[allow(clippy::too_many_arguments)]
fn conv_stack(e: &[f32], dim: usize, proj_w: &[f32], proj_b: &[f32], layers: &[Layer], c: usize, n: usize,
              x: &mut Vec<f32>, y: &mut Vec<f32>) {
    x.clear();
    x.resize(n * c, 0.0);
    for t in 0..n {
        let xt = &mut x[t * c..(t + 1) * c];
        xt.copy_from_slice(proj_b);
        matvec_acc(&e[t * dim..(t + 1) * dim], proj_w, xt);
    }
    y.clear();
    y.resize(n * c, 0.0);
    for layer in layers {
        let d = layer.dilation;
        for t in 0..n {
            let yt = &mut y[t * c..(t + 1) * c];
            yt.copy_from_slice(&layer.b);
            for k in 0..3usize {
                let src = t as isize + (k as isize - 1) * d as isize;
                if src < 0 || src >= n as isize {
                    continue;
                }
                let src = src as usize;
                matvec_acc(&x[src * c..(src + 1) * c], &layer.w[k * c * c..(k + 1) * c * c], yt);
            }
        }
        for t in 0..n {
            let xt = &mut x[t * c..(t + 1) * c];
            let yt = &y[t * c..(t + 1) * c];
            for (xi, &yi) in xt.iter_mut().zip(yt) {
                *xi += yi.max(0.0);
            }
            layer_norm(xt, &layer.ln_w, &layer.ln_b);
        }
    }
}

/// y += x · W where W is [x.len()][y.len()], row-major. The inner loop is a
/// contiguous fused multiply-add over y, which vectorizes cleanly.
#[inline]
fn matvec_acc(x: &[f32], wt: &[f32], y: &mut [f32]) {
    let m = y.len();
    for (xi, row) in x.iter().zip(wt.chunks_exact(m)) {
        let xi = *xi;
        if xi == 0.0 {
            continue; // ReLU outputs are often zero
        }
        for (yo, &wo) in y.iter_mut().zip(row) {
            *yo += wo * xi;
        }
    }
}

#[inline]
fn layer_norm(x: &mut [f32], w: &[f32], b: &[f32]) {
    let n = x.len() as f32;
    let mean = x.iter().sum::<f32>() / n;
    let var = x.iter().map(|v| (v - mean) * (v - mean)).sum::<f32>() / n;
    let inv = 1.0 / (var + LN_EPS).sqrt();
    for ((v, &wi), &bi) in x.iter_mut().zip(w).zip(b) {
        *v = (*v - mean) * inv * wi + bi;
    }
}
