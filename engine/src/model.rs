//! Qwen3 (dense) forward pass, from the original BF16 weights.
//!
//! Exactness by construction: every number for token t is computed by the same instructions in the same
//! order whether t is processed alone or inside a batch of M tokens (fixed-order dot products, each output
//! value owned by one thread, attention of token t reads only positions <= t). So "check k guessed tokens
//! in one pass" returns exactly what k single steps would return: the premise of lean/SpecDecode.lean.

use crate::pool::{Out, Pool};
use crate::safetensors::{bf16, SafeTensors, Tensor};

pub struct Config {
    pub hidden: usize,
    pub layers: usize,
    pub heads: usize,
    pub kv_heads: usize,
    pub head_dim: usize,
    pub ffn: usize,
    pub vocab: usize,
    pub eps: f32,
    pub rope_theta: f32,
}

/// A weight matrix [rows, cols] in BF16, read in place from the file.
pub struct Mat<'a> { data: &'a [u8], rows: usize, cols: usize }

const CHUNK: usize = 256; // weights are converted to f32 in chunks of this many values, then reused for every token

impl<'a> Mat<'a> {
    fn new(t: Tensor<'a>) -> Mat<'a> { Mat { rows: t.shape[0], cols: t.shape[1], data: t.data } }

    fn row16(&self, r: usize) -> &[u16] {
        let b = &self.data[2 * r * self.cols..2 * (r + 1) * self.cols];
        assert!(b.as_ptr() as usize % 2 == 0, "weights not 2-byte aligned");
        unsafe { std::slice::from_raw_parts(b.as_ptr() as *const u16, self.cols) }
    }

    /// ys[i][r] = Σ_k W[r][k]·xs[i][k] for i < m, r in [r0, r1).
    /// Per chunk of 256 weights: converted to f32 once, then used for every token; 4 rows at a time.
    /// Every value is the same sequence of operations whatever m is and whichever block its row falls in.
    fn rows_range(&self, xs: &[f32], m: usize, ys: Out, ystride: usize, r0: usize, r1: usize) {
        let mut w = vec![0f32; 4 * CHUNK];
        let mut acc = vec![0f32; 4 * m];
        let mut r = r0;
        while r < r1 {
            let nr = (r1 - r).min(4);
            acc.iter_mut().for_each(|a| *a = 0.0);
            for c0 in (0..self.cols).step_by(CHUNK) {
                let n = CHUNK.min(self.cols - c0);
                for k in 0..nr {
                    let row = self.row16(r + k);
                    for (wj, &h) in w[k * CHUNK..k * CHUNK + n].iter_mut().zip(&row[c0..c0 + n]) { *wj = bf16(h); }
                }
                for i in 0..m {
                    let x = &xs[i * self.cols + c0..i * self.cols + c0 + n];
                    if nr == 4 {
                        let d = dot4([&w[..n], &w[CHUNK..CHUNK + n], &w[2 * CHUNK..2 * CHUNK + n], &w[3 * CHUNK..3 * CHUNK + n]], x);
                        for k in 0..4 { acc[i * 4 + k] += d[k]; }
                    } else {
                        for k in 0..nr { acc[i * 4 + k] += dot(&w[k * CHUNK..k * CHUNK + n], x); }
                    }
                }
            }
            for i in 0..m { for k in 0..nr { unsafe { *ys.ptr().add(i * ystride + r + k) = acc[i * 4 + k]; } } }
            r += nr;
        }
    }

    /// ys = xs · Wᵀ for m tokens, rows split across threads (each output value computed by exactly one thread).
    pub fn matmul(&self, pool: &Pool, xs: &[f32], m: usize, ys: &mut [f32]) {
        if m == 0 { return; }
        let out = Out(ys.as_mut_ptr());
        let nt = pool.threads();
        pool.run(|t| {
            let (r0, r1) = (self.rows * t / nt, self.rows * (t + 1) / nt);
            self.rows_range(xs, m, out, self.rows, r0, r1);
        });
    }

    fn row_f32(&self, r: usize, out: &mut [f32]) {
        let row = &self.data[2 * r * self.cols..2 * (r + 1) * self.cols];
        for (j, o) in out.iter_mut().enumerate() { *o = bf16(u16::from_le_bytes([row[2 * j], row[2 * j + 1]])); }
    }
}

/// Lanes per dot product: 16 independent running sums, then summed in one fixed tree order.
/// Same inputs -> same bits, always.
const L: usize = 16;

/// a·b + c. Uses the CPU's fused multiply-add where it has one (compile-time choice, no CPU-specific code).
#[inline(always)]
fn madd(a: f32, b: f32, c: f32) -> f32 {
    if cfg!(any(target_arch = "aarch64", target_feature = "fma")) { a.mul_add(b, c) } else { a * b + c }
}

#[inline(always)]
pub fn dot(a: &[f32], b: &[f32]) -> f32 {
    let mut acc = [0f32; L];
    let (ca, cb) = (a.chunks_exact(L), b.chunks_exact(L));
    let (ra, rb) = (ca.remainder(), cb.remainder());
    for (x, y) in ca.zip(cb) {
        let (x, y): (&[f32; L], &[f32; L]) = (x.try_into().unwrap(), y.try_into().unwrap());
        for i in 0..L { acc[i] = madd(x[i], y[i], acc[i]); }
    }
    finish(acc, ra.iter().zip(rb).map(|(x, y)| x * y))
}

/// dot(w[r], x) for 4 weight rows at once: x is loaded once and used 4 times. Each row's operations are
/// exactly those of `dot`, so the 4 results are bit-identical to 4 separate `dot` calls.
#[inline(always)]
fn dot4(w: [&[f32]; 4], x: &[f32]) -> [f32; 4] {
    let mut acc = [[0f32; L]; 4];
    let n = x.len() / L * L;
    for j in (0..n).step_by(L) {
        let xv: &[f32; L] = x[j..j + L].try_into().unwrap();
        for r in 0..4 {
            let wv: &[f32; L] = w[r][j..j + L].try_into().unwrap();
            for i in 0..L { acc[r][i] = madd(wv[i], xv[i], acc[r][i]); }
        }
    }
    std::array::from_fn(|r| finish(acc[r], w[r][n..].iter().zip(&x[n..]).map(|(a, b)| a * b)))
}

/// Pairwise tree sum of the lanes (fixed order), then the leftover tail in order.
#[inline(always)]
fn finish(mut acc: [f32; L], tail: impl Iterator<Item = f32>) -> f32 {
    let mut w = L;
    while w > 1 {
        w /= 2;
        for i in 0..w { acc[i] += acc[i + w]; }
    }
    let mut s = acc[0];
    for t in tail { s += t; }
    s
}

struct Layer<'a> {
    attn_norm: Vec<f32>, q_norm: Vec<f32>, k_norm: Vec<f32>, ffn_norm: Vec<f32>,
    q: Mat<'a>, k: Mat<'a>, v: Mat<'a>, o: Mat<'a>, gate: Mat<'a>, up: Mat<'a>, down: Mat<'a>,
}

pub struct Model<'a> {
    pub cfg: Config,
    embed: Mat<'a>,
    head: Mat<'a>,
    norm: Vec<f32>,
    layers: Vec<Layer<'a>>,
    inv_freq: Vec<f32>,
}

/// Key/value memory of everything the model has read so far. `truncate` = forget rejected guesses.
pub struct Cache { k: Vec<Vec<f32>>, v: Vec<Vec<f32>>, pub len: usize, kv: usize }

impl Cache {
    pub fn truncate(&mut self, n: usize) {
        assert!(n <= self.len);
        self.len = n;
        for l in 0..self.k.len() { self.k[l].truncate(n * self.kv); self.v[l].truncate(n * self.kv); }
    }
}

impl<'a> Model<'a> {
    pub fn load(st: &'a SafeTensors, config_json: &str) -> Model<'a> {
        let c: serde_json::Value = serde_json::from_str(config_json).expect("config.json");
        let g = |k: &str| c[k].as_u64().unwrap_or_else(|| panic!("config.json: {k}")) as usize;
        let cfg = Config {
            hidden: g("hidden_size"), layers: g("num_hidden_layers"), heads: g("num_attention_heads"),
            kv_heads: g("num_key_value_heads"), head_dim: g("head_dim"), ffn: g("intermediate_size"),
            vocab: g("vocab_size"), eps: c["rms_norm_eps"].as_f64().unwrap() as f32,
            rope_theta: c["rope_theta"].as_f64().unwrap() as f32,
        };
        let layers = (0..cfg.layers).map(|i| {
            let p = |s: &str| format!("model.layers.{i}.{s}");
            Layer {
                attn_norm: st.f32_vec(&p("input_layernorm.weight")),
                ffn_norm: st.f32_vec(&p("post_attention_layernorm.weight")),
                q_norm: st.f32_vec(&p("self_attn.q_norm.weight")),
                k_norm: st.f32_vec(&p("self_attn.k_norm.weight")),
                q: Mat::new(st.bf16(&p("self_attn.q_proj.weight"))),
                k: Mat::new(st.bf16(&p("self_attn.k_proj.weight"))),
                v: Mat::new(st.bf16(&p("self_attn.v_proj.weight"))),
                o: Mat::new(st.bf16(&p("self_attn.o_proj.weight"))),
                gate: Mat::new(st.bf16(&p("mlp.gate_proj.weight"))),
                up: Mat::new(st.bf16(&p("mlp.up_proj.weight"))),
                down: Mat::new(st.bf16(&p("mlp.down_proj.weight"))),
            }
        }).collect();
        let embed = Mat::new(st.bf16("model.embed_tokens.weight"));
        let head = if st.has("lm_head.weight") { Mat::new(st.bf16("lm_head.weight")) }
                   else { Mat::new(st.bf16("model.embed_tokens.weight")) };   // tied embeddings
        let hd = cfg.head_dim;
        let inv_freq = (0..hd / 2).map(|i| (cfg.rope_theta as f64).powf(-2.0 * i as f64 / hd as f64) as f32).collect();
        Model { norm: st.f32_vec("model.norm.weight"), cfg, embed, head, layers, inv_freq }
    }

    pub fn new_cache(&self) -> Cache {
        let kv = self.cfg.kv_heads * self.cfg.head_dim;
        Cache { k: vec![Vec::new(); self.cfg.layers], v: vec![Vec::new(); self.cfg.layers], len: 0, kv }
    }

    /// Read `tokens` (positions cache.len ..), append them to the cache, and return the next-token scores
    /// (vocab values) for every token whose index is in `want` (in that order).
    pub fn forward(&self, pool: &Pool, cache: &mut Cache, tokens: &[u32], want: &[usize]) -> Vec<f32> {
        let c = &self.cfg;
        let (m, h, hd) = (tokens.len(), c.hidden, c.head_dim);
        let (qd, kvd) = (c.heads * hd, c.kv_heads * hd);
        let pos0 = cache.len;
        let mut x = vec![0f32; m * h];
        for (i, &t) in tokens.iter().enumerate() { self.embed.row_f32(t as usize, &mut x[i * h..(i + 1) * h]); }
        let (mut xn, mut q, mut k, mut v) = (vec![0f32; m * h], vec![0f32; m * qd], vec![0f32; m * kvd], vec![0f32; m * kvd]);
        let (mut att, mut o) = (vec![0f32; m * qd], vec![0f32; m * h]);
        let (mut g, mut u) = (vec![0f32; m * c.ffn], vec![0f32; m * c.ffn]);

        for (li, l) in self.layers.iter().enumerate() {
            for i in 0..m { rmsnorm(&x[i * h..(i + 1) * h], &l.attn_norm, c.eps, &mut xn[i * h..(i + 1) * h]); }
            l.q.matmul(pool, &xn, m, &mut q);
            l.k.matmul(pool, &xn, m, &mut k);
            l.v.matmul(pool, &xn, m, &mut v);
            for i in 0..m {
                let pos = pos0 + i;
                for hh in 0..c.heads { self.norm_rope(&mut q[i * qd + hh * hd..i * qd + (hh + 1) * hd], &l.q_norm, pos); }
                for hh in 0..c.kv_heads { self.norm_rope(&mut k[i * kvd + hh * hd..i * kvd + (hh + 1) * hd], &l.k_norm, pos); }
            }
            cache.k[li].extend_from_slice(&k);
            cache.v[li].extend_from_slice(&v);
            self.attention(pool, &q, &cache.k[li], &cache.v[li], m, pos0, &mut att);
            l.o.matmul(pool, &att, m, &mut o);
            for (xi, oi) in x.iter_mut().zip(&o) { *xi += oi; }

            for i in 0..m { rmsnorm(&x[i * h..(i + 1) * h], &l.ffn_norm, c.eps, &mut xn[i * h..(i + 1) * h]); }
            l.gate.matmul(pool, &xn, m, &mut g);
            l.up.matmul(pool, &xn, m, &mut u);
            for (gi, ui) in g.iter_mut().zip(&u) { *gi = *gi / (1.0 + (-*gi).exp()) * ui; }   // SiLU(gate)·up
            l.down.matmul(pool, &g, m, &mut o);
            for (xi, oi) in x.iter_mut().zip(&o) { *xi += oi; }
        }
        cache.len += m;

        // final norm + vocabulary scores, only for the tokens we need
        let mut hn = vec![0f32; want.len() * h];
        for (j, &i) in want.iter().enumerate() { rmsnorm(&x[i * h..(i + 1) * h], &self.norm, c.eps, &mut hn[j * h..(j + 1) * h]); }
        let mut logits = vec![0f32; want.len() * c.vocab];
        self.head.matmul(pool, &hn, want.len(), &mut logits);
        logits
    }

    /// Per-head RMSNorm (Qwen3 q_norm / k_norm), then rotary position embedding (rotate-half style).
    fn norm_rope(&self, x: &mut [f32], w: &[f32], pos: usize) {
        let mut tmp = [0f32; 512];
        let t = &mut tmp[..x.len()];
        rmsnorm(x, w, self.cfg.eps, t);
        let half = x.len() / 2;
        for i in 0..half {
            let (s, c) = (pos as f32 * self.inv_freq[i]).sin_cos();
            let (a, b) = (t[i], t[i + half]);
            x[i] = a * c - b * s;
            x[i + half] = b * c + a * s;
        }
    }

    /// Causal attention for m new tokens at positions pos0.. against the cache (which already holds them).
    /// (token, head) pairs are split across threads; each pair is computed by one thread in a fixed order.
    fn attention(&self, pool: &Pool, q: &[f32], kc: &[f32], vc: &[f32], m: usize, pos0: usize, out: &mut [f32]) {
        let c = &self.cfg;
        let (hd, qd, kvd) = (c.head_dim, c.heads * c.head_dim, c.kv_heads * c.head_dim);
        let group = c.heads / c.kv_heads;
        let scale = 1.0 / (hd as f32).sqrt();
        let outp = Out(out.as_mut_ptr());
        let nt = pool.threads();
        let jobs = m * c.heads;
        pool.run(|t| {
            let mut scores = Vec::new();
            for job in (jobs * t / nt)..(jobs * (t + 1) / nt) {
                let (i, hh) = (job / c.heads, job % c.heads);
                let n = pos0 + i + 1;                         // token i sees positions 0..=pos0+i
                let qv = &q[i * qd + hh * hd..i * qd + (hh + 1) * hd];
                let kvh = hh / group;
                scores.clear();
                let mut mx = f32::NEG_INFINITY;
                for p in 0..n {
                    let s = dot(qv, &kc[p * kvd + kvh * hd..p * kvd + (kvh + 1) * hd]) * scale;
                    mx = mx.max(s);
                    scores.push(s);
                }
                let mut sum = 0f32;
                for s in scores.iter_mut() { *s = (*s - mx).exp(); sum += *s; }
                let o = unsafe { std::slice::from_raw_parts_mut(outp.ptr().add(i * qd + hh * hd), hd) };
                o.iter_mut().for_each(|v| *v = 0.0);
                for (p, s) in scores.iter().enumerate() {
                    let w = s / sum;
                    let vv = &vc[p * kvd + kvh * hd..p * kvd + (kvh + 1) * hd];
                    for d in 0..hd { o[d] += w * vv[d]; }
                }
            }
        });
    }
}

pub fn rmsnorm(x: &[f32], w: &[f32], eps: f32, out: &mut [f32]) {
    let inv = 1.0 / (dot(x, x) / x.len() as f32 + eps).sqrt();
    for ((o, xi), wi) in out.iter_mut().zip(x).zip(w) { *o = xi * inv * wi; }
}

pub fn argmax(l: &[f32]) -> u32 {
    let mut best = 0;
    for (i, &v) in l.iter().enumerate() { if v > l[best] { best = i; } }
    best as u32
}
