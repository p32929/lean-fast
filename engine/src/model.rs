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
    /// Per chunk of 256 weights: 8-lane products, lanes summed in a fixed order, chunk sums added in order.
    /// A chunk is converted to f32 once and reused for every token (BF16 -> f32 is exact).
    fn rows_range(&self, xs: &[f32], m: usize, ys: Out, ystride: usize, r0: usize, r1: usize) {
        let mut w = [0f32; CHUNK];
        let mut acc = vec![0f32; m];
        for r in r0..r1 {
            let row = self.row16(r);
            acc.iter_mut().for_each(|a| *a = 0.0);
            for c0 in (0..self.cols).step_by(CHUNK) {
                let n = CHUNK.min(self.cols - c0);
                for (wj, &h) in w[..n].iter_mut().zip(&row[c0..c0 + n]) { *wj = bf16(h); }
                for (i, a) in acc.iter_mut().enumerate() {
                    *a += dot(&w[..n], &xs[i * self.cols + c0..i * self.cols + c0 + n]);
                }
            }
            for (i, a) in acc.iter().enumerate() { unsafe { *ys.ptr().add(i * ystride + r) = *a; } }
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

/// Lanes per dot product. 32 independent running sums keep every SIMD unit busy on any CPU (4-wide SSE/NEON,
/// 8-wide AVX2); the lanes are then added in one fixed tree order. Same inputs -> same bits, always.
const L: usize = 32;

#[inline(always)]
pub fn dot(a: &[f32], b: &[f32]) -> f32 {
    let mut acc = [0f32; L];
    let (ca, cb) = (a.chunks_exact(L), b.chunks_exact(L));
    let (ra, rb) = (ca.remainder(), cb.remainder());
    for (x, y) in ca.zip(cb) {
        let (x, y): (&[f32; L], &[f32; L]) = (x.try_into().unwrap(), y.try_into().unwrap());
        for i in 0..L { acc[i] += x[i] * y[i]; }
    }
    finish(acc, ra.iter().zip(rb).map(|(x, y)| x * y))
}

/// Kernel experiments (lf mm). Each computes out[r*m + t] = dot16(w[r], x[t]) for a block of weight rows
/// and m tokens, where dot16 = 16 running lanes, added in a fixed tree order. Same per-(row, token)
/// operations in every variant, so results must be bit-identical across variants and across m.
pub mod kern {
    const K: usize = 16;

    /// a*b + c; with FMA = true uses the fused instruction when the CPU has it (one rounding instead of two)
    #[inline(always)]
    fn ma<const FMA: bool>(a: f32, b: f32, c: f32) -> f32 {
        if FMA && cfg!(any(target_arch = "aarch64", target_feature = "fma")) { a.mul_add(b, c) } else { c + a * b }
    }

    #[inline(always)]
    fn tree(mut a: [f32; K]) -> f32 {
        let mut w = K;
        while w > 1 { w /= 2; for i in 0..w { a[i] += a[i + w]; } }
        a[0]
    }

    /// reference: one (row, token) pair at a time
    pub fn plain<const FMA: bool>(w: &[&[f32]], xs: &[&[f32]], out: &mut [f32]) {
        let m = xs.len();
        for (r, wr) in w.iter().enumerate() {
            for (t, x) in xs.iter().enumerate() {
                let mut acc = [0f32; K];
                for (a, b) in wr.chunks_exact(K).zip(x.chunks_exact(K)) {
                    let (a, b): (&[f32; K], &[f32; K]) = (a.try_into().unwrap(), b.try_into().unwrap());
                    for i in 0..K { acc[i] = ma::<FMA>(a[i], b[i], acc[i]); }
                }
                out[r * m + t] = tree(acc);
            }
        }
    }

    /// tile of 4 rows x 1 token: each x vector loaded once, used for 4 rows
    pub fn r4(w: &[&[f32]], xs: &[&[f32]], out: &mut [f32]) {
        let m = xs.len();
        let n = w[0].len();
        let mut r = 0;
        while r + 4 <= w.len() {
            let (w0, w1, w2, w3) = (w[r], w[r + 1], w[r + 2], w[r + 3]);
            for (t, x) in xs.iter().enumerate() {
                let (mut a0, mut a1, mut a2, mut a3) = ([0f32; K], [0f32; K], [0f32; K], [0f32; K]);
                let mut j = 0;
                while j < n {
                    let xv: &[f32; K] = x[j..j + K].try_into().unwrap();
                    let (v0, v1, v2, v3): (&[f32; K], &[f32; K], &[f32; K], &[f32; K]) = (
                        w0[j..j + K].try_into().unwrap(), w1[j..j + K].try_into().unwrap(),
                        w2[j..j + K].try_into().unwrap(), w3[j..j + K].try_into().unwrap());
                    for i in 0..K {
                        a0[i] += v0[i] * xv[i]; a1[i] += v1[i] * xv[i];
                        a2[i] += v2[i] * xv[i]; a3[i] += v3[i] * xv[i];
                    }
                    j += K;
                }
                out[r * m + t] = tree(a0); out[(r + 1) * m + t] = tree(a1);
                out[(r + 2) * m + t] = tree(a2); out[(r + 3) * m + t] = tree(a3);
            }
            r += 4;
        }
        plain::<false>(&w[r..], xs, &mut out[r * m..]);
    }

    /// tile of 2 rows x 2 tokens: every loaded vector is used twice
    pub fn r2t2<const FMA: bool>(w: &[&[f32]], xs: &[&[f32]], out: &mut [f32]) {
        let m = xs.len();
        let n = w[0].len();
        let mut r = 0;
        while r + 2 <= w.len() {
            let (w0, w1) = (w[r], w[r + 1]);
            let mut t = 0;
            while t + 2 <= m {
                let (x0, x1) = (xs[t], xs[t + 1]);
                let (mut a, mut b, mut c, mut d) = ([0f32; K], [0f32; K], [0f32; K], [0f32; K]);
                let mut j = 0;
                while j < n {
                    let (v0, v1): (&[f32; K], &[f32; K]) = (w0[j..j + K].try_into().unwrap(), w1[j..j + K].try_into().unwrap());
                    let (y0, y1): (&[f32; K], &[f32; K]) = (x0[j..j + K].try_into().unwrap(), x1[j..j + K].try_into().unwrap());
                    for i in 0..K {
                        a[i] = ma::<FMA>(v0[i], y0[i], a[i]); b[i] = ma::<FMA>(v0[i], y1[i], b[i]);
                        c[i] = ma::<FMA>(v1[i], y0[i], c[i]); d[i] = ma::<FMA>(v1[i], y1[i], d[i]);
                    }
                    j += K;
                }
                out[r * m + t] = tree(a); out[r * m + t + 1] = tree(b);
                out[(r + 1) * m + t] = tree(c); out[(r + 1) * m + t + 1] = tree(d);
                t += 2;
            }
            if t < m {
                for rr in 0..2 {
                    let mut o = [0f32; 1];
                    plain::<FMA>(&w[r + rr..r + rr + 1], &xs[t..t + 1], &mut o);
                    out[(r + rr) * m + t] = o[0];
                }
            }
            r += 2;
        }
        if r < w.len() { plain::<FMA>(&w[r..], xs, &mut out[r * m..]); }
    }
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

/// Weights stored transposed (input-major) for the sparse guesser: input j's weights are one contiguous row,
/// so skipping input j means never reading those bytes.
pub struct MatT { data: Vec<u16>, ins: usize, outs: usize }

impl MatT {
    fn from(m: &Mat) -> MatT {
        let mut data = vec![0u16; m.rows * m.cols];
        for r in 0..m.rows {
            let row = m.row16(r);
            for (c, &h) in row.iter().enumerate() { data[c * m.rows + r] = h; }
        }
        MatT { data, ins: m.cols, outs: m.rows }
    }

    /// y = W·x using only the inputs listed in `keep` (reads keep.len()/ins of the weights).
    fn sparse_mv(&self, pool: &Pool, x: &[f32], keep: &[usize], y: &mut [f32]) {
        let out = Out(y.as_mut_ptr());
        let nt = pool.threads();
        pool.run(|t| {
            let (o0, o1) = (self.outs * t / nt, self.outs * (t + 1) / nt);
            let ys = unsafe { std::slice::from_raw_parts_mut(out.ptr().add(o0), o1 - o0) };
            ys.iter_mut().for_each(|v| *v = 0.0);
            for &j in keep {
                let xj = x[j];
                let row = &self.data[j * self.outs + o0..j * self.outs + o1];
                for (yo, &h) in ys.iter_mut().zip(row) { *yo += xj * bf16(h); }
            }
        });
    }
}

/// Indices of the `frac` largest-magnitude entries of x (the "experts" this token uses).
fn top_inputs(x: &[f32], frac: f32) -> Vec<usize> {
    let k = ((x.len() as f32 * frac).ceil() as usize).clamp(1, x.len());
    let mut idx: Vec<usize> = (0..x.len()).collect();
    if k < x.len() { idx.select_nth_unstable_by(k - 1, |&a, &b| x[b].abs().total_cmp(&x[a].abs())); }
    idx.truncate(k);
    idx.sort_unstable();   // read memory in order
    idx
}

struct LayerT { q: MatT, k: MatT, v: MatT, o: MatT, gate: MatT, up: MatT, down: MatT }

pub struct Model<'a> {
    pub cfg: Config,
    sparse: Vec<LayerT>,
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
        Model { norm: st.f32_vec("model.norm.weight"), cfg, embed, head, layers, inv_freq, sparse: Vec::new() }
    }

    /// Build the transposed copies the sparse guesser reads from (extra memory: one copy of the layer weights).
    pub fn enable_sparse(&mut self) {
        self.sparse = self.layers.iter().map(|l| LayerT {
            q: MatT::from(&l.q), k: MatT::from(&l.k), v: MatT::from(&l.v), o: MatT::from(&l.o),
            gate: MatT::from(&l.gate), up: MatT::from(&l.up), down: MatT::from(&l.down),
        }).collect();
    }

    /// Guesser forward for ONE token: every matrix reads only the weights of its `keep` largest inputs, and
    /// scores only the first `vocab` tokens. Approximate on purpose: the full model checks every guess.
    pub fn forward_sparse(&self, pool: &Pool, cache: &mut Cache, token: u32, keep: f32, vocab: usize) -> Vec<f32> {
        let c = &self.cfg;
        let (h, hd) = (c.hidden, c.head_dim);
        let (qd, kvd) = (c.heads * hd, c.kv_heads * hd);
        let pos = cache.len;
        let mut x = vec![0f32; h];
        self.embed.row_f32(token as usize, &mut x);
        let (mut xn, mut q, mut k, mut v) = (vec![0f32; h], vec![0f32; qd], vec![0f32; kvd], vec![0f32; kvd]);
        let (mut att, mut o, mut g, mut u) = (vec![0f32; qd], vec![0f32; h], vec![0f32; c.ffn], vec![0f32; c.ffn]);
        for (li, (l, t)) in self.layers.iter().zip(&self.sparse).enumerate() {
            rmsnorm(&x, &l.attn_norm, c.eps, &mut xn);
            let s = top_inputs(&xn, keep);
            t.q.sparse_mv(pool, &xn, &s, &mut q);
            t.k.sparse_mv(pool, &xn, &s, &mut k);
            t.v.sparse_mv(pool, &xn, &s, &mut v);
            for hh in 0..c.heads { self.norm_rope(&mut q[hh * hd..(hh + 1) * hd], &l.q_norm, pos); }
            for hh in 0..c.kv_heads { self.norm_rope(&mut k[hh * hd..(hh + 1) * hd], &l.k_norm, pos); }
            cache.k[li].extend_from_slice(&k);
            cache.v[li].extend_from_slice(&v);
            self.attention(pool, &q, &cache.k[li], &cache.v[li], 1, pos, &mut att);
            t.o.sparse_mv(pool, &att, &top_inputs(&att, keep), &mut o);
            for (xi, oi) in x.iter_mut().zip(&o) { *xi += oi; }
            rmsnorm(&x, &l.ffn_norm, c.eps, &mut xn);
            let s = top_inputs(&xn, keep);
            t.gate.sparse_mv(pool, &xn, &s, &mut g);
            t.up.sparse_mv(pool, &xn, &s, &mut u);
            for (gi, ui) in g.iter_mut().zip(&u) { *gi = *gi / (1.0 + (-*gi).exp()) * ui; }
            t.down.sparse_mv(pool, &g, &top_inputs(&g, keep), &mut o);
            for (xi, oi) in x.iter_mut().zip(&o) { *xi += oi; }
        }
        cache.len += 1;
        rmsnorm(&x.clone(), &self.norm, c.eps, &mut x);
        let head = Mat { data: self.head.data, rows: vocab.min(c.vocab), cols: h };
        let mut logits = vec![0f32; head.rows];
        head.matmul(pool, &x, 1, &mut logits);
        logits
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
