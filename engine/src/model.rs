//! Qwen3 (dense) forward pass from the original BF16 weights, built to read as few bytes per token as
//! possible while giving EXACTLY the model's own output.
//!
//! 1. Exactness by construction: every number for a token is computed by the same instructions in the same
//!    order whether it is processed alone, in a batch, or as a node of a guess tree (fixed-order dot products,
//!    each value owned by one thread, attention walks the token's own ancestors in order). So checking guesses
//!    in one pass equals one-at-a-time decoding: the premise of lean/SpecDecode.lean (`spec_exact`,
//!    `specTree_exact`).
//! 2. Lossless 12-bit packing (`dec_enc_block`): a BF16 weight is (hi byte, lo byte); within a block of 256 the
//!    few distinct hi bytes go in a 16-entry table, each weight stores a 4-bit index + its lo byte. Decoding gives
//!    back the identical 16 bits, so every result is unchanged, and 22% fewer bytes are read.
//! 3. Certified word scoring (`filter_safe`): an 8-bit sketch of the vocabulary matrix gives approximate scores
//!    with a proven error bound; only words that could still be the top word are scored exactly.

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

const CHUNK: usize = 256;          // block of weights: packed together, converted to f32 together
const PACKED: u32 = 1 << 31;       // flag in a block's offset word
const PACKED_BYTES: usize = 16 + 128 + 256;   // table + 4-bit indices + low bytes

/// A weight matrix [rows, cols], stored packed (see module doc). Owns its bytes.
pub struct Mat {
    rows: usize,
    cols: usize,
    data: Vec<u8>,
    blk: Vec<u32>,   // per (row, block): byte offset / 16, top bit = packed
}

impl Mat {
    fn pack(t: Tensor) -> Mat {
        let (rows, cols) = (t.shape[0], t.shape[1]);
        let nb = cols.div_ceil(CHUNK);
        let mut data = Vec::with_capacity(rows * cols * 2 * 13 / 16);
        let mut blk = Vec::with_capacity(rows * nb);
        let mut tbl = [0u8; 16];
        for r in 0..rows {
            for b in 0..nb {
                let (c0, n) = (b * CHUNK, CHUNK.min(cols - b * CHUNK));
                let w = |j: usize| u16::from_le_bytes([t.data[2 * (r * cols + c0 + j)], t.data[2 * (r * cols + c0 + j) + 1]]);
                // distinct high bytes of this block (at most 16 for the packed form)
                let mut nt = 0;
                let mut fits = n == CHUNK;
                for j in 0..n {
                    let hi = (w(j) >> 8) as u8;
                    if !tbl[..nt].contains(&hi) {
                        if nt == 16 { fits = false; break; }
                        tbl[nt] = hi;
                        nt += 1;
                    }
                }
                assert!(data.len() / 16 < PACKED as usize, "matrix too large");
                if fits {
                    blk.push(PACKED | (data.len() / 16) as u32);
                    data.extend_from_slice(&tbl);
                    for j in (0..CHUNK).step_by(2) {
                        let ix = |j: usize| tbl.iter().position(|&h| h == (w(j) >> 8) as u8).unwrap() as u8;
                        data.push(ix(j) | (ix(j + 1) << 4));
                    }
                    for j in 0..CHUNK { data.push(w(j) as u8); }
                } else {
                    blk.push((data.len() / 16) as u32);
                    for j in 0..n { data.extend_from_slice(&w(j).to_le_bytes()); }
                    while data.len() % 16 != 0 { data.push(0); }
                }
            }
        }
        Mat { rows, cols, data, blk }
    }

    /// Weights of row r, block b, as f32 (exactly the original BF16 values).
    #[inline(always)]
    fn block(&self, r: usize, b: usize, out: &mut [f32]) {
        let e = self.blk[r * self.cols.div_ceil(CHUNK) + b];
        let d = &self.data[16 * (e & !PACKED) as usize..];
        if e & PACKED != 0 {
            let (tbl, ix, lo) = (&d[..16], &d[16..144], &d[144..400]);
            for j in 0..CHUNK {
                let hi = tbl[((ix[j / 2] >> ((j & 1) * 4)) & 15) as usize] as u32;
                out[j] = f32::from_bits((hi << 24) | ((lo[j] as u32) << 16));
            }
        } else {
            for (j, o) in out.iter_mut().enumerate() { *o = bf16(u16::from_le_bytes([d[2 * j], d[2 * j + 1]])); }
        }
    }

    fn row_f32(&self, r: usize, out: &mut [f32]) {
        for (b, c0) in (0..self.cols).step_by(CHUNK).enumerate() {
            let n = CHUNK.min(self.cols - c0);
            self.block(r, b, &mut out[c0..c0 + n]);
        }
    }

    /// One row's dot product with one token, by the same operations `rows_range` uses for that value.
    fn row_dot(&self, r: usize, x: &[f32]) -> f32 {
        let mut w = [0f32; CHUNK];
        let mut acc = 0f32;
        for (b, c0) in (0..self.cols).step_by(CHUNK).enumerate() {
            let n = CHUNK.min(self.cols - c0);
            self.block(r, b, &mut w[..n]);
            let mut part = [0f32; 1];
            kern::plain(&[&w[..n]], &[&x[c0..c0 + n]], &mut part);
            acc += part[0];
        }
        acc
    }

    /// ys[i][r] = Σ_k W[r][k]·xs[i][k] for i < m, r in [r0, r1).
    /// Rows go in pairs; each block is unpacked once and multiplied in 2-row x 2-token tiles (kern::r2t2).
    /// Every (row, token) value is the same operations in the same order whatever m is.
    fn rows_range(&self, xs: &[f32], m: usize, ys: Out, ystride: usize, r0: usize, r1: usize) {
        let mut w = vec![0f32; 2 * CHUNK];
        let mut acc = vec![0f32; 2 * m];
        let mut part = vec![0f32; 2 * m];
        let xcs: Vec<Vec<&[f32]>> = (0..self.cols).step_by(CHUNK).map(|c0| {
            let n = CHUNK.min(self.cols - c0);
            (0..m).map(|i| &xs[i * self.cols + c0..i * self.cols + c0 + n]).collect()
        }).collect();
        let mut r = r0;
        while r < r1 {
            let nr = (r1 - r).min(2);
            acc.iter_mut().for_each(|a| *a = 0.0);
            for (ci, c0) in (0..self.cols).step_by(CHUNK).enumerate() {
                let n = CHUNK.min(self.cols - c0);
                for k in 0..nr { self.block(r + k, ci, &mut w[k * CHUNK..k * CHUNK + n]); }
                let wr: [&[f32]; 2] = [&w[..n], &w[CHUNK..CHUNK + n]];
                if m == 1 { kern::plain(&wr[..nr], &xcs[ci], &mut part[..nr]); } else { kern::r2t2(&wr[..nr], &xcs[ci], &mut part[..nr * m]); }
                for (a, p) in acc.iter_mut().zip(&part[..nr * m]) { *a += p; }
            }
            for k in 0..nr { for i in 0..m { unsafe { *ys.ptr().add(i * ystride + r + k) = acc[k * m + i]; } } }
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

    /// Fraction of blocks stored in the 12-bit form (for reporting).
    pub fn packed_fraction(&self) -> f32 {
        self.blk.iter().filter(|&&e| e & PACKED != 0).count() as f32 / self.blk.len() as f32
    }
}

/// 8-bit sketch of the vocabulary matrix with per-row error data, for certified word scoring.
/// For every word v and any hidden vector x:  |sketch_v(x) - exact_v(x)| <= delta_v(x)  (see `bound`).
struct Sketch { q: Vec<i8>, scale: Vec<f32>, rnorm: Vec<f32>, wnorm: Vec<f32>, cols: usize }

impl Sketch {
    fn build(m: &Mat) -> Sketch {
        let (rows, cols) = (m.rows, m.cols);
        let (mut q, mut scale, mut rnorm, mut wnorm) = (vec![0i8; rows * cols], vec![0f32; rows], vec![0f32; rows], vec![0f32; rows]);
        let mut w = vec![0f32; cols];
        for r in 0..rows {
            m.row_f32(r, &mut w);
            let amax = w.iter().fold(0f32, |a, &v| a.max(v.abs()));
            let s = if amax > 0.0 { amax / 127.0 } else { 1.0 };
            let (mut r2, mut w2) = (0f64, 0f64);
            for (j, &v) in w.iter().enumerate() {
                let qi = (v / s).round().clamp(-127.0, 127.0);
                q[r * cols + j] = qi as i8;
                let res = v as f64 - qi as f64 * s as f64;
                r2 += res * res;
                w2 += v as f64 * v as f64;
            }
            scale[r] = s;
            rnorm[r] = (r2.sqrt() * (1.0 + 1e-6)) as f32 + f32::MIN_POSITIVE;   // rounded up
            wnorm[r] = (w2.sqrt() * (1.0 + 1e-6)) as f32;
        }
        Sketch { q, scale, rnorm, wnorm, cols }
    }

    /// The word with the highest exact score, without reading the full matrix:
    /// approximate every score from the sketch, keep words whose upper bound reaches the best lower bound
    /// (all others are provably below the winner), then score only those exactly (same operations as the
    /// full matmul) and take the first maximum, exactly as `argmax` over the full scores would.
    fn argmax(&self, pool: &Pool, head: &Mat, x: &[f32]) -> u32 {
        let rows = head.rows;
        let mut a = vec![0f32; rows];
        let out = Out(a.as_mut_ptr());
        let nt = pool.threads();
        pool.run(|t| {
            for r in rows * t / nt..rows * (t + 1) / nt {
                let qr = &self.q[r * self.cols..(r + 1) * self.cols];
                let mut acc = [0f32; 16];
                for (qc, xc) in qr.chunks_exact(16).zip(x.chunks_exact(16)) {
                    for i in 0..16 { acc[i] += qc[i] as f32 * xc[i]; }
                }
                unsafe { *out.ptr().add(r) = acc.iter().sum::<f32>() * self.scale[r]; }
            }
        });
        let xn = (x.iter().map(|&v| v as f64 * v as f64).sum::<f64>().sqrt() * (1.0 + 1e-6)) as f32;
        // rounding of both sums: any order of n products/additions is within gamma*sum|terms| (Higham), and
        // sum|terms| <= |x|·|row| by Cauchy-Schwarz
        let n = self.cols as f32 + 8.0;
        let gamma = 1.01 * n * f32::EPSILON / 2.0 / (1.0 - n * f32::EPSILON / 2.0);
        let bound = |r: usize| xn * (self.rnorm[r] + 2.0 * gamma * (2.0 * self.wnorm[r] + self.rnorm[r])) + 1e-30;
        let lower = (0..rows).map(|r| a[r] - bound(r)).fold(f32::NEG_INFINITY, f32::max);
        let mut best = (u32::MAX, f32::NEG_INFINITY);
        for r in (0..rows).filter(|&r| a[r] + bound(r) >= lower) {
            let e = head.row_dot(r, x);
            if e > best.1 || best.0 == u32::MAX { best = (r as u32, e); }
        }
        best.0
    }
}

/// Fixed-order dot product used by norms and attention (per token, so batch-invariant by itself).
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
    let mut w = L;
    while w > 1 { w /= 2; for i in 0..w { acc[i] += acc[i + w]; } }
    let mut s = acc[0];
    for (x, y) in ra.iter().zip(rb) { s += x * y; }
    s
}

/// Matmul kernels. Each computes out[r*m + t] = dot16(w[r], x[t]): 16 running lanes, added in a fixed tree
/// order. Same per-(row, token) operations in every variant, so results are bit-identical across variants
/// and across m (checked by `lf mm`).
pub mod kern {
    const K: usize = 16;

    #[inline(always)]
    fn tree(mut a: [f32; K]) -> f32 {
        let mut w = K;
        while w > 1 { w /= 2; for i in 0..w { a[i] += a[i + w]; } }
        a[0]
    }

    /// one (row, token) pair at a time
    pub fn plain(w: &[&[f32]], xs: &[&[f32]], out: &mut [f32]) {
        let m = xs.len();
        for (r, wr) in w.iter().enumerate() {
            for (t, x) in xs.iter().enumerate() {
                let mut acc = [0f32; K];
                for (a, b) in wr.chunks_exact(K).zip(x.chunks_exact(K)) {
                    let (a, b): (&[f32; K], &[f32; K]) = (a.try_into().unwrap(), b.try_into().unwrap());
                    for i in 0..K { acc[i] = acc[i] + a[i] * b[i]; }
                }
                out[r * m + t] = tree(acc);
            }
        }
    }

    /// tile of 2 rows x 2 tokens: every loaded vector is used twice
    pub fn r2t2(w: &[&[f32]], xs: &[&[f32]], out: &mut [f32]) {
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
                        a[i] = a[i] + v0[i] * y0[i]; b[i] = b[i] + v0[i] * y1[i];
                        c[i] = c[i] + v1[i] * y0[i]; d[i] = d[i] + v1[i] * y1[i];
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
                    plain(&w[r + rr..r + rr + 1], &xs[t..t + 1], &mut o);
                    out[(r + rr) * m + t] = o[0];
                }
            }
            r += 2;
        }
        if r < w.len() { plain(&w[r..], xs, &mut out[r * m..]); }
    }
}

struct Layer {
    attn_norm: Vec<f32>, q_norm: Vec<f32>, k_norm: Vec<f32>, ffn_norm: Vec<f32>,
    q: Mat, k: Mat, v: Mat, o: Mat, gate: Mat, up: Mat, down: Mat,
}

pub struct Model {
    pub cfg: Config,
    embed: Mat,
    head: Option<Mat>,   // None: tied to `embed`
    norm: Vec<f32>,
    layers: Vec<Layer>,
    inv_freq: Vec<f32>,
    sketch: Option<Sketch>,
}

/// Key/value memory of everything the model has read so far.
pub struct Cache { k: Vec<Vec<f32>>, v: Vec<Vec<f32>>, pub len: usize, kv: usize }

impl Cache {
    /// forget everything from position n on (rejected guesses)
    pub fn truncate(&mut self, n: usize) {
        assert!(n <= self.len);
        self.len = n;
        for l in 0..self.k.len() { self.k[l].truncate(n * self.kv); self.v[l].truncate(n * self.kv); }
    }

    /// After a tree check: keep the accepted path. `path[k]` is the batch index of the k-th kept node
    /// (path[0] = 0, the root); its entries move from base + path[k] to base + k, the rest is forgotten.
    pub fn keep_path(&mut self, base: usize, path: &[usize]) {
        let kv = self.kv;
        for l in 0..self.k.len() {
            for (k, &j) in path.iter().enumerate() {
                if j != k {
                    self.k[l].copy_within((base + j) * kv..(base + j + 1) * kv, (base + k) * kv);
                    self.v[l].copy_within((base + j) * kv..(base + j + 1) * kv, (base + k) * kv);
                }
            }
        }
        self.truncate(base + path.len());
    }
}

/// Parent of each token in a batch: `None` for the first one (it follows the cached text).
/// A plain run of tokens is the chain 0 <- 1 <- 2 ...
pub fn chain(m: usize) -> Vec<Option<usize>> { (0..m).map(|i| i.checked_sub(1)).collect() }

impl Model {
    pub fn load(st: &SafeTensors, config_json: &str) -> Model {
        let c = crate::json::Json::parse(config_json).expect("config.json");
        let g = |k: &str| c.get(k).as_u64().unwrap_or_else(|| panic!("config.json: {k}")) as usize;
        let cfg = Config {
            hidden: g("hidden_size"), layers: g("num_hidden_layers"), heads: g("num_attention_heads"),
            kv_heads: g("num_key_value_heads"), head_dim: g("head_dim"), ffn: g("intermediate_size"),
            vocab: g("vocab_size"), eps: c.get("rms_norm_eps").as_f64().unwrap() as f32,
            rope_theta: c.get("rope_theta").as_f64().unwrap() as f32,
        };
        let layers = (0..cfg.layers).map(|i| {
            let p = |s: &str| format!("model.layers.{i}.{s}");
            Layer {
                attn_norm: st.f32_vec(&p("input_layernorm.weight")),
                ffn_norm: st.f32_vec(&p("post_attention_layernorm.weight")),
                q_norm: st.f32_vec(&p("self_attn.q_norm.weight")),
                k_norm: st.f32_vec(&p("self_attn.k_norm.weight")),
                q: Mat::pack(st.bf16(&p("self_attn.q_proj.weight"))),
                k: Mat::pack(st.bf16(&p("self_attn.k_proj.weight"))),
                v: Mat::pack(st.bf16(&p("self_attn.v_proj.weight"))),
                o: Mat::pack(st.bf16(&p("self_attn.o_proj.weight"))),
                gate: Mat::pack(st.bf16(&p("mlp.gate_proj.weight"))),
                up: Mat::pack(st.bf16(&p("mlp.up_proj.weight"))),
                down: Mat::pack(st.bf16(&p("mlp.down_proj.weight"))),
            }
        }).collect();
        let embed = Mat::pack(st.bf16("model.embed_tokens.weight"));
        // a separate lm_head only if it differs from the embeddings
        let head = (st.has("lm_head.weight") && st.bf16("lm_head.weight").data != st.bf16("model.embed_tokens.weight").data)
            .then(|| Mat::pack(st.bf16("lm_head.weight")));
        let hd = cfg.head_dim;
        let inv_freq = (0..hd / 2).map(|i| (cfg.rope_theta as f64).powf(-2.0 * i as f64 / hd as f64) as f32).collect();
        Model { norm: st.f32_vec("model.norm.weight"), cfg, embed, head, layers, inv_freq, sketch: None }
    }

    fn head(&self) -> &Mat { self.head.as_ref().unwrap_or(&self.embed) }

    /// Build the 8-bit vocabulary sketch (extra memory: vocab x hidden bytes) for certified word scoring.
    pub fn enable_sketch(&mut self) { self.sketch = Some(Sketch::build(self.head())); }

    /// Share of weight blocks stored in the 12-bit packed form.
    pub fn packed_fraction(&self) -> f32 {
        let ms: Vec<&Mat> = self.layers.iter().flat_map(|l| [&l.q, &l.k, &l.v, &l.o, &l.gate, &l.up, &l.down]).collect();
        let total: usize = ms.iter().map(|m| m.blk.len()).sum();
        ms.iter().map(|m| m.packed_fraction() * m.blk.len() as f32).sum::<f32>() / total as f32
    }

    pub fn new_cache(&self) -> Cache {
        let kv = self.cfg.kv_heads * self.cfg.head_dim;
        Cache { k: vec![Vec::new(); self.cfg.layers], v: vec![Vec::new(); self.cfg.layers], len: 0, kv }
    }

    /// Read a run of tokens and return full next-token scores for the tokens in `want`.
    pub fn forward(&self, pool: &Pool, cache: &mut Cache, tokens: &[u32], want: &[usize]) -> Vec<f32> {
        let x = self.hidden(pool, cache, tokens, &chain(tokens.len()), want);
        let mut logits = vec![0f32; want.len() * self.cfg.vocab];
        self.head().matmul(pool, &x, want.len(), &mut logits);
        logits
    }

    /// Read a batch of tokens arranged as a tree (`parents`, see `chain`) and return the model's own next
    /// token after every node in `want`. `certified` (needs `enable_sketch`): certified word scoring,
    /// identical result, fewer bytes read.
    pub fn choices(&self, pool: &Pool, cache: &mut Cache, tokens: &[u32], parents: &[Option<usize>], want: &[usize], certified: bool) -> Vec<u32> {
        let x = self.hidden(pool, cache, tokens, parents, want);
        let h = self.cfg.hidden;
        match self.sketch.as_ref().filter(|_| certified) {
            Some(s) => (0..want.len()).map(|j| s.argmax(pool, self.head(), &x[j * h..(j + 1) * h])).collect(),
            None => {
                let v = self.cfg.vocab;
                let mut logits = vec![0f32; want.len() * v];
                self.head().matmul(pool, &x, want.len(), &mut logits);
                (0..want.len()).map(|j| argmax(&logits[j * v..(j + 1) * v])).collect()
            }
        }
    }

    /// The transformer: append the batch to the cache, return the final-normed hidden state of `want` tokens.
    fn hidden(&self, pool: &Pool, cache: &mut Cache, tokens: &[u32], parents: &[Option<usize>], want: &[usize]) -> Vec<f32> {
        let c = &self.cfg;
        let (m, h, hd) = (tokens.len(), c.hidden, c.head_dim);
        let (qd, kvd) = (c.heads * hd, c.kv_heads * hd);
        let base = cache.len;
        // each node's ancestors within the batch, root first, ending with itself
        let mut paths: Vec<Vec<usize>> = Vec::with_capacity(m);
        for i in 0..m {
            let mut p = match parents[i] { Some(par) => { assert!(par < i); paths[par].clone() } None => Vec::new() };
            p.push(i);
            paths.push(p);
        }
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
                let pos = base + paths[i].len() - 1;   // position = depth in the text
                for hh in 0..c.heads { self.norm_rope(&mut q[i * qd + hh * hd..i * qd + (hh + 1) * hd], &l.q_norm, pos); }
                for hh in 0..c.kv_heads { self.norm_rope(&mut k[i * kvd + hh * hd..i * kvd + (hh + 1) * hd], &l.k_norm, pos); }
            }
            cache.k[li].extend_from_slice(&k);
            cache.v[li].extend_from_slice(&v);
            self.attention(pool, &q, &cache.k[li], &cache.v[li], base, &paths, &mut att);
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
        let mut hn = vec![0f32; want.len() * h];
        for (j, &i) in want.iter().enumerate() { rmsnorm(&x[i * h..(i + 1) * h], &self.norm, c.eps, &mut hn[j * h..(j + 1) * h]); }
        hn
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

    /// Attention for the batch: token i reads the cached text (positions 0..base) and then its own ancestors
    /// in the batch, root first, ending with itself: the same keys in the same order as if the text had been
    /// decoded one token at a time. (token, head) pairs are split across threads.
    fn attention(&self, pool: &Pool, q: &[f32], kc: &[f32], vc: &[f32], base: usize, paths: &[Vec<usize>], out: &mut [f32]) {
        let c = &self.cfg;
        let (hd, qd, kvd) = (c.head_dim, c.heads * c.head_dim, c.kv_heads * c.head_dim);
        let group = c.heads / c.kv_heads;
        let scale = 1.0 / (hd as f32).sqrt();
        let outp = Out(out.as_mut_ptr());
        let nt = pool.threads();
        let jobs = paths.len() * c.heads;
        pool.run(|t| {
            let mut scores = Vec::new();
            let mut rows = Vec::new();
            for job in (jobs * t / nt)..(jobs * (t + 1) / nt) {
                let (i, hh) = (job / c.heads, job % c.heads);
                rows.clear();
                rows.extend(0..base);
                rows.extend(paths[i].iter().map(|&j| base + j));
                let qv = &q[i * qd + hh * hd..i * qd + (hh + 1) * hd];
                let kvh = hh / group;
                scores.clear();
                let mut mx = f32::NEG_INFINITY;
                for &p in &rows {
                    let s = dot(qv, &kc[p * kvd + kvh * hd..p * kvd + (kvh + 1) * hd]) * scale;
                    mx = mx.max(s);
                    scores.push(s);
                }
                let mut sum = 0f32;
                for s in scores.iter_mut() { *s = (*s - mx).exp(); sum += *s; }
                let o = unsafe { std::slice::from_raw_parts_mut(outp.ptr().add(i * qd + hh * hd), hd) };
                o.iter_mut().for_each(|v| *v = 0.0);
                for (&p, s) in rows.iter().zip(&scores) {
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
