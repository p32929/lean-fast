mod json;
mod model;
mod pool;
mod safetensors;
mod server;
mod spec;
mod tokenizer;

use model::{argmax, Model};
use pool::Pool;
use safetensors::SafeTensors;
use spec::{generate, Guesser};
use std::collections::HashMap;
use std::io::Write;
use std::time::Instant;
use tokenizer::Tokenizer;

const USAGE: &str = "lf generate --model DIR --prompt TEXT [--tokens N] [--think]
lf check    --model DIR                      (batch == one-at-a-time, bit for bit)
lf cost     --model DIR                      (time to check k tokens in one pass vs 1)
lf bench    --model DIR [--draft DIR] [--tokens N]
lf serve    --model DIR [--draft DIR] [--guess N] [--addr 0.0.0.0:8080]   (OpenAI-compatible API)
common:     --threads N";

const PROMPTS: [(&str, &str); 4] = [
    ("code edit", "Add type hints and a docstring to this function. Return the full code.\n\ndef merge_sorted(a, b):\n    i = j = 0\n    out = []\n    while i < len(a) and j < len(b):\n        if a[i] <= b[j]:\n            out.append(a[i]); i += 1\n        else:\n            out.append(b[j]); j += 1\n    return out + a[i:] + b[j:]"),
    ("rewrite", "Rewrite this paragraph in simpler words, keeping all facts:\n\nThe mitochondrion is an organelle found in most eukaryotic cells. It generates most of the chemical energy needed to power the cell's biochemical reactions, stored in adenosine triphosphate (ATP). Mitochondria have their own DNA and are thought to descend from bacteria that were engulfed by an ancestor of eukaryotic cells about two billion years ago."),
    ("free text", "Explain how a refrigerator works."),
    ("maths", "What is 17 * 23? Show your steps."),
];

fn main() {
    let args: Vec<String> = std::env::args().collect();
    let mut opt = HashMap::new();
    let mut i = 2;
    while i < args.len() {
        let k = args[i].trim_start_matches("--").to_string();
        if i + 1 < args.len() && !args[i + 1].starts_with("--") { opt.insert(k, args[i + 1].clone()); i += 2; }
        else { opt.insert(k, String::new()); i += 1; }
    }
    let get = |k: &str, d: &str| opt.get(k).cloned().unwrap_or_else(|| d.to_string());
    let threads: usize = get("threads", &std::thread::available_parallelism().map(|n| n.get()).unwrap_or(4).to_string()).parse().unwrap();
    let pool = Pool::new(threads);
    let Some(dir) = opt.get("model") else { eprintln!("{USAGE}"); std::process::exit(1) };
    let mut model = Model::load(&SafeTensors::open_dir(dir), &read(dir, "config.json"));   // file bytes freed after packing
    model.enable_sketch();
    let tok = Tokenizer::load(&read(dir, "tokenizer.json"));
    let draft = opt.get("draft").map(|d| Model::load(&SafeTensors::open_dir(d), &read(d, "config.json")));
    eprintln!("loaded: {:.0}% of weight blocks packed to 12 bits", 100.0 * model.packed_fraction());
    let tokens: usize = get("tokens", "200").parse().unwrap();
    match args.get(1).map(|s| s.as_str()) {
        Some("generate") => {
            let ids = tok.encode(&chat(&get("prompt", "Hello!"), opt.contains_key("think")));
            let t0 = Instant::now();
            let mut n = 0;
            generate(&model, &pool, &ids, tokens, &mut Guesser::None, true, &tok.eos, |t| {
                n += 1;
                print!("{}", tok.decode(&[t]));
                std::io::stdout().flush().ok();
                true
            });
            eprintln!("\n[{n} tokens, {:.2} tok/s, {threads} threads]", n as f64 / t0.elapsed().as_secs_f64());
        }
        Some("check") => check(&model, &pool, &tok),
        Some("mm") => {
            // kernel micro-benchmark on synthetic data shaped like one 3072x1024 matrix, single thread
            use model::kern;
            let (rows, cols) = (3072usize, 1024usize);
            let w: Vec<f32> = (0..rows * cols).map(|i| ((i * 7919 % 1000) as f32 - 500.0) / 1e3).collect();
            let xs: Vec<Vec<f32>> = (0..8).map(|t| (0..cols).map(|i| (((i + t * 31) * 104729 % 997) as f32 - 498.0) / 1e3).collect()).collect();
            let kernels: [(&str, fn(&[&[f32]], &[&[f32]], &mut [f32])); 2] = [("plain", kern::plain), ("2x2 tile", kern::r2t2)];
            let mut ref1: Vec<f32> = Vec::new();
            for (name, f) in kernels {
                let mut line = format!("{name:11}");
                let (mut t1, mut exact) = (0.0, true);
                for m in [1usize, 2, 3, 4, 8] {
                    let xr: Vec<&[f32]> = xs[..m].iter().map(|v| v.as_slice()).collect();
                    let mut out = vec![0f32; 4 * m];
                    let run = |res: &mut Vec<f32>, out: &mut Vec<f32>| {
                        res.iter_mut().for_each(|v| *v = 0.0);
                        for r0 in (0..rows).step_by(4) {
                            for c0 in (0..cols).step_by(256) {
                                let wr: Vec<&[f32]> = (r0..r0 + 4).map(|r| &w[r * cols + c0..r * cols + c0 + 256]).collect();
                                let xc: Vec<&[f32]> = xr.iter().map(|x| &x[c0..c0 + 256]).collect();
                                f(&wr, &xc, out);
                                for k in 0..4 { for t in 0..m { res[t * rows + r0 + k] += out[k * m + t]; } }
                            }
                        }
                    };
                    let mut res = vec![0f32; rows * m];
                    let mut best = f64::MAX;
                    for _ in 0..5 {
                        let t0 = Instant::now();
                        run(&mut res, &mut out);
                        best = best.min(t0.elapsed().as_secs_f64());
                    }
                    if m == 1 && name == "plain" { ref1 = res[..rows].to_vec(); }   // reference for every variant and m
                    let same = res[..rows].iter().zip(&ref1).all(|(a, b)| a.to_bits() == b.to_bits());
                    if !same { exact = false; }
                    if m == 1 { t1 = best; }
                    line += &format!("  m={m}: {:5.2} ms ({:.2}x)", best * 1e3, best / t1);
                }
                println!("{line}  batch==single: {exact}");
            }
        }
        Some("cost") => {
            // time of one pass over k tokens (after a 200-token context), relative to k = 1
            let ctx: Vec<u32> = tok.encode(&"The quick brown fox jumps over the lazy dog. ".repeat(20));
            let mut cache = model.new_cache();
            model.forward(&pool, &mut cache, &ctx, &[]);
            let base = cache.len;
            let mut t1 = 0.0;
            for k in [1, 2, 3, 4, 6, 8] {
                let want: Vec<usize> = (0..k).collect();
                let mut best = f64::MAX;
                for _ in 0..5 {
                    let t0 = Instant::now();
                    model.forward(&pool, &mut cache, &ctx[..k], &want);
                    best = best.min(t0.elapsed().as_secs_f64());
                    cache.truncate(base);
                }
                if k == 1 { t1 = best; }
                println!("check {k} tokens in one pass: {:7.1} ms  ({:.2}x the cost of 1)", best * 1e3, best / t1);
            }
        }
        Some("bench") => bench(&model, draft.as_ref(), &pool, &tok, tokens, threads),
        Some("serve") => {
            let name = std::path::Path::new(dir).file_name().unwrap().to_string_lossy().to_string();
            server::Server { model: &model, draft: draft.as_ref(), pool: &pool, tok: &tok, name,
                             guess_n: get("guess", "4").parse().unwrap() }.run(&get("addr", "127.0.0.1:8080"));
        }
        _ => eprintln!("{USAGE}"),
    }
}

fn read(dir: &str, f: &str) -> String {
    std::fs::read_to_string(format!("{dir}/{f}")).unwrap_or_else(|e| panic!("{dir}/{f}: {e}"))
}

/// Qwen chat format. Without --think the model is told to skip its hidden reasoning.
fn chat(msg: &str, think: bool) -> String {
    format!("<|im_start|>user\n{msg}<|im_end|>\n<|im_start|>assistant\n{}", if think { "" } else { "<think>\n\n</think>\n\n" })
}

/// Exactness check on the real model: decode 48 tokens one at a time, then redo pieces of it as one batch, as a
/// guess tree, and with certified scoring, and compare every score / choice bit for bit. Each test rebuilds the
/// memory by one-at-a-time decoding (recurrent layers cannot be rewound arbitrarily).
fn check(model: &Model, pool: &Pool, tok: &Tokenizer) {
    let prompt = tok.encode(&chat("Explain in detail how a refrigerator works.", false));
    let v = model.cfg.vocab;
    let base = prompt.len() - 1;
    let replay = |n: usize, seq: &[u32]| {
        let mut c = model.new_cache();
        model.forward(pool, &mut c, &prompt[..base], &[]);
        for i in 0..n { model.forward(pool, &mut c, &[seq[base + i]], &[]); }
        c
    };
    let mut seq = prompt.clone();
    let mut single = Vec::new();
    let mut cache = replay(0, &seq);
    for _ in 0..48 {
        let l = model.forward(pool, &mut cache, &[*seq.last().unwrap()], &[0]);
        seq.push(argmax(&l));
        single.push(l);
    }
    let mut bad = 0;
    for off in [0, 17, 40] {
        for k in [2, 4, 8] {
            let mut cache = replay(off, &seq);
            let want: Vec<usize> = (0..k).collect();
            let l = model.forward(pool, &mut cache, &seq[base + off..base + off + k], &want);
            let diff = (0..k).map(|j| (0..v).filter(|&x| l[j * v + x].to_bits() != single[off + j][x].to_bits()).count()).sum::<usize>();
            println!("offset {off:2} batch {k}: {}", if diff == 0 { "bit-identical".to_string() } else { format!("DIFFERENT ({diff} values)") });
            bad += diff;
        }
    }
    // guess tree: root + [true next, fake] + the true path continuing; true-path nodes must give the same choices
    // as one-at-a-time decoding (with and without certified scoring), and keeping the path must leave exactly the
    // memory one-at-a-time decoding would have
    for off in [0, 21] {
        let t = &seq[base + off..base + off + 5];
        let tokens = [t[0], t[1], (t[1] + 1) % v as u32, t[2], t[3]];
        let parents = [None, Some(0), Some(0), Some(1), Some(3)];
        let want: Vec<u32> = (0..4).map(|j| argmax(&single[off + j])).collect();
        for certified in [false, true] {
            let mut cache = replay(off, &seq);
            let (c, _) = model.choices(pool, &mut cache, &tokens, &parents, &[0, 1, 3, 4], certified);
            let ok = c == want;
            println!("offset {off:2} tree (certified={certified}): {}", if ok { "same choices as one-at-a-time" } else { "DIFFERENT" });
            bad += !ok as usize;
            cache.keep_path(base + off, &[0, 1, 3, 4]);
            let l = model.forward(pool, &mut cache, &[t[4]], &[0]);
            let same = l.iter().zip(&single[off + 4]).all(|(a, b)| a.to_bits() == b.to_bits());
            println!("offset {off:2} after keeping the path: {}", if same { "bit-identical" } else { "DIFFERENT" });
            bad += !same as usize;
        }
    }
    println!("RESULT: {}", if bad == 0 { "exact (batch, tree and certified scoring all match one-at-a-time decoding)" } else { "NOT exact" });
    println!("text: {}", tok.decode(&seq[prompt.len()..]));
}

fn bench<'a>(model: &Model, draft: Option<&'a Model>, pool: &Pool, tok: &Tokenizer, tokens: usize, threads: usize) {
    let prompts: Vec<_> = PROMPTS.iter().map(|(n, p)| (*n, tok.encode(&chat(p, false)))).collect();
    // (name, certified scoring, guesser)
    let mut configs: Vec<(String, bool, Box<dyn Fn() -> Guesser<'a> + 'a>)> = vec![
        ("normal".into(), false, Box::new(|| Guesser::None)),
        ("certified scoring".into(), true, Box::new(|| Guesser::None)),
        ("+ ngram 1 branch".into(), true, Box::new(|| Guesser::Ngram { n: 4, k: 4, branches: 1 })),
        ("+ ngram tree 3".into(), true, Box::new(|| Guesser::Ngram { n: 4, k: 4, branches: 3 })),
    ];
    if model.mtp.is_some() {
        for n in [2, 3, 4] {
            configs.push((format!("+ MTP n={n}"), true, Box::new(move || Guesser::Mtp { n })));
        }
    }
    if let Some(dm) = draft {
        for n in [2, 3] {
            configs.push((format!("+ draft n={n}"), true, Box::new(move || Guesser::Draft { model: dm, cache: dm.new_cache(), n, ngram: 0 })));
            configs.push((format!("+ draft n={n} + ngram 2"), true, Box::new(move || Guesser::Draft { model: dm, cache: dm.new_cache(), n, ngram: 2 })));
        }
    }
    println!("# {threads} threads, {tokens} tokens per prompt");
    let mut base: Vec<(Vec<u32>, f64)> = Vec::new();
    for (name, certified, make) in &configs {
        let mut res = Vec::new();
        let (mut steps, mut drafted, mut acc) = (0, 0, 0);
        for (_, ids) in &prompts {
            let t0 = Instant::now();
            let (out, s) = generate(model, pool, ids, tokens, &mut make(), *certified, &tok.eos, |_| true);
            res.push((out.clone(), out.len() as f64 / t0.elapsed().as_secs_f64()));
            steps += s.steps; drafted += s.drafted; acc += s.accepted;
        }
        if base.is_empty() { base = res.clone(); }
        let same = res.iter().zip(&base).all(|(a, b)| a.0 == b.0);
        let total = |r: &[(Vec<u32>, f64)]| r.iter().map(|x| x.0.len() as f64).sum::<f64>() / r.iter().map(|x| x.0.len() as f64 / x.1).sum::<f64>();
        let (t, bt) = (total(&res), total(&base));
        let per: Vec<String> = prompts.iter().zip(res.iter().zip(&base)).map(|((n, _), (r, b))| format!("{n}: {:.2}x", r.1 / b.1)).collect();
        println!("{name:24} identical={same:<5} {t:6.2} tok/s ({:.2}x)  {}  | guesses right {acc}/{drafted}, {steps} steps",
                 t / bt, per.join("  "));
    }
}
