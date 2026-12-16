//! Guess-and-check decoding, one-to-one with lean/SpecDecode.lean:
//!   guessers propose branches (any tokens at all)                                  `dr ctx`
//!   the branches are merged into a tree and checked in ONE pass of the real model  (model.choices)
//!   walk the tree following the model's own choices = longest accepted branch      `bestAccept`
//!   emit the accepted tokens + the model's own next token, forget the rest         `stepTree`
//! Lean's `specTree_exact`: the output equals normal one-at-a-time decoding, for ANY guesses.
//! model.rs makes the one-pass numbers bit-identical to one-at-a-time, so this holds for the real floats too.

use crate::model::{argmax, chain, Cache, Model};
use crate::pool::Pool;

pub enum Guesser<'a> {
    None,
    /// copy what followed earlier occurrences of the last few tokens: up to `branches` different
    /// continuations, each up to `k` tokens; `k` grows after a full hit and shrinks after a miss (max `n`)
    Ngram { n: usize, k: usize, branches: usize },
    /// a smaller model of the same family guesses `n` tokens greedily, plus `ngram` copied branches
    Draft { model: &'a Model, cache: Cache, n: usize, ngram: usize },
    /// the model's own built-in multi-token-prediction head (Qwen3.5 / Qwen3.8) guesses `n` tokens
    Mtp { n: usize },
}

#[derive(Default, Debug, Clone, Copy)]
pub struct Stats { pub steps: usize, pub drafted: usize, pub accepted: usize }

/// Continuations of the most recent earlier occurrences of the longest matching suffix (distinct, newest first).
fn ngram(seq: &[u32], k: usize, branches: usize) -> Vec<Vec<u32>> {
    let l = seq.len();
    let mut out: Vec<Vec<u32>> = Vec::new();
    if k == 0 || branches == 0 { return out; }
    for n in (2..=4.min(l.saturating_sub(1))).rev() {
        let suffix = &seq[l - n..];
        for i in (l.saturating_sub(4096)..l - n).rev() {
            if &seq[i..i + n] == suffix {
                let cont = seq[i + n..l.min(i + n + k)].to_vec();
                if !cont.is_empty() && !out.contains(&cont) { out.push(cont); }
                if out.len() == branches { return out; }
            }
        }
        if !out.is_empty() { return out; }
    }
    out
}

/// Greedy generation of up to `max_tokens` tokens after `prompt`. `certified`: score words with the sketch
/// (same tokens, fewer bytes read). `emit` is called for every new token; returning false stops generation.
pub fn generate(model: &Model, pool: &Pool, prompt: &[u32], max_tokens: usize, guesser: &mut Guesser,
                certified: bool, eos: &[u32], mut emit: impl FnMut(u32) -> bool) -> (Vec<u32>, Stats) {
    let mut cache = model.new_cache();
    let p = prompt.len();
    // MTP: its memory, its first guess (token, its hidden state), and how many committed pairs it has read
    let mut mtp: Option<(Cache, u32, Vec<f32>)> = None;
    if let Guesser::Mtp { .. } = guesser {
        let hs = model.hidden_states(pool, &mut cache, &prompt[..p - 1]);
        let mut mc = model.mtp_cache();
        // pair (token t+1, hidden of t) for every prompt position
        let (g, o) = model.mtp_step(pool, &mut mc, &prompt[1..p], &hs);
        mtp = Some((mc, g, o));
    } else {
        model.forward(pool, &mut cache, &prompt[..p - 1], &[]);
    }
    if let Guesser::Draft { model: dm, cache: dc, .. } = guesser {
        *dc = dm.new_cache();
        dm.forward(pool, dc, &prompt[..p - 1], &[]);
    }
    let mut seq = prompt.to_vec();
    let mut st = Stats::default();
    'outer: while seq.len() - p < max_tokens {
        let k = max_tokens - (seq.len() - p) - 1;   // never guess past the end
        let mut chain_guess: Vec<u32> = Vec::new();
        let branches: Vec<Vec<u32>> = match guesser {
            Guesser::None => Vec::new(),
            Guesser::Ngram { n, k: cur, branches } => ngram(&seq, (*n).min(*cur).min(k), *branches),
            Guesser::Draft { model: dm, cache: dc, n, ngram: nb } => {
                // the guesser model catches up on tokens it has not read yet, then guesses one at a time
                let mut feed: Vec<u32> = seq[dc.len..].to_vec();
                for _ in 0..(*n).min(k) {
                    let l = dm.forward(pool, dc, &feed, &[feed.len() - 1]);
                    let t = argmax(&l);
                    chain_guess.push(t);
                    feed = vec![t];
                }
                let mut b = vec![chain_guess.clone()];
                b.extend(ngram(&seq, (*n).min(k), *nb));
                b
            }
            Guesser::Mtp { n } => {
                let (mc, g, o) = mtp.as_mut().unwrap();
                let (mut t, mut hstate) = (*g, o.clone());
                for i in 0..(*n).min(k) {
                    chain_guess.push(t);
                    if i + 1 < (*n).min(k) { (t, hstate) = model.mtp_step(pool, mc, &[t], &hstate); }   // speculative
                }
                vec![chain_guess.clone()]
            }
        };

        // merge branches into a tree: node 0 = last token; tokens[i] has parent parents[i]
        let mut tokens = vec![*seq.last().unwrap()];
        let mut parents = chain(1);
        for br in &branches {
            let mut at = 0;
            for &t in br {
                at = match (0..tokens.len()).find(|&j| parents[j] == Some(at) && tokens[j] == t) {
                    Some(j) => j,
                    None => { tokens.push(t); parents.push(Some(at)); tokens.len() - 1 }
                };
            }
        }

        // check the whole tree in one pass: the model's own choice after every node
        let base = seq.len() - 1;
        let want: Vec<usize> = (0..tokens.len()).collect();
        let mtp_len = mtp.as_ref().map(|m| m.0.len);
        let (choice, hid) = model.choices(pool, &mut cache, &tokens, &parents, &want, certified);

        // walk down while the model's choice is one of the children (longest accepted branch)
        let mut path = vec![0];
        loop {
            let cur = *path.last().unwrap();
            match (0..tokens.len()).find(|&j| parents[j] == Some(cur) && tokens[j] == choice[cur]) {
                Some(j) => path.push(j),
                None => break,
            }
        }
        let accepted: Vec<u32> = path[1..].iter().map(|&j| tokens[j]).collect();
        let next = choice[*path.last().unwrap()];
        cache.keep_path(base, &path);
        if let (Some((mc, g, o)), Some(committed)) = (mtp.as_mut(), mtp_len) {
            // drop the MTP's speculative entries, then feed it the newly committed (token, hidden) pairs
            let committed = committed - (chain_guess.len().saturating_sub(1));
            mc.truncate(committed);
            let h = model.cfg.hidden;
            let toks: Vec<u32> = path[1..].iter().map(|&j| tokens[j]).chain(std::iter::once(next)).collect();
            let hs: Vec<f32> = path.iter().flat_map(|&j| hid[j * h..(j + 1) * h].iter().copied()).collect();
            (*g, *o) = model.mtp_step(pool, mc, &toks, &hs);
        }

        // guesser bookkeeping: forget its guesses past what was accepted; adapt the n-gram length
        match guesser {
            Guesser::Draft { cache: dc, .. } => {
                let common = chain_guess.iter().zip(&accepted).take_while(|(a, b)| a == b).count();
                if dc.len > base + 1 + common { dc.truncate(base + 1 + common); }
            }
            Guesser::Ngram { n, k: cur, .. } if !branches.is_empty() => {
                let longest = branches.iter().map(|b| b.len()).max().unwrap_or(0);
                *cur = if accepted.len() == longest { (*cur * 2).min(*n) } else { accepted.len() + 1 };
            }
            _ => {}
        }
        st.steps += 1; st.drafted += tokens.len() - 1; st.accepted += accepted.len();
        for &t in accepted.iter().chain(std::iter::once(&next)) {
            seq.push(t);
            if !emit(t) || eos.contains(&t) || seq.len() - p >= max_tokens { break 'outer; }
        }
    }
    (seq[p..].to_vec(), st)
}
