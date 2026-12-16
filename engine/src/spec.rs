//! Guess-and-check decoding, one-to-one with lean/SpecDecode.lean:
//!   guesser proposes `draft` (any tokens at all)
//!   verify: ONE forward pass over [last token, draft...] gives the model's own choice after every prefix
//!   `accept`: the longest prefix of the draft equal to the model's choices
//!   `step`:   emit accepted guesses + the model's own next token; forget the rest of the draft
//! Lean's `spec_exact`: the output equals normal one-at-a-time decoding, for ANY guesser.
//! model.rs makes the one-pass numbers bit-identical to one-at-a-time, so this holds for the real floats too.

use crate::model::{argmax, Cache, Model};
use crate::pool::Pool;

pub enum Guesser<'a> {
    None,
    /// copy what followed the most recent earlier occurrence of the last few tokens.
    /// `k` adapts: doubles after a fully accepted guess, shrinks to (accepted + 1) after a miss.
    Ngram { n: usize, k: usize },
    /// a model of the same family (smaller, or the same model) guesses n tokens greedily.
    /// keep < 1: it reads only the weights of each layer's largest `keep` fraction of inputs and scores only the
    /// first `vocab` tokens (a mixture-of-experts-style reader); keep = 1: a normal dense model.
    Draft { model: &'a Model<'a>, cache: Cache, n: usize, keep: f32, vocab: usize },
}

#[derive(Default, Debug, Clone, Copy)]
pub struct Stats { pub steps: usize, pub drafted: usize, pub accepted: usize }

fn ngram(seq: &[u32], k: usize) -> Vec<u32> {
    let l = seq.len();
    for n in (2..=4.min(l.saturating_sub(1))).rev() {
        let suffix = &seq[l - n..];
        for i in (l.saturating_sub(4096)..l - n).rev() {
            if &seq[i..i + n] == suffix {
                return seq[i + n..l.min(i + n + k)].to_vec();
            }
        }
    }
    Vec::new()
}

/// Greedy generation of up to `max_tokens` tokens after `prompt`. `emit` is called for every new token;
/// returning false stops generation.
pub fn generate(model: &Model, pool: &Pool, prompt: &[u32], max_tokens: usize, guesser: &mut Guesser,
                eos: &[u32], mut emit: impl FnMut(u32) -> bool) -> (Vec<u32>, Stats) {
    let mut cache = model.new_cache();
    let p = prompt.len();
    model.forward(pool, &mut cache, &prompt[..p - 1], &[]);
    if let Guesser::Draft { model: dm, cache: dc, .. } = guesser {
        *dc = dm.new_cache();
        dm.forward(pool, dc, &prompt[..p - 1], &[]);   // prompt read densely; only guessing is sparse
    }
    let mut seq = prompt.to_vec();
    let mut st = Stats::default();
    'outer: while seq.len() - p < max_tokens {
        let left = max_tokens - (seq.len() - p);
        let k = left - 1;   // never guess past the end
        let draft: Vec<u32> = match guesser {
            Guesser::None => Vec::new(),
            Guesser::Ngram { n, k: cur } => ngram(&seq, (*n).min(*cur).min(k)),
            Guesser::Draft { model: dm, cache: dc, n, keep, vocab } => {
                let mut d = Vec::new();
                // the guesser catches up on tokens it has not read yet, then guesses one at a time
                let feed: Vec<u32> = seq[dc.len..].to_vec();
                if *keep >= 1.0 {
                    let mut feed = feed;
                    for _ in 0..(*n).min(k) {
                        let l = dm.forward(pool, dc, &feed, &[feed.len() - 1]);
                        let t = argmax(&l);
                        d.push(t);
                        feed = vec![t];
                    }
                } else {
                    let mut l = Vec::new();
                    for &t in &feed { l = dm.forward_sparse(pool, dc, t, *keep, *vocab); }
                    for i in 0..(*n).min(k) {
                        let t = argmax(&l);
                        d.push(t);
                        if i + 1 < (*n).min(k) { l = dm.forward_sparse(pool, dc, t, *keep, *vocab); }
                    }
                }
                d
            }
        };
        // verify: one pass over [last, draft...], scores for every position
        let pos0 = seq.len() - 1;
        let mut input = vec![seq[pos0]];
        input.extend_from_slice(&draft);
        let want: Vec<usize> = (0..input.len()).collect();
        let logits = model.forward(pool, &mut cache, &input, &want);
        let v = model.cfg.vocab;
        let choice = |j: usize| argmax(&logits[j * v..(j + 1) * v]);
        // accept: longest prefix of the draft the model agrees with
        let mut a = 0;
        while a < draft.len() && draft[a] == choice(a) { a += 1; }
        let next = choice(a);
        // step: keep last token + accepted guesses in memory, forget the rest
        cache.truncate(pos0 + 1 + a);
        if let Guesser::Draft { cache: dc, .. } = guesser {
            if dc.len > pos0 + 1 + a { dc.truncate(pos0 + 1 + a); }
        }
        if let Guesser::Ngram { n, k: cur } = guesser {
            if !draft.is_empty() { *cur = if a == draft.len() { (*cur * 2).min(*n) } else { a + 1 }; }
        }
        st.steps += 1; st.drafted += draft.len(); st.accepted += a;
        for &t in draft[..a].iter().chain(std::iter::once(&next)) {
            seq.push(t);
            if !emit(t) || eos.contains(&t) || seq.len() - p >= max_tokens { break 'outer; }
        }
    }
    (seq[p..].to_vec(), st)
}
