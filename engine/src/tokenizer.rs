//! Byte-level BPE tokenizer read from tokenizer.json (Qwen2/Qwen3 style).
//! encode: split out special tokens, split text into pieces (Qwen's pre-tokenizer rules, hand-written
//! below), map bytes to printable chars, then merge adjacent pairs by rank until no merge applies.

use std::collections::HashMap;

pub struct Tokenizer {
    vocab: HashMap<String, u32>,
    id_to_tok: Vec<String>,
    ranks: HashMap<(String, String), usize>,
    added: Vec<(String, u32)>,       // special/added tokens, longest first
    byte_enc: [char; 256],
    byte_dec: HashMap<char, u8>,
    pub eos: Vec<u32>,
}

/// GPT-2's reversible byte -> printable unicode char map.
fn bytes_to_unicode() -> [char; 256] {
    let mut map = ['\0'; 256];
    let mut n = 0u32;
    for b in 0..256u32 {
        let printable = (33..=126).contains(&b) || (161..=172).contains(&b) || (174..=255).contains(&b);
        map[b as usize] = if printable { char::from_u32(b).unwrap() } else { n += 1; char::from_u32(255 + n).unwrap() };
    }
    map
}

impl Tokenizer {
    pub fn load(tokenizer_json: &str) -> Tokenizer {
        let j = crate::json::Json::parse(tokenizer_json).expect("tokenizer.json");
        let mut vocab: HashMap<String, u32> = j.get("model").get("vocab").as_object().unwrap().iter()
            .map(|(k, v)| (k.clone(), v.as_u64().unwrap() as u32)).collect();
        let mut ranks = HashMap::new();
        for (r, m) in j.get("model").get("merges").as_array().unwrap().iter().enumerate() {
            let (a, b) = match m {
                crate::json::Json::Str(s) => { let (a, b) = s.split_once(' ').unwrap(); (a.to_string(), b.to_string()) }
                crate::json::Json::Arr(p) => (p[0].as_str().unwrap().to_string(), p[1].as_str().unwrap().to_string()),
                _ => panic!("bad merge"),
            };
            ranks.insert((a, b), r);
        }
        let mut added: Vec<(String, u32)> = j.get("added_tokens").as_array().unwrap().iter()
            .map(|t| (t.get("content").as_str().unwrap().to_string(), t.get("id").as_u64().unwrap() as u32)).collect();
        for (s, id) in &added { vocab.insert(s.clone(), *id); }
        added.sort_by(|a, b| b.0.len().cmp(&a.0.len()));
        let n = vocab.values().max().unwrap() + 1;
        let mut id_to_tok = vec![String::new(); n as usize];
        for (s, &id) in &vocab { id_to_tok[id as usize] = s.clone(); }
        let byte_enc = bytes_to_unicode();
        let byte_dec = byte_enc.iter().enumerate().map(|(b, &c)| (c, b as u8)).collect();
        let eos = ["<|im_end|>", "<|endoftext|>"].iter().filter_map(|s| vocab.get(*s).copied()).collect();
        Tokenizer { vocab, id_to_tok, ranks, added, byte_enc, byte_dec, eos }
    }

    pub fn encode(&self, text: &str) -> Vec<u32> {
        let mut out = Vec::new();
        let mut rest = text;
        'outer: while !rest.is_empty() {
            // earliest special token occurrence
            let mut first: Option<(usize, &str, u32)> = None;
            for (s, id) in &self.added {
                if let Some(p) = rest.find(s.as_str()) {
                    if first.is_none_or(|(fp, fs, _)| p < fp || (p == fp && s.len() > fs.len())) { first = Some((p, s, *id)); }
                }
            }
            match first {
                Some((p, s, id)) => {
                    self.encode_plain(&rest[..p], &mut out);
                    out.push(id);
                    rest = &rest[p + s.len()..];
                }
                None => { self.encode_plain(rest, &mut out); break 'outer; }
            }
        }
        out
    }

    fn encode_plain(&self, text: &str, out: &mut Vec<u32>) {
        for piece in pretokenize(text) {
            let mapped: Vec<String> = piece.bytes().map(|b| self.byte_enc[b as usize].to_string()).collect();
            for t in self.bpe(mapped) { out.push(self.vocab[&t]); }
        }
    }

    fn bpe(&self, mut parts: Vec<String>) -> Vec<String> {
        loop {
            let mut best: Option<(usize, usize)> = None;   // (rank, index)
            for i in 0..parts.len().saturating_sub(1) {
                if let Some(&r) = self.ranks.get(&(parts[i].clone(), parts[i + 1].clone())) {
                    if best.is_none_or(|(br, _)| r < br) { best = Some((r, i)); }
                }
            }
            let Some((_, i)) = best else { return parts };
            let merged = format!("{}{}", parts[i], parts[i + 1]);
            parts.splice(i..i + 2, [merged]);
        }
    }

    pub fn decode(&self, ids: &[u32]) -> String {
        let mut bytes = Vec::new();
        for &id in ids {
            let t = &self.id_to_tok[id as usize];
            if self.added.iter().any(|(s, _)| s == t) { bytes.extend_from_slice(t.as_bytes()); continue; }
            for c in t.chars() { bytes.push(self.byte_dec[&c]); }
        }
        String::from_utf8_lossy(&bytes).into_owned()
    }
}

fn is_l(c: char) -> bool { c.is_alphabetic() }
fn is_n(c: char) -> bool { c.is_numeric() }
fn is_nl(c: char) -> bool { c == '\r' || c == '\n' }

/// Qwen2 pre-tokenizer, the regex
///   (?i:'s|'t|'re|'ve|'m|'ll|'d)|[^\r\n\p{L}\p{N}]?\p{L}+|\p{N}| ?[^\s\p{L}\p{N}]+[\r\n]*|\s*[\r\n]+|\s+(?!\S)|\s+
/// written out as a scanner: at each position try the alternatives in order, take the first that matches.
pub fn pretokenize(text: &str) -> Vec<&str> {
    let cs: Vec<(usize, char)> = text.char_indices().collect();
    let n = cs.len();
    let at = |i: usize| cs[i].1;
    let byte = |i: usize| if i < n { cs[i].0 } else { text.len() };
    let mut out = Vec::new();
    let mut i = 0;
    while i < n {
        let c = at(i);
        let mut end = 0;
        // 1. contractions
        if c == '\'' {
            let rest: String = cs[i + 1..n.min(i + 3)].iter().map(|x| x.1.to_ascii_lowercase()).collect();
            for s in ["re", "ve", "ll", "s", "t", "m", "d"] {
                if rest.starts_with(s) { end = i + 1 + s.len(); break; }
            }
        }
        // 2. optional non-letter/number/newline, then letters
        if end == 0 {
            let start = if !is_nl(c) && !is_l(c) && !is_n(c) && i + 1 < n && is_l(at(i + 1)) { i + 1 } else { i };
            if is_l(at(start)) {
                let mut j = start;
                while j < n && is_l(at(j)) { j += 1; }
                end = j;
            }
        }
        // 3. one number character
        if end == 0 && is_n(c) { end = i + 1; }
        // 4. optional space, run of symbols, then newlines
        if end == 0 {
            let s = if c == ' ' && i + 1 < n && !at(i + 1).is_whitespace() && !is_l(at(i + 1)) && !is_n(at(i + 1)) { i + 1 } else { i };
            let sym = |ch: char| !ch.is_whitespace() && !is_l(ch) && !is_n(ch);
            if sym(at(s)) {
                let mut j = s;
                while j < n && sym(at(j)) { j += 1; }
                while j < n && is_nl(at(j)) { j += 1; }
                end = j;
            }
        }
        if end == 0 && c.is_whitespace() {
            let mut j = i;
            while j < n && at(j).is_whitespace() { j += 1; }
            // 5. whitespace ending in newline(s): up to the last newline in the run
            if let Some(last_nl) = (i..j).rev().find(|&p| is_nl(at(p))) {
                end = last_nl + 1;
            } else if j == n || j - i == 1 {
                end = j;                        // 6./7. at end of text, or a single space before text
            } else {
                end = j - 1;                    // 6. leave the last space to attach to the next word
            }
        }
        if end == 0 { end = i + 1; }
        out.push(&text[byte(i)..byte(end)]);
        i = end;
    }
    out
}
