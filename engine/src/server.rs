//! Minimal OpenAI-compatible HTTP server (std::net only).
//!   GET  /v1/models
//!   POST /v1/chat/completions   {"messages": [...], "max_tokens": N, "stream": bool,
//!                                "chat_template_kwargs": {"enable_thinking": bool}}
//! Decoding is greedy (temperature is ignored) and uses lossless guess-and-check, so every answer is
//! exactly what normal one-token-at-a-time decoding would produce.

use crate::json::{quote, Json};
use crate::model::Model;
use crate::pool::Pool;
use crate::spec::{generate, Guesser};
use crate::tokenizer::Tokenizer;
use std::io::{BufRead, BufReader, Read, Write};
use std::net::{TcpListener, TcpStream};
use std::time::{SystemTime, UNIX_EPOCH};

pub struct Server<'a> {
    pub model: &'a Model,
    pub draft: Option<&'a Model>,
    pub pool: &'a Pool,
    pub tok: &'a Tokenizer,
    pub name: String,
    pub guess_n: usize,
}

impl<'a> Server<'a> {
    pub fn run(&self, addr: &str) {
        let listener = TcpListener::bind(addr).unwrap_or_else(|e| panic!("bind {addr}: {e}"));
        eprintln!("listening on http://{addr}  (model {}, guesser {})", self.name,
                  if self.draft.is_some() { "draft model" } else if self.model.mtp.is_some() { "built-in MTP" } else { "n-gram" });
        for stream in listener.incoming().flatten() {
            if let Err(e) = self.handle(stream) { eprintln!("request error: {e}"); }
        }
    }

    fn handle(&self, mut s: TcpStream) -> std::io::Result<()> {
        let mut r = BufReader::new(s.try_clone()?);
        let mut line = String::new();
        r.read_line(&mut line)?;
        let mut parts = line.split_whitespace();
        let (method, path) = (parts.next().unwrap_or(""), parts.next().unwrap_or(""));
        let mut len = 0;
        loop {
            let mut h = String::new();
            if r.read_line(&mut h)? == 0 || h == "\r\n" || h == "\n" { break; }
            if let Some((k, v)) = h.split_once(':') {
                if k.eq_ignore_ascii_case("content-length") { len = v.trim().parse().unwrap_or(0); }
            }
        }
        let mut body = vec![0u8; len];
        r.read_exact(&mut body)?;
        match (method, path) {
            ("GET", "/v1/models") => respond(&mut s, 200, &format!(
                r#"{{"object":"list","data":[{{"id":{},"object":"model","owned_by":"lean-fast"}}]}}"#, quote(&self.name))),
            ("POST", "/v1/chat/completions") => match Json::parse(&String::from_utf8_lossy(&body)) {
                Ok(req) => self.chat(&mut s, &req),
                Err(e) => respond(&mut s, 400, &format!(r#"{{"error":{{"message":{}}}}}"#, quote(&format!("bad json: {e}")))),
            },
            _ => respond(&mut s, 404, r#"{"error":{"message":"not found"}}"#),
        }
    }

    fn chat(&self, s: &mut TcpStream, req: &Json) -> std::io::Result<()> {
        let mut prompt = String::new();
        for m in req.get("messages").as_array().map(|a| a.as_slice()).unwrap_or(&[]) {
            let content = match m.get("content") {
                Json::Str(t) => t.clone(),
                Json::Arr(parts) => parts.iter().filter_map(|p| p.get("text").as_str()).collect::<Vec<_>>().join(""),
                _ => String::new(),
            };
            prompt += &format!("<|im_start|>{}\n{}<|im_end|>\n", m.get("role").as_str().unwrap_or("user"), content);
        }
        prompt += "<|im_start|>assistant\n";
        if req.get("chat_template_kwargs").get("enable_thinking").as_bool() == Some(false) { prompt += "<think>\n\n</think>\n\n"; }
        let ids = self.tok.encode(&prompt);
        let max = req.get("max_tokens").as_u64().or(req.get("max_completion_tokens").as_u64()).unwrap_or(1024) as usize;
        let stream = req.get("stream").as_bool().unwrap_or(false);
        let id = format!("chatcmpl-{}", now());
        let name = quote(&self.name);
        let mut guesser = match self.draft {
            Some(dm) => Guesser::Draft { model: dm, cache: dm.new_cache(), n: self.guess_n, ngram: 2 },
            None if self.model.mtp.is_some() => Guesser::Mtp { n: self.guess_n },
            None => Guesser::Ngram { n: self.guess_n, k: self.guess_n, branches: 3 },
        };

        if stream {
            write!(s, "HTTP/1.1 200 OK\r\nContent-Type: text/event-stream\r\nCache-Control: no-cache\r\nConnection: close\r\n\r\n")?;
            let mut out: Vec<u32> = Vec::new();
            let mut sent = 0;   // bytes of decoded text already sent
            let mut alive = true;
            let (toks, _) = generate(self.model, self.pool, &ids, max, &mut guesser, true, &self.tok.eos, |t| {
                if self.tok.eos.contains(&t) { return true; }
                out.push(t);
                let text = self.tok.decode(&out);
                if text.ends_with('\u{FFFD}') { return true; }   // wait for the rest of a multi-byte character
                let delta = quote(&text[sent..]);
                sent = text.len();
                alive = write!(s, "data: {{\"id\":\"{id}\",\"object\":\"chat.completion.chunk\",\"created\":{},\"model\":{name},\"choices\":[{{\"index\":0,\"delta\":{{\"content\":{delta}}},\"finish_reason\":null}}]}}\n\n", now())
                    .and_then(|_| s.flush()).is_ok();
                alive
            });
            let finish = if toks.last().is_some_and(|t| self.tok.eos.contains(t)) { "stop" } else { "length" };
            if alive {
                write!(s, "data: {{\"id\":\"{id}\",\"object\":\"chat.completion.chunk\",\"created\":{},\"model\":{name},\"choices\":[{{\"index\":0,\"delta\":{{}},\"finish_reason\":\"{finish}\"}}]}}\n\ndata: [DONE]\n\n", now())?;
            }
            return Ok(());
        }

        let (toks, _) = generate(self.model, self.pool, &ids, max, &mut guesser, true, &self.tok.eos, |_| true);
        let ended = toks.last().is_some_and(|t| self.tok.eos.contains(t));
        let text_ids = if ended { &toks[..toks.len() - 1] } else { &toks[..] };
        respond(s, 200, &format!(
            "{{\"id\":\"{id}\",\"object\":\"chat.completion\",\"created\":{},\"model\":{name},\"choices\":[{{\"index\":0,\"message\":{{\"role\":\"assistant\",\"content\":{}}},\"finish_reason\":\"{}\"}}],\"usage\":{{\"prompt_tokens\":{},\"completion_tokens\":{},\"total_tokens\":{}}}}}",
            now(), quote(&self.tok.decode(text_ids)), if ended { "stop" } else { "length" },
            ids.len(), toks.len(), ids.len() + toks.len()))
    }
}

fn now() -> u64 { SystemTime::now().duration_since(UNIX_EPOCH).map(|d| d.as_secs()).unwrap_or(0) }

fn respond(s: &mut TcpStream, code: u16, body: &str) -> std::io::Result<()> {
    let status = match code { 200 => "OK", 400 => "Bad Request", _ => "Not Found" };
    write!(s, "HTTP/1.1 {code} {status}\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{body}", body.len())
}
