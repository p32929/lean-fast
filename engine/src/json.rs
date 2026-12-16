//! Minimal JSON: parse (config.json, tokenizer.json, safetensors headers, API requests) and write strings.

use std::collections::HashMap;

#[derive(Debug, Clone, PartialEq)]
pub enum Json { Null, Bool(bool), Num(f64), Str(String), Arr(Vec<Json>), Obj(Vec<(String, Json)>) }

static NULL: Json = Json::Null;

impl Json {
    pub fn parse(s: &str) -> Result<Json, String> {
        let b = s.as_bytes();
        let mut p = 0;
        let v = value(b, &mut p)?;
        ws(b, &mut p);
        if p != b.len() { return Err(format!("trailing data at {p}")); }
        Ok(v)
    }
    pub fn get(&self, k: &str) -> &Json {
        if let Json::Obj(kv) = self { kv.iter().find(|(a, _)| a == k).map(|(_, v)| v).unwrap_or(&NULL) } else { &NULL }
    }
    pub fn as_str(&self) -> Option<&str> { if let Json::Str(s) = self { Some(s) } else { None } }
    pub fn as_f64(&self) -> Option<f64> { if let Json::Num(n) = self { Some(*n) } else { None } }
    pub fn as_u64(&self) -> Option<u64> { self.as_f64().filter(|n| *n >= 0.0 && n.fract() == 0.0).map(|n| n as u64) }
    pub fn as_bool(&self) -> Option<bool> { if let Json::Bool(b) = self { Some(*b) } else { None } }
    pub fn as_array(&self) -> Option<&Vec<Json>> { if let Json::Arr(a) = self { Some(a) } else { None } }
    pub fn as_object(&self) -> Option<&Vec<(String, Json)>> { if let Json::Obj(o) = self { Some(o) } else { None } }
    /// object as a map (for big objects like a 150k-entry vocabulary)
    pub fn to_map(&self) -> HashMap<&str, &Json> {
        self.as_object().map(|o| o.iter().map(|(k, v)| (k.as_str(), v)).collect()).unwrap_or_default()
    }
}

/// JSON string literal for `s` (with quotes).
pub fn quote(s: &str) -> String {
    let mut o = String::with_capacity(s.len() + 2);
    o.push('"');
    for c in s.chars() {
        match c {
            '"' => o.push_str("\\\""), '\\' => o.push_str("\\\\"), '\n' => o.push_str("\\n"),
            '\r' => o.push_str("\\r"), '\t' => o.push_str("\\t"),
            c if (c as u32) < 0x20 => o.push_str(&format!("\\u{:04x}", c as u32)),
            c => o.push(c),
        }
    }
    o.push('"');
    o
}

fn ws(b: &[u8], p: &mut usize) { while *p < b.len() && b[*p].is_ascii_whitespace() { *p += 1; } }

fn value(b: &[u8], p: &mut usize) -> Result<Json, String> {
    ws(b, p);
    match b.get(*p) {
        Some(b'{') => {
            *p += 1;
            let mut kv = Vec::new();
            ws(b, p);
            if b.get(*p) == Some(&b'}') { *p += 1; return Ok(Json::Obj(kv)); }
            loop {
                ws(b, p);
                let k = string(b, p)?;
                ws(b, p);
                if b.get(*p) != Some(&b':') { return Err(format!("expected ':' at {p}")); }
                *p += 1;
                kv.push((k, value(b, p)?));
                ws(b, p);
                match b.get(*p) { Some(b',') => *p += 1, Some(b'}') => { *p += 1; return Ok(Json::Obj(kv)); }
                                  _ => return Err(format!("expected ',' or '}}' at {p}")) }
            }
        }
        Some(b'[') => {
            *p += 1;
            let mut a = Vec::new();
            ws(b, p);
            if b.get(*p) == Some(&b']') { *p += 1; return Ok(Json::Arr(a)); }
            loop {
                a.push(value(b, p)?);
                ws(b, p);
                match b.get(*p) { Some(b',') => *p += 1, Some(b']') => { *p += 1; return Ok(Json::Arr(a)); }
                                  _ => return Err(format!("expected ',' or ']' at {p}")) }
            }
        }
        Some(b'"') => Ok(Json::Str(string(b, p)?)),
        Some(b't') if b[*p..].starts_with(b"true") => { *p += 4; Ok(Json::Bool(true)) }
        Some(b'f') if b[*p..].starts_with(b"false") => { *p += 5; Ok(Json::Bool(false)) }
        Some(b'n') if b[*p..].starts_with(b"null") => { *p += 4; Ok(Json::Null) }
        Some(_) => {
            let s = *p;
            while *p < b.len() && matches!(b[*p], b'-' | b'+' | b'.' | b'e' | b'E' | b'0'..=b'9') { *p += 1; }
            std::str::from_utf8(&b[s..*p]).unwrap().parse().map(Json::Num).map_err(|_| format!("bad value at {s}"))
        }
        None => Err("unexpected end".into()),
    }
}

fn string(b: &[u8], p: &mut usize) -> Result<String, String> {
    if b.get(*p) != Some(&b'"') { return Err(format!("expected string at {p}")); }
    *p += 1;
    let mut out: Vec<u8> = Vec::new();
    loop {
        match b.get(*p) {
            None => return Err("unterminated string".into()),
            Some(b'"') => { *p += 1; return String::from_utf8(out).map_err(|e| e.to_string()); }
            Some(b'\\') => {
                *p += 1;
                let e = *b.get(*p).ok_or("bad escape")?;
                *p += 1;
                match e {
                    b'n' => out.push(b'\n'), b't' => out.push(b'\t'), b'r' => out.push(b'\r'),
                    b'b' => out.push(8), b'f' => out.push(12), b'/' => out.push(b'/'),
                    b'\\' => out.push(b'\\'), b'"' => out.push(b'"'),
                    b'u' => {
                        let hex = |p: &mut usize| -> Result<u32, String> {
                            let h = std::str::from_utf8(b.get(*p..*p + 4).ok_or("short \\u")?).map_err(|e| e.to_string())?;
                            *p += 4;
                            u32::from_str_radix(h, 16).map_err(|e| e.to_string())
                        };
                        let mut c = hex(p)?;
                        if (0xD800..0xDC00).contains(&c) && b.get(*p..*p + 2) == Some(b"\\u") {
                            *p += 2;
                            let lo = hex(p)?;
                            c = 0x10000 + ((c - 0xD800) << 10) + (lo - 0xDC00);
                        }
                        let ch = char::from_u32(c).unwrap_or('\u{FFFD}');
                        out.extend_from_slice(ch.encode_utf8(&mut [0; 4]).as_bytes());
                    }
                    _ => return Err("bad escape".into()),
                }
            }
            Some(&c) => { out.push(c); *p += 1; }
        }
    }
}
