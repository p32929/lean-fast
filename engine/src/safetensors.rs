//! safetensors reader: [8-byte header length][JSON header: name -> {dtype, shape, data_offsets}][raw data].
//! Files are read into memory once; weights are used in place (BF16 = top 16 bits of an f32).

use crate::json::Json;
use std::collections::HashMap;

pub struct Tensor<'a> {
    pub shape: Vec<usize>,
    pub data: &'a [u8],
}

/// All `*.safetensors` files of a model folder (big models are split into several files).
pub struct SafeTensors {
    maps: Vec<Vec<u8>>,
    // name -> (file index, dtype, shape, absolute start, absolute end)
    header: HashMap<String, (usize, String, Vec<usize>, usize, usize)>,
}

impl SafeTensors {
    pub fn open_dir(dir: &str) -> SafeTensors {
        let mut files: Vec<_> = std::fs::read_dir(dir).unwrap_or_else(|e| panic!("read {dir}: {e}"))
            .map(|e| e.unwrap().path()).filter(|p| p.extension().is_some_and(|x| x == "safetensors")).collect();
        files.sort();
        assert!(!files.is_empty(), "no .safetensors files in {dir}");
        let mut maps = Vec::new();
        let mut header = HashMap::new();
        for (fi, path) in files.iter().enumerate() {
            let map = std::fs::read(path).unwrap_or_else(|e| panic!("read {}: {e}", path.display()));
            let n = u64::from_le_bytes(map[..8].try_into().unwrap()) as usize;
            let json = Json::parse(std::str::from_utf8(&map[8..8 + n]).unwrap()).expect("safetensors header");
            for (name, v) in json.as_object().unwrap() {
                if name == "__metadata__" { continue; }
                let dtype = v.get("dtype").as_str().unwrap().to_string();
                let shape = v.get("shape").as_array().unwrap().iter().map(|d| d.as_u64().unwrap() as usize).collect();
                let off = v.get("data_offsets").as_array().unwrap();
                let (s, e) = (off[0].as_u64().unwrap() as usize, off[1].as_u64().unwrap() as usize);
                header.insert(name.clone(), (fi, dtype, shape, 8 + n + s, 8 + n + e));
            }
            maps.push(map);
        }
        SafeTensors { maps, header }
    }

    pub fn has(&self, name: &str) -> bool { self.header.contains_key(name) }

    /// A BF16 tensor (the format of the original model releases).
    pub fn bf16(&self, name: &str) -> Tensor<'_> {
        let (fi, dtype, shape, s, e) = self.header.get(name).unwrap_or_else(|| panic!("missing tensor {name}"));
        assert_eq!(dtype, "BF16", "{name}: expected BF16, got {dtype}");
        Tensor { shape: shape.clone(), data: &self.maps[*fi][*s..*e] }
    }

    /// Small tensors (norms, gates, conv filters) copied out as f32, whether stored as BF16 or F32.
    pub fn f32_vec(&self, name: &str) -> Vec<f32> {
        let (fi, dtype, _, s, e) = self.header.get(name).unwrap_or_else(|| panic!("missing tensor {name}"));
        let d = &self.maps[*fi][*s..*e];
        match dtype.as_str() {
            "BF16" => d.chunks_exact(2).map(|b| bf16(u16::from_le_bytes([b[0], b[1]]))).collect(),
            "F32" => d.chunks_exact(4).map(|b| f32::from_le_bytes([b[0], b[1], b[2], b[3]])).collect(),
            other => panic!("{name}: unsupported dtype {other}"),
        }
    }
}

#[inline(always)]
pub fn bf16(h: u16) -> f32 { f32::from_bits((h as u32) << 16) }
