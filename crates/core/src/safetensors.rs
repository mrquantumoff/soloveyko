//! Where each tensor of a `.safetensors` checkpoint sits, without loading any weights.

use std::collections::HashMap;
use std::io::Read;
use std::path::Path;

use anyhow::{Context, Result, ensure};
use serde::Deserialize;

/// A header bigger than this isn't one (the largest real ones are a few MB).
const MAX_HEADER: u64 = 100 << 20;

#[derive(Debug, Clone)]
pub struct Tensor {
    pub dtype: String,
    pub shape: Vec<usize>,
    pub file: String,
    pub offset: u64,
    pub bytes: u64,
}

/// The tensors in `files` of `dir`, by name.
pub fn tensors(dir: &Path, files: &[&str]) -> Result<HashMap<String, Tensor>> {
    let mut out = HashMap::new();
    for file in files {
        let mut f = std::fs::File::open(dir.join(file)).with_context(|| format!("opening {file}"))?;
        out.extend(read(file, &mut f)?);
    }
    Ok(out)
}

/// The tensors in a checkpoint called `file`, from its first bytes.
pub fn read(file: &str, from: &mut impl Read) -> Result<Vec<(String, Tensor)>> {
    let mut len = [0u8; 8];
    from.read_exact(&mut len)?;
    let len = u64::from_le_bytes(len);
    ensure!(len <= MAX_HEADER, "{file} is not a safetensors file");
    let mut json = vec![0u8; len as usize];
    from.read_exact(&mut json).with_context(|| format!("{file} is cut short"))?;
    parse(file, &json, 8 + len)
}

fn parse(file: &str, header: &[u8], data: u64) -> Result<Vec<(String, Tensor)>> {
    #[derive(Deserialize)]
    struct Entry {
        dtype: String,
        shape: Vec<usize>,
        data_offsets: (u64, u64),
    }
    let mut header: HashMap<String, serde_json::Value> = serde_json::from_slice(header).with_context(|| format!("{file} has no safetensors header"))?;
    header.remove("__metadata__");
    header
        .into_iter()
        .map(|(name, v)| {
            let Entry { dtype, shape, data_offsets: (start, end) } = serde_json::from_value(v)?;
            let bytes = end.checked_sub(start).with_context(|| format!("{name} has a broken offset"))?;
            Ok((name, Tensor { dtype, shape, file: file.into(), offset: data + start, bytes }))
        })
        .collect()
}
