//! Reads what a GGUF file says about itself, without its weights.

use std::collections::HashMap;
use std::io::Read;

use anyhow::{Result, bail, ensure};

#[derive(Debug, Clone, PartialEq)]
pub enum Value {
    Text(String),
    Bool(bool),
    /// Numbers and lists, which nothing here needs.
    Other,
}

/// The entries before the vocabulary. That is long, always comes later, and says nothing about what the model is.
pub fn read(file: &mut impl Read) -> Result<HashMap<String, Value>> {
    let mut magic = [0; 4];
    file.read_exact(&mut magic)?;
    ensure!(&magic == b"GGUF", "it isn't a GGUF file");
    let version = u32::from_le_bytes(bytes(file)?);
    ensure!((2..=3).contains(&version), "it is a GGUF file of version {version}, which isn't known");
    let _tensors = u64::from_le_bytes(bytes(file)?);
    let entries = u64::from_le_bytes(bytes(file)?);
    let mut out = HashMap::new();
    for _ in 0..entries.min(1000) {
        let key = text(file)?;
        if key.starts_with("tokenizer.") {
            break;
        }
        let kind = u32::from_le_bytes(bytes(file)?);
        out.insert(key, value(file, kind)?);
    }
    Ok(out)
}

fn bytes<const N: usize>(file: &mut impl Read) -> Result<[u8; N]> {
    let mut out = [0; N];
    file.read_exact(&mut out)?;
    Ok(out)
}

fn text(file: &mut impl Read) -> Result<String> {
    let length = u64::from_le_bytes(bytes(file)?);
    ensure!(length <= 1 << 20, "it has a text of {length} bytes in its header");
    let mut out = vec![0; length as usize];
    file.read_exact(&mut out)?;
    Ok(String::from_utf8_lossy(&out).into_owned())
}

fn value(file: &mut impl Read, kind: u32) -> Result<Value> {
    match kind {
        0 | 1 => drop(bytes::<1>(file)?),
        2 | 3 => drop(bytes::<2>(file)?),
        4..=6 => drop(bytes::<4>(file)?),
        7 => return Ok(Value::Bool(bytes::<1>(file)? != [0])),
        8 => return Ok(Value::Text(text(file)?)),
        9 => {
            let kind = u32::from_le_bytes(bytes(file)?);
            let length = u64::from_le_bytes(bytes(file)?);
            ensure!(kind != 9 && length <= 1 << 20, "it has a list its header can't have");
            for _ in 0..length {
                value(file, kind)?;
            }
        }
        10..=12 => drop(bytes::<8>(file)?),
        _ => bail!("its header has an entry of an unknown kind ({kind})"),
    }
    Ok(Value::Other)
}

#[cfg(test)]
pub(crate) mod tests {
    use super::*;

    /// A file with these entries and no weights.
    pub(crate) fn file(entries: &[(&str, Value)]) -> Vec<u8> {
        let mut out = b"GGUF".to_vec();
        out.extend(3u32.to_le_bytes());
        out.extend(0u64.to_le_bytes());
        out.extend((entries.len() as u64).to_le_bytes());
        let text = |out: &mut Vec<u8>, s: &str| {
            out.extend((s.len() as u64).to_le_bytes());
            out.extend(s.as_bytes());
        };
        for (key, value) in entries {
            text(&mut out, key);
            match value {
                Value::Text(t) => {
                    out.extend(8u32.to_le_bytes());
                    text(&mut out, t);
                }
                Value::Bool(b) => {
                    out.extend(7u32.to_le_bytes());
                    out.push(*b as u8);
                }
                // A list of two 32-bit numbers.
                Value::Other => {
                    out.extend(9u32.to_le_bytes());
                    out.extend(4u32.to_le_bytes());
                    out.extend(2u64.to_le_bytes());
                    out.extend([0; 8]);
                }
            }
        }
        out
    }

    #[test]
    fn reads_the_entries_before_the_vocabulary() {
        let entries = [("general.architecture", Value::Text("clip".into())), ("sizes", Value::Other), ("clip.has_audio_encoder", Value::Bool(true)), ("tokenizer.ggml.model", Value::Text("gpt2".into()))];
        let read = read(&mut &file(&entries)[..]).unwrap();
        assert_eq!(read.len(), 3);
        assert_eq!(read["general.architecture"], Value::Text("clip".into()));
        assert_eq!(read["clip.has_audio_encoder"], Value::Bool(true));
    }

    #[test]
    fn turns_down_other_files() {
        assert!(read(&mut &b"PK\x03\x04 not a model"[..]).is_err());
        let mut cut = file(&[("general.name", Value::Text("model".into()))]);
        cut.pop();
        assert!(read(&mut &cut[..]).is_err());
        cut[24..32].copy_from_slice(&u64::MAX.to_le_bytes());
        assert!(read(&mut &cut[..]).is_err());
    }
}
