//! Copies an ONNX model's small external tensors into the graph itself.
//!
//! Some exporters move every initializer, even a handful of shape numbers, into the external weights
//! file. ONNX Runtime can't shape-infer nodes such as `Split` from external tensors and refuses the
//! model, so we rewrite the graph once with the small ones inline and the big weights left where they are.

use std::path::{Path, PathBuf};

use anyhow::{Context, Result, bail};

/// Tensors up to this size move into the graph.
const INLINE_BYTES: u64 = 4096;

/// Writes `<model>.inline.onnx` beside `model` (once) and returns its path.
pub fn prepare(model: &Path) -> Result<PathBuf> {
    let out = model.with_extension("inline.onnx");
    if !out.exists() {
        let dir = model.parent().context("model has no folder")?;
        let bytes = inline(&std::fs::read(model)?, dir)?;
        let tmp = out.with_extension("tmp");
        std::fs::write(&tmp, bytes)?;
        std::fs::rename(&tmp, &out)?;
    }
    Ok(out)
}

/// One protobuf field: its number, wire type and the encoded value (without the key).
struct Field<'a> {
    number: u64,
    wire: u64,
    value: &'a [u8],
}

fn varint(buf: &[u8], pos: &mut usize) -> Result<u64> {
    let mut v = 0u64;
    for shift in (0..64).step_by(7) {
        let b = *buf.get(*pos).context("truncated varint")?;
        *pos += 1;
        v |= u64::from(b & 0x7f) << shift;
        if b & 0x80 == 0 {
            return Ok(v);
        }
    }
    bail!("varint too long")
}

fn fields(buf: &[u8]) -> Result<Vec<Field<'_>>> {
    let mut out = Vec::new();
    let mut pos = 0;
    while pos < buf.len() {
        let key = varint(buf, &mut pos)?;
        let start = pos;
        let len = match key & 7 {
            0 => {
                varint(buf, &mut pos)?;
                0
            }
            1 => 8,
            2 => varint(buf, &mut pos)? as usize,
            5 => 4,
            w => bail!("unsupported wire type {w}"),
        };
        let value_start = if key & 7 == 2 { pos } else { start };
        pos = if key & 7 == 0 { pos } else { value_start + len };
        out.push(Field { number: key >> 3, wire: key & 7, value: buf.get(value_start..pos).context("truncated field")? });
    }
    Ok(out)
}

fn put_varint(out: &mut Vec<u8>, mut v: u64) {
    while v >= 0x80 {
        out.push((v as u8) | 0x80);
        v >>= 7;
    }
    out.push(v as u8);
}

fn put(out: &mut Vec<u8>, number: u64, wire: u64, value: &[u8]) {
    put_varint(out, number << 3 | wire);
    if wire == 2 {
        put_varint(out, value.len() as u64);
    }
    out.extend_from_slice(value);
}

/// Re-encodes `buf`, replacing the length-delimited fields numbered `number` with `edit`'s result.
fn rewrite(buf: &[u8], number: u64, edit: &mut dyn FnMut(&[u8]) -> Result<Vec<u8>>) -> Result<Vec<u8>> {
    let mut out = Vec::with_capacity(buf.len());
    for f in fields(buf)? {
        if f.number == number && f.wire == 2 {
            put(&mut out, f.number, 2, &edit(f.value)?);
        } else {
            put(&mut out, f.number, f.wire, f.value);
        }
    }
    Ok(out)
}

// ModelProto.graph = 7, GraphProto.initializer = 5; TensorProto.raw_data = 9, external_data = 13,
// data_location = 14 (1 = external); StringStringEntryProto key = 1, value = 2.
fn inline(model: &[u8], dir: &Path) -> Result<Vec<u8>> {
    rewrite(model, 7, &mut |graph| rewrite(graph, 5, &mut |tensor| inline_tensor(tensor, dir)))
}

fn inline_tensor(tensor: &[u8], dir: &Path) -> Result<Vec<u8>> {
    let fs = fields(tensor)?;
    if !fs.iter().any(|f| f.number == 14 && f.value == [1]) {
        return Ok(tensor.to_vec());
    }
    let (mut location, mut offset, mut length) = (None, 0u64, None);
    for entry in fs.iter().filter(|f| f.number == 13) {
        let kv = fields(entry.value)?;
        let text = |n| kv.iter().find(|f| f.number == n).map(|f| String::from_utf8_lossy(f.value).into_owned());
        match (text(1).as_deref(), text(2)) {
            (Some("location"), Some(v)) => location = Some(v),
            (Some("offset"), Some(v)) => offset = v.parse()?,
            (Some("length"), Some(v)) => length = Some(v.parse::<u64>()?),
            _ => {}
        }
    }
    let (Some(location), Some(length)) = (location, length) else { return Ok(tensor.to_vec()) };
    if length > INLINE_BYTES {
        return Ok(tensor.to_vec());
    }
    use std::io::{Read, Seek, SeekFrom};
    let mut file = std::fs::File::open(dir.join(&location)).with_context(|| format!("opening {location}"))?;
    file.seek(SeekFrom::Start(offset))?;
    let mut data = vec![0u8; length as usize];
    file.read_exact(&mut data)?;
    let mut out = Vec::with_capacity(tensor.len() + data.len());
    for f in fs.iter().filter(|f| f.number != 13 && f.number != 14) {
        put(&mut out, f.number, f.wire, f.value);
    }
    put(&mut out, 9, 2, &data);
    Ok(out)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn entry(key: &str, value: &str) -> Vec<u8> {
        let mut e = Vec::new();
        put(&mut e, 1, 2, key.as_bytes());
        put(&mut e, 2, 2, value.as_bytes());
        e
    }

    fn tensor(name: &str, offset: usize, length: usize) -> Vec<u8> {
        let mut t = Vec::new();
        put(&mut t, 1, 0, &[1]); // dims: [1]
        put(&mut t, 8, 2, name.as_bytes());
        for (k, v) in [("location", "w.data".to_string()), ("offset", offset.to_string()), ("length", length.to_string())] {
            put(&mut t, 13, 2, &entry(k, &v));
        }
        put(&mut t, 14, 0, &[1]);
        t
    }

    #[test]
    fn moves_small_external_tensors_into_the_graph() {
        let dir = std::env::temp_dir().join(format!("soloveyko-inline-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let mut data = vec![0u8; 16];
        data.extend_from_slice(&[7, 8, 9, 10]);
        data.extend(std::iter::repeat_n(3u8, 5000));
        std::fs::write(dir.join("w.data"), &data).unwrap();
        let mut graph = Vec::new();
        put(&mut graph, 5, 2, &tensor("small", 16, 4));
        put(&mut graph, 5, 2, &tensor("big", 20, 5000));
        put(&mut graph, 2, 2, b"graph-name");
        let mut model = Vec::new();
        put(&mut model, 1, 0, &[9]); // ir_version
        put(&mut model, 7, 2, &graph);

        let out = inline(&model, &dir).unwrap();
        let graph = fields(&out).unwrap().into_iter().find(|f| f.number == 7).unwrap().value.to_vec();
        let tensors: Vec<Vec<u8>> = fields(&graph).unwrap().into_iter().filter(|f| f.number == 5).map(|f| f.value.to_vec()).collect();
        let small = fields(&tensors[0]).unwrap();
        assert_eq!(small.iter().find(|f| f.number == 9).map(|f| f.value), Some(&[7u8, 8, 9, 10][..]));
        assert!(small.iter().all(|f| f.number != 13 && f.number != 14), "no longer external");
        assert!(fields(&tensors[1]).unwrap().iter().any(|f| f.number == 14), "big tensors stay external");
        assert!(fields(&graph).unwrap().iter().any(|f| f.number == 2 && f.value == b"graph-name"));
        std::fs::remove_dir_all(&dir).ok();
    }
}
