//! What an ONNX model takes and returns, read without its weights, so a model of many gigabytes on a server
//! can be judged before it is downloaded.

use std::collections::BTreeSet;
use std::io::{Read, Seek, SeekFrom};

use anyhow::{Result, bail, ensure};

use crate::proto::fields;

#[derive(Debug, Clone, PartialEq)]
pub struct Port {
    pub name: String,
    /// None where any size goes.
    pub dims: Vec<Option<usize>>,
    /// It holds 32-bit floats.
    pub floats: bool,
}

impl Port {
    pub fn shape(&self) -> String {
        format!("[{}]", self.dims.iter().map(|d| d.map_or("?".into(), |d| d.to_string())).collect::<Vec<_>>().join(", "))
    }
}

#[derive(Debug, Default)]
pub struct Header {
    pub inputs: Vec<Port>,
    pub outputs: Vec<Port>,
    /// Files the weights are in, relative to the model.
    pub weight_files: BTreeSet<String>,
}

/// Bytes of a tensor read to find its name and where its data is. Embedded data comes after both.
const TENSOR_HEAD: u64 = 1024;
/// Descriptions of inputs and outputs are tiny; a longer one isn't one.
const MAX_PORT: u64 = 1 << 20;

pub fn read(r: &mut (impl Read + Seek)) -> Result<Header> {
    let end = r.seek(SeekFrom::End(0))?;
    r.seek(SeekFrom::Start(0))?;
    let mut header = Header::default();
    let mut initializers = BTreeSet::new();
    // ModelProto.graph = 7.
    walk(r, end, &mut |r, field, len| {
        if field != 7 {
            return skip(r, len);
        }
        let end = r.stream_position()? + len;
        // GraphProto: initializer = 5, input = 11, output = 12.
        walk(r, end, &mut |r, field, len| match field {
            5 => {
                let head = take(r, len.min(TENSOR_HEAD))?;
                skip(r, len - head.len() as u64)?;
                let tensor = tensor(&head);
                initializers.insert(tensor.name);
                header.weight_files.extend(tensor.file);
                Ok(())
            }
            11 | 12 => {
                ensure!(len <= MAX_PORT, "not an ONNX model");
                let port = port(&take(r, len)?)?;
                if field == 11 { header.inputs.push(port) } else { header.outputs.push(port) }
                Ok(())
            }
            _ => skip(r, len),
        })
    })?;
    // Old exports list their weights as inputs too.
    header.inputs.retain(|p| !initializers.contains(&p.name));
    ensure!(!header.inputs.is_empty() && !header.outputs.is_empty(), "not an ONNX model");
    Ok(header)
}

/// Bytes before the end of a model that its inputs and outputs are looked for in.
const ENDS: u64 = 2 << 20;

/// Like [`read`], but without passing every weight, which takes a request each on a server. The inputs and
/// outputs come after the weights, so they are found from the end. None when that isn't enough, as in small
/// models, ones with much else at the end, and ones that list their weights as inputs.
pub fn read_ends(r: &mut (impl Read + Seek)) -> Result<Option<Header>> {
    let end = r.seek(SeekFrom::End(0))?;
    r.seek(SeekFrom::Start(0))?;
    let mut graph = None;
    walk(r, end, &mut |r, field, len| {
        if field == 7 {
            graph = Some((r.stream_position()?, len));
        }
        skip(r, len)
    })?;
    let Some((start, len)) = graph.filter(|&(_, len)| len > ENDS) else { return Ok(None) };
    r.seek(SeekFrom::Start(start + len - ENDS))?;
    let tail = take(r, ENDS)?;
    // Whatever comes before the first input is weights, so the first place that reads as nothing but
    // descriptions up to the end is it.
    let first_input = (11 << 3) | 2;
    Ok((0..tail.len()).filter(|&at| tail[at] == first_input).find_map(|at| ends(&tail[at..])).filter(|h| h.inputs.len() <= 4))
}

fn ends(buf: &[u8]) -> Option<Header> {
    let mut header = Header::default();
    let mut pos = 0;
    while pos < buf.len() {
        let key = crate::proto::varint(buf, &mut pos).ok()?;
        let len = usize::try_from(crate::proto::varint(buf, &mut pos).ok()?).ok()?;
        let value = buf.get(pos..pos.checked_add(len)?)?;
        pos += len;
        // Inputs, outputs, shapes in between, quantization notes and metadata.
        match key {
            90 | 98 => {
                let port = port(value).ok().filter(|p| !p.name.is_empty())?;
                if key == 90 { header.inputs.push(port) } else { header.outputs.push(port) }
            }
            106 | 114 | 130 => {}
            _ => return None,
        }
    }
    (!header.inputs.is_empty() && !header.outputs.is_empty()).then_some(header)
}

fn take(r: &mut impl Read, len: u64) -> Result<Vec<u8>> {
    let mut buf = vec![0u8; len as usize];
    r.read_exact(&mut buf)?;
    Ok(buf)
}

fn skip(r: &mut impl Seek, len: u64) -> Result<()> {
    r.seek_relative(i64::try_from(len)?)?;
    Ok(())
}

fn varint(r: &mut impl Read) -> Result<u64> {
    let mut v = 0u64;
    for shift in (0..64).step_by(7) {
        let mut b = [0u8];
        r.read_exact(&mut b)?;
        v |= u64::from(b[0] & 0x7f) << shift;
        if b[0] & 0x80 == 0 {
            return Ok(v);
        }
    }
    bail!("not an ONNX model")
}

/// Calls `f(field, length)` at every length-delimited field up to `end`; `f` must consume it.
fn walk<R: Read + Seek>(r: &mut R, end: u64, f: &mut dyn FnMut(&mut R, u64, u64) -> Result<()>) -> Result<()> {
    while r.stream_position()? < end {
        let key = varint(r)?;
        match key & 7 {
            0 => drop(varint(r)?),
            1 => skip(r, 8)?,
            2 => {
                let len = varint(r)?;
                ensure!(r.stream_position()?.checked_add(len).is_some_and(|to| to <= end), "not an ONNX model, or cut short");
                f(r, key >> 3, len)?;
            }
            5 => skip(r, 4)?,
            _ => bail!("not an ONNX model"),
        }
    }
    Ok(())
}

struct TensorHead {
    name: String,
    file: Option<String>,
}

/// Reads as many whole fields as `head` holds: TensorProto.name = 8, external_data = 13 {key = 1, value = 2}.
fn tensor(head: &[u8]) -> TensorHead {
    let mut out = TensorHead { name: String::new(), file: None };
    let mut pos = 0;
    while let Ok(key) = crate::proto::varint(head, &mut pos) {
        let len = match key & 7 {
            0 => {
                if crate::proto::varint(head, &mut pos).is_err() {
                    break;
                }
                continue;
            }
            1 => 8,
            5 => 4,
            _ => match crate::proto::varint(head, &mut pos) {
                Ok(len) => len as usize,
                Err(_) => break,
            },
        };
        let Some(value) = pos.checked_add(len).and_then(|end| head.get(pos..end)) else { break };
        pos += len;
        match key >> 3 {
            8 => out.name = String::from_utf8_lossy(value).into_owned(),
            13 => {
                let entry = fields(value).unwrap_or_default();
                let text = |n| entry.iter().find(|f| f.number == n).map(|f| f.text());
                if text(1).as_deref() == Some("location") {
                    out.file = text(2);
                }
            }
            _ => {}
        }
    }
    out
}

/// ValueInfoProto: name = 1, type = 2; TypeProto.tensor_type = 1; its elem_type = 1 (FLOAT is 1), shape = 2, dim = 1, dim_value = 1.
fn port(buf: &[u8]) -> Result<Port> {
    let mut port = Port { name: String::new(), dims: Vec::new(), floats: false };
    for f in fields(buf)? {
        match f.number {
            1 => port.name = f.text(),
            2 => {
                for tensor in fields(f.value)?.iter().filter(|f| f.number == 1) {
                    let tensor = fields(tensor.value)?;
                    port.floats = tensor.iter().any(|f| f.number == 1 && f.value == [1]);
                    for shape in tensor.iter().filter(|f| f.number == 2 && f.wire == 2) {
                        for dim in fields(shape.value)?.iter().filter(|f| f.number == 1) {
                            let size = fields(dim.value)?.iter().find(|f| f.number == 1).and_then(|f| f.int().ok());
                            port.dims.push(size.filter(|&s| s > 0).map(|s| s as usize));
                        }
                    }
                }
            }
            _ => {}
        }
    }
    Ok(port)
}

#[cfg(test)]
mod tests {
    use std::collections::HashMap;
    use std::io::Cursor;

    use super::*;
    use crate::onnx_graph::{Attr, Graph};
    use crate::safetensors::Tensor;

    #[test]
    fn finds_inputs_outputs_and_weight_files() {
        let tensor = Tensor { dtype: "F32".into(), shape: vec![4, 4], file: "model.safetensors".into(), offset: 100, bytes: 64 };
        let mut g = Graph::new(HashMap::from([("w".to_string(), tensor)]));
        let w = g.weight("w").unwrap();
        let big = g.ints(&[2000], &[7; 2000]);
        let y = g.op("MatMul", &["audio", &w], &[Attr::Int("x", 1)]);
        let y = g.op("Gather", &[&y, &big], &[]);
        let model = g.finish(("audio", &[1, 4]), &[(("logits", &[1, 9, 4]), &y)]);
        let header = read(&mut Cursor::new(&model)).unwrap();
        assert_eq!(header.inputs, [Port { name: "audio".into(), dims: vec![Some(1), Some(4)], floats: true }]);
        assert_eq!(header.outputs, [Port { name: "logits".into(), dims: vec![Some(1), Some(9), Some(4)], floats: true }]);
        assert_eq!(header.weight_files, BTreeSet::from(["model.safetensors".to_string()]));
        assert!(read_ends(&mut Cursor::new(&model)).unwrap().is_none(), "small models are read whole");
        assert!(read(&mut Cursor::new(&model[..model.len() - 3])).is_err(), "cut short");
        assert!(read(&mut Cursor::new(b"<html>Not found</html>")).is_err());
    }

    #[test]
    fn finds_inputs_and_outputs_behind_big_weights() {
        let mut g = Graph::new(HashMap::new());
        // Bytes that look like the start of an input all the way.
        let big = g.ints(&[400_000], &[0x5a5a_5a5a_5a5a_5a5a; 400_000]);
        let y = g.op("Gather", &["audio", &big], &[]);
        let model = g.finish(("audio", &[1, 4]), &[(("logits", &[1, 9, 4]), &y)]);
        let (ends, whole) = (read_ends(&mut Cursor::new(&model)).unwrap().unwrap(), read(&mut Cursor::new(&model)).unwrap());
        assert_eq!((ends.inputs, ends.outputs), (whole.inputs, whole.outputs));
    }
}
