//! Just enough of the protobuf wire format to read and write ONNX graphs and SentencePiece models.

use anyhow::{Context, Result, bail};

/// One field: its number, wire type and the encoded value (without the key).
pub struct Field<'a> {
    pub number: u64,
    pub wire: u64,
    pub value: &'a [u8],
}

impl Field<'_> {
    /// The value of a varint field.
    pub fn int(&self) -> Result<u64> {
        varint(self.value, &mut 0)
    }

    pub fn text(&self) -> String {
        String::from_utf8_lossy(self.value).into_owned()
    }
}

pub fn varint(buf: &[u8], pos: &mut usize) -> Result<u64> {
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

pub fn fields(buf: &[u8]) -> Result<Vec<Field<'_>>> {
    let mut out = Vec::new();
    let mut pos = 0;
    while pos < buf.len() {
        let key = varint(buf, &mut pos)?;
        let mut start = pos;
        let len = match key & 7 {
            0 => {
                varint(buf, &mut pos)?;
                pos - start
            }
            1 => 8,
            2 => {
                let len = varint(buf, &mut pos)? as usize;
                start = pos;
                len
            }
            5 => 4,
            w => bail!("unsupported wire type {w}"),
        };
        pos = start.checked_add(len).context("truncated field")?;
        out.push(Field { number: key >> 3, wire: key & 7, value: buf.get(start..pos).context("truncated field")? });
    }
    Ok(out)
}

pub fn put_varint(out: &mut Vec<u8>, mut v: u64) {
    while v >= 0x80 {
        out.push((v as u8) | 0x80);
        v >>= 7;
    }
    out.push(v as u8);
}

/// Appends a field whose value is already encoded; length-delimited ones (wire type 2) get their length.
pub fn put(out: &mut Vec<u8>, number: u64, wire: u64, value: &[u8]) {
    put_varint(out, number << 3 | wire);
    if wire == 2 {
        put_varint(out, value.len() as u64);
    }
    out.extend_from_slice(value);
}

pub fn put_int(out: &mut Vec<u8>, number: u64, v: i64) {
    put_varint(out, number << 3);
    put_varint(out, v as u64);
}

pub fn put_text(out: &mut Vec<u8>, number: u64, text: &str) {
    put(out, number, 2, text.as_bytes());
}
