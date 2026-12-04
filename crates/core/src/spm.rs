//! Reads the piece list out of a SentencePiece `.model` protobuf.

use anyhow::{Result, bail};

fn varint(b: &[u8], i: &mut usize) -> Result<u64> {
    let mut v = 0u64;
    for shift in (0..64).step_by(7) {
        let Some(&byte) = b.get(*i) else { bail!("truncated varint") };
        *i += 1;
        v |= ((byte & 0x7f) as u64) << shift;
        if byte & 0x80 == 0 {
            return Ok(v);
        }
    }
    bail!("varint too long")
}

/// Calls `f(field, wire_type, payload)` for each top-level field; payload is the bytes for
/// length-delimited fields and empty otherwise.
fn fields(b: &[u8], mut f: impl FnMut(u64, u64, &[u8]) -> Result<()>) -> Result<()> {
    let mut i = 0;
    while i < b.len() {
        let key = varint(b, &mut i)?;
        let (field, wire) = (key >> 3, key & 7);
        match wire {
            0 => {
                varint(b, &mut i)?;
                f(field, wire, &[])?;
            }
            1 => i += 8,
            5 => i += 4,
            2 => {
                let len = varint(b, &mut i)? as usize;
                if i + len > b.len() {
                    bail!("truncated field");
                }
                f(field, wire, &b[i..i + len])?;
                i += len;
            }
            _ => bail!("unsupported wire type {wire}"),
        }
    }
    Ok(())
}

/// Piece strings in id order (`▁` already turned into a space).
pub fn pieces(model: &[u8]) -> Result<Vec<String>> {
    let mut out = Vec::new();
    fields(model, |field, wire, payload| {
        if field == 1 && wire == 2 {
            let mut piece = String::new();
            fields(payload, |f, w, p| {
                if f == 1 && w == 2 {
                    piece = String::from_utf8_lossy(p).replace('\u{2581}', " ");
                }
                Ok(())
            })?;
            out.push(piece);
        }
        Ok(())
    })?;
    Ok(out)
}
