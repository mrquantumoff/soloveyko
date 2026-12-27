//! Reads the piece list out of a SentencePiece `.model` protobuf.

use anyhow::Result;

use crate::proto::fields;

/// Piece strings in id order (`▁` already turned into a space).
pub fn pieces(model: &[u8]) -> Result<Vec<String>> {
    // ModelProto.pieces = 1; SentencePiece.piece = 1.
    let entries = fields(model)?.into_iter().filter(|f| f.number == 1 && f.wire == 2);
    entries.map(|f| Ok(fields(f.value)?.iter().find(|p| p.number == 1).map_or(String::new(), |p| p.text().replace('\u{2581}', " ")))).collect()
}
