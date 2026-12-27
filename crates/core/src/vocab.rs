//! The characters a CTC model writes, from whichever file it ships them in.

use std::collections::HashMap;
use std::path::Path;

use anyhow::{Context, Result, bail, ensure};
use serde::Deserialize;

use crate::spm;

/// Vocabulary files we can read, in the order they're preferred.
pub const FILES: &[&str] = &["vocab.json", "tokenizer.model", "vocab.txt", "tokens.txt", "tokenizer.json"];

/// Every output class's text by id, with word boundaries as spaces.
pub fn load(dir: &Path) -> Result<Vec<String>> {
    let file = FILES.iter().find(|f| dir.join(f).exists()).with_context(|| format!("no vocabulary in {}", dir.display()))?;
    parse(file, &std::fs::read(dir.join(file))?)
}

pub fn parse(file: &str, bytes: &[u8]) -> Result<Vec<String>> {
    if file.ends_with(".model") {
        return spm::pieces(bytes);
    }
    let text = std::str::from_utf8(bytes).with_context(|| format!("{file} isn't text"))?;
    let entries: Vec<(String, usize)> = if file == "tokenizer.json" {
        tokenizer(text)?
    } else if file.ends_with(".json") {
        let map: HashMap<String, usize> =
            serde_json::from_str(text).with_context(|| format!("{file} isn't a list of characters (models with one vocabulary per language aren't supported)"))?;
        map.into_iter().collect()
    } else {
        // One piece per line, with its id after a space in most exports.
        let lines = text.lines().enumerate().filter(|(_, l)| !l.is_empty());
        lines
            .map(|(i, l)| match l.rsplit_once(' ').and_then(|(piece, id)| Some((piece, id.parse().ok()?))) {
                Some((piece, id)) => (piece.to_string(), id),
                None => (l.to_string(), i),
            })
            .collect()
    };
    let size = entries.iter().map(|(_, id)| id.saturating_add(1)).max().unwrap_or(0);
    // Ids are dense; a few gaps are fine, but a stray huge one must not allocate gigabytes.
    ensure!(size <= entries.len() * 2 + 100, "{file} has ids up to {size} for {} pieces", entries.len());
    let mut pieces = vec![String::new(); size];
    for (piece, id) in entries {
        pieces[id] = if piece == "|" { " ".into() } else { piece.replace('\u{2581}', " ") };
    }
    Ok(pieces)
}

/// The pieces in Hugging Face's description of a whole tokenizer.
fn tokenizer(text: &str) -> Result<Vec<(String, usize)>> {
    #[derive(Deserialize)]
    struct Tokenizer {
        model: Model,
        #[serde(default)]
        added_tokens: Vec<Added>,
    }
    #[derive(Deserialize)]
    struct Model {
        vocab: Vocab,
    }
    #[derive(Deserialize)]
    #[serde(untagged)]
    enum Vocab {
        Ids(HashMap<String, usize>),
        /// In order, with how likely each is.
        Scores(Vec<(String, f64)>),
    }
    #[derive(Deserialize)]
    struct Added {
        id: usize,
        content: String,
    }
    let Tokenizer { model, added_tokens } = serde_json::from_str(text).context("tokenizer.json has no list of characters")?;
    let mut entries: Vec<_> = match model.vocab {
        Vocab::Ids(map) => map.into_iter().collect(),
        Vocab::Scores(list) => list.into_iter().enumerate().map(|(id, (piece, _))| (piece, id)).collect(),
    };
    entries.extend(added_tokens.into_iter().map(|t| (t.content, t.id)));
    Ok(entries)
}

/// Whether lyrics can be spelled with these pieces, or why not.
pub fn check(pieces: &[String]) -> Result<()> {
    let written: Vec<&str> = pieces.iter().map(|p| p.trim()).filter(|p| !p.is_empty() && !p.starts_with(['<', '['])).collect();
    let single = written.iter().filter(|p| p.chars().count() == 1).count();
    let has = |c: &str| written.contains(&c);
    // Omnilingual's thousands of characters include these too.
    if has("ʃ") && has("ː") && written.len() < 1000 {
        bail!("the model writes phonemes, not letters, so lyrics can't be matched to it");
    }
    ensure!(single >= 10 && single * 10 >= written.len() * 8, "the model writes word pieces, which are too coarse to time words. Only models that write single characters work");
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn reads_every_format_the_same_way() {
        let expected = ["<pad>", " ", "a", "b"].map(String::from).to_vec();
        assert_eq!(parse("vocab.json", br#"{"b": 3, "<pad>": 0, "|": 1, "a": 2}"#).unwrap(), expected);
        assert_eq!(parse("tokens.txt", "<pad> 0\n| 1\na 2\nb 3\n".as_bytes()).unwrap(), expected);
        assert_eq!(parse("vocab.txt", "<pad>\n\u{2581}\na\nb\n".as_bytes()).unwrap(), expected);
        let words = br#"{"added_tokens": [{"id": 0, "content": "<pad>"}], "model": {"type": "WordLevel", "vocab": {"|": 1, "a": 2, "b": 3}}}"#;
        assert_eq!(parse("tokenizer.json", words).unwrap(), expected);
        let scored = r#"{"model": {"vocab": [["<pad>", 0.0], ["▁", -1.5], ["a", -2], ["b", -3]]}}"#;
        assert_eq!(parse("tokenizer.json", scored.as_bytes()).unwrap(), expected);
        assert!(parse("tokens.txt", b"a 18446744073709551615").is_err());
        assert!(parse("vocab.json", br#"{"eng": {"a": 1}}"#).is_err());
        assert!(parse("vocab.json", br#"{"a": 99999999999}"#).is_err());
    }

    #[test]
    fn only_character_vocabularies_can_spell_lyrics() {
        let pieces = |text: &str| text.split(' ').map(String::from).collect::<Vec<_>>();
        assert!(check(&pieces("<pad> a b c d e f g h i j k")).is_ok());
        assert!(check(&pieces("<pad> a b c d e f g h i j k ʃ ː")).unwrap_err().to_string().contains("phonemes"));
        let every_script: Vec<String> = ('a'..='z').chain('\u{4e00}'..'\u{6000}').chain(['ʃ', 'ː']).map(String::from).collect();
        assert!(check(&every_script).is_ok());
        assert!(check(&pieces("a b c d e f g h i j the and ing er you re")).unwrap_err().to_string().contains("word pieces"));
    }
}
