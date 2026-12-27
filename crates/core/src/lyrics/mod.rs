pub mod lrc;
pub mod model;
pub mod ops;
pub mod patch;
pub mod plain;
pub mod punctuation;
pub mod ttml;

use std::path::Path;
use std::sync::OnceLock;

use anyhow::Result;
use regex::Regex;

pub use model::{
    Agent, AgentType, LOW_CONFIDENCE, Lane, Line, LyricsDoc, LyricsFormat, Seconds, Section, SongInfo, Timing, Word, WordRef,
};

const BYTE_ORDER_MARK: char = '\u{feff}';

fn re_lrc_sniff() -> &'static Regex {
    static RE: OnceLock<Regex> = OnceLock::new();
    RE.get_or_init(|| Regex::new(r"(?m)^\s*\[\d+:\d+(?:[.:]\d+)?\]").unwrap())
}

pub fn detect_format(text: &str, file_name: Option<&str>) -> LyricsFormat {
    let ext = file_name
        .and_then(|n| Path::new(n).extension())
        .and_then(|e| e.to_str())
        .map(str::to_ascii_lowercase);
    let trimmed = text.trim_start();
    match ext.as_deref() {
        Some("ttml" | "xml") => LyricsFormat::Ttml,
        Some("lrc") => LyricsFormat::Lrc,
        Some(_) => LyricsFormat::Plain,
        None => {
            if trimmed.starts_with("<tt") || trimmed.starts_with("<?xml") {
                LyricsFormat::Ttml
            } else if re_lrc_sniff().is_match(text) {
                LyricsFormat::Lrc
            } else {
                LyricsFormat::Plain
            }
        }
    }
}

/// Picks the parser from the file extension when known, otherwise sniffs the text.
pub fn parse_lyrics(text: &str, language: &str, file_name: Option<&str>) -> Result<(LyricsDoc, LyricsFormat)> {
    let text = text.strip_prefix(BYTE_ORDER_MARK).unwrap_or(text);
    let format = detect_format(text, file_name);
    let mut doc = match format {
        LyricsFormat::Ttml => ttml::parse_ttml(text)?,
        LyricsFormat::Lrc => lrc::parse_lrc(text, language),
        LyricsFormat::Plain => plain::parse_plain_lyrics(text, language),
    };
    if doc.language.is_empty() && !language.is_empty() {
        doc.language = language.to_string();
    }
    // Files may name two lines the same, or only some of them, and edits go by name.
    ops::dedupe_line_ids(&mut doc);
    Ok((doc, format))
}

#[cfg(test)]
mod tests;
