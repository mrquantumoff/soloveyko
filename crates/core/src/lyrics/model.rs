use serde::{Deserialize, Serialize};

pub type Seconds = f64;

/// Words with alignment confidence below this threshold are flagged for review: they are more than one time in ten likely to
/// start somewhere else.
pub const LOW_CONFIDENCE: f32 = -3.0;

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct Word {
    pub text: String,
    pub begin: Option<Seconds>,
    pub end: Option<Seconds>,
    pub space_after: bool,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct Line {
    pub id: String,
    pub agent: String,
    pub words: Vec<Word>,
    /// Backing vocals, written as a nested `<span ttm:role="x-bg">`.
    pub background: Vec<Word>,
    /// Explicit line timing, used when the document is line-timed or words are untimed.
    pub begin: Option<Seconds>,
    pub end: Option<Seconds>,
    /// When a line-synced file said the lead begins. Kept once the words have times of their own, so syncing
    /// again still knows it.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub given_begin: Option<Seconds>,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct Section {
    /// Apple `itunes:songPart`, e.g. "Verse", "Chorus".
    pub song_part: Option<String>,
    pub lines: Vec<Line>,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum AgentType {
    Person,
    Group,
    Other,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct Agent {
    pub id: String,
    #[serde(rename = "type")]
    pub kind: AgentType,
    pub name: Option<String>,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum Timing {
    Word,
    Line,
    None,
}

#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct SongInfo {
    pub title: String,
    pub artists: Vec<String>,
    pub album: String,
    pub isrc: String,
}

impl SongInfo {
    pub fn is_empty(&self) -> bool {
        self.title.trim().is_empty()
            && self.album.trim().is_empty()
            && self.isrc.trim().is_empty()
            && self.artists.iter().all(|a| a.trim().is_empty())
    }
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct LyricsDoc {
    pub language: String,
    pub timing: Timing,
    pub agents: Vec<Agent>,
    pub sections: Vec<Section>,
    pub songwriters: Vec<String>,
    pub info: SongInfo,
    /// Raw XML of `<head><metadata>` children not explicitly modeled, preserved on round-trip.
    pub extra_metadata: String,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum Lane {
    Main,
    Bg,
}

impl Lane {
    pub const ALL: [Lane; 2] = [Lane::Main, Lane::Bg];
}

#[derive(Debug, Clone, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct WordRef {
    pub line_id: String,
    pub lane: Lane,
    pub index: usize,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum LyricsFormat {
    Plain,
    Lrc,
    Ttml,
}
