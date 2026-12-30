//! Marking who sings each line, the same for the command line and the MCP server.

use std::fs;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, Ordering};

use anyhow::{Context, Result, ensure};
use serde::{Deserialize, Serialize};
use soloveyko_core::batch::{atomic_write_text, base_name};
use soloveyko_core::lyrics::ops::{self, SINGERS};
use soloveyko_core::lyrics::plain::line_to_text;
use soloveyko_core::lyrics::ttml::serialize_ttml;
use soloveyko_core::lyrics::parse_lyrics;
use soloveyko_core::pipeline::{Pipeline, Request, Stage, Stems};
use soloveyko_core::singers;
use soloveyko_core::system::SystemInfo;

#[derive(Debug, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct Label {
    pub audio: PathBuf,
    pub lyrics_path: PathBuf,
    /// Where the labelled lyrics go [default: the lyrics file, or a .ttml file beside it, as only TTML names singers].
    pub output_path: Option<PathBuf>,
    pub separator_id: Option<String>,
    /// The song's own acapella.
    pub vocals: Option<PathBuf>,
}

#[derive(Debug, Serialize)]
#[serde(rename_all = "camelCase")]
pub struct Labelled {
    pub audio: PathBuf,
    pub lyrics_path: PathBuf,
    pub output: PathBuf,
    /// None when the song's own acapella was heard.
    pub separator_id: Option<String>,
    pub notices: Vec<String>,
    /// The lines that were labelled, in the order of the lyrics.
    pub lines: Vec<LabelledLine>,
}

#[derive(Debug, Serialize)]
#[serde(rename_all = "camelCase")]
pub struct LabelledLine {
    pub line_id: String,
    pub agent: &'static str,
    pub text: String,
}

fn is_ttml(path: &Path) -> bool {
    path.extension().is_some_and(|e| e.eq_ignore_ascii_case("ttml") || e.eq_ignore_ascii_case("xml"))
}

impl Label {
    fn output(&self) -> Result<PathBuf> {
        if let Some(path) = &self.output_path {
            ensure!(is_ttml(path), "only TTML says who sings a line, so the output has to end in .ttml");
            return Ok(path.clone());
        }
        if is_ttml(&self.lyrics_path) {
            return Ok(self.lyrics_path.clone());
        }
        let path = self.lyrics_path.with_extension("ttml");
        ensure!(!path.exists(), "{} is already there. Label that file, or name another output", path.display());
        Ok(path)
    }

    pub fn run(self, system: &SystemInfo, pipeline: &mut Pipeline, cancel: &AtomicBool, progress: &mut dyn FnMut(Stage, f32)) -> Result<Labelled> {
        for path in std::iter::once(&self.audio).chain(&self.vocals) {
            ensure!(path.exists(), "audio file does not exist: {}", path.display());
        }
        let output = self.output()?;
        let text = fs::read_to_string(&self.lyrics_path).with_context(|| format!("reading {}", self.lyrics_path.display()))?;
        let (mut doc, _) = parse_lyrics(&text, "", Some(&base_name(&self.lyrics_path)))?;
        let separator = match &self.vocals {
            Some(_) => None,
            None => {
                let chosen = self.separator_id.as_deref();
                let model = singers::separator(chosen, system).with_context(|| format!("'{}' is not a vocal separator", chosen.unwrap_or_default()))?;
                Some(model.id.to_string())
            }
        };
        let stems = Stems { vocals: self.vocals, adlibs: None };
        let req = Request { audio: self.audio, aligners: Vec::new(), separator, stems };
        let labels = singers::label(pipeline, &req, &doc, cancel, progress);
        let notices = pipeline.take_notices();
        let labels = labels?;
        ops::label_singers(&mut doc, &labels);
        ensure!(!cancel.load(Ordering::Relaxed), "cancelled");
        atomic_write_text(&output, &serialize_ttml(&doc))?;
        let text = |id: &str| ops::find_line(&doc, id).map(line_to_text).unwrap_or_default();
        let lines = labels.into_iter().map(|(line_id, singer)| LabelledLine { text: text(&line_id), agent: SINGERS[singer], line_id }).collect();
        Ok(Labelled { audio: req.audio, lyrics_path: self.lyrics_path, output, separator_id: req.separator, notices, lines })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn labels_go_to_ttml_and_replace_nothing_unasked() {
        let dir = std::env::temp_dir().join(format!("soloveyko-singers-{}", std::process::id()));
        fs::create_dir_all(&dir).unwrap();
        let output = |lyrics: &str, output: Option<&str>| {
            Label { audio: "song.mp3".into(), lyrics_path: dir.join(lyrics), output_path: output.map(|o| dir.join(o)), separator_id: None, vocals: None }.output()
        };
        assert_eq!(output("song.TTML", None).unwrap(), dir.join("song.TTML"));
        assert_eq!(output("song.lrc", None).unwrap(), dir.join("song.ttml"));
        assert_eq!(output("song.lrc", Some("new.ttml")).unwrap(), dir.join("new.ttml"));
        assert!(output("song.ttml", Some("song.lrc")).is_err());
        fs::write(dir.join("song.ttml"), "").unwrap();
        assert!(output("song.lrc", None).unwrap_err().to_string().contains("song.ttml"));
        fs::remove_dir_all(dir).unwrap();
    }
}
