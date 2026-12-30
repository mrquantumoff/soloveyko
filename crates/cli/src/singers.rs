//! Marking who sings each line, the same for the command line and the MCP server.

use std::collections::HashMap;
use std::fs;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, Ordering};

use anyhow::{Context, Result, bail, ensure};
use serde::{Deserialize, Serialize};
use soloveyko_core::batch::{atomic_write_text, base_name};
use soloveyko_core::lyrics::ops::{self, SINGERS};
use soloveyko_core::lyrics::plain::line_to_text;
use soloveyko_core::lyrics::ttml::serialize_ttml;
use soloveyko_core::lyrics::{LyricsDoc, parse_lyrics};
use soloveyko_core::models;
use soloveyko_core::pipeline::{Pipeline, Request, Stage, Stems};
use soloveyko_core::singers;
use soloveyko_core::system::SystemInfo;

use crate::words::same_file;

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
    /// As in the output, which numbers its lines anew.
    pub line_id: String,
    pub agent: &'static str,
    pub text: String,
}

fn is_ttml(path: &Path) -> bool {
    path.extension().is_some_and(|e| e.eq_ignore_ascii_case("ttml") || e.eq_ignore_ascii_case("xml"))
}

fn labelled(doc: &LyricsDoc, labels: Vec<(String, usize)>) -> Vec<LabelledLine> {
    let lines = ops::all_lines(doc).into_iter().filter(|l| !ops::is_empty_line(l));
    let written: HashMap<&str, _> = lines.zip(1..).map(|(line, number)| (line.id.as_str(), (number, line))).collect();
    let line = |(id, singer): (String, usize)| written.get(id.as_str()).map(|(n, line)| LabelledLine { line_id: format!("L{n}"), agent: SINGERS[singer], text: line_to_text(line) });
    labels.into_iter().filter_map(line).collect()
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
        for model in [Some(singers::MODEL), separator.as_deref()].into_iter().flatten().filter_map(models::get) {
            if let Some(missing) = model.missing() {
                bail!("{missing}. Download it with `soloveyko models download {}`", model.id);
            }
        }
        let stems = Stems { vocals: self.vocals, adlibs: None };
        let req = Request { audio: self.audio, aligners: Vec::new(), separator, stems };
        let labels = singers::label(pipeline, &req, &doc, cancel, progress);
        let notices = pipeline.take_notices();
        let labels = labels?;
        ops::label_singers(&mut doc, &labels);
        ensure!(!cancel.load(Ordering::Relaxed), "cancelled");
        if same_file(&output, &self.lyrics_path) {
            let now = fs::read_to_string(&output).unwrap_or_default();
            ensure!(now == text, "{} changed while its singers were being told apart, so it was left as it is. Label it again", base_name(&output));
        } else if self.output_path.is_none() {
            ensure!(!output.exists(), "{} was made meanwhile, so it was left as it is", output.display());
        }
        atomic_write_text(&output, &serialize_ttml(&doc))?;
        let lines = labelled(&doc, labels);
        Ok(Labelled { audio: req.audio, lyrics_path: self.lyrics_path, output, separator_id: req.separator, notices, lines })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn lines_have_the_ids_of_the_file_that_was_written() {
        let ttml = r#"<tt xmlns="http://www.w3.org/ns/ttml" xmlns:itunes="http://music.apple.com/lyric-ttml-internal"><body><div><p begin="1" end="2" itunes:key="L5">one</p><p begin="3" end="4" itunes:key="L6">two</p></div></body></tt>"#;
        let (mut doc, _) = parse_lyrics(ttml, "en", None).unwrap();
        let ids: Vec<_> = ops::all_lines(&doc).iter().map(|l| l.id.clone()).collect();
        assert_eq!(ids, ["L5", "L6"]);
        let labels: Vec<_> = ids.into_iter().zip([0, 1]).collect();
        ops::label_singers(&mut doc, &labels);
        let (written, _) = parse_lyrics(&serialize_ttml(&doc), "en", None).unwrap();
        let lines = labelled(&doc, labels);
        assert_eq!(lines.len(), 2);
        for line in lines {
            let there = ops::find_line(&written, &line.line_id).unwrap();
            assert_eq!((line_to_text(there), there.agent.as_str()), (line.text, line.agent));
        }
    }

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
