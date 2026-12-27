//! Writing lyrics from a song and checking them against it, the same for the command line and the MCP server.

use std::collections::HashMap;
use std::fs;
use std::path::{Path, PathBuf};
use std::sync::atomic::AtomicBool;

use anyhow::{Context, Result, bail, ensure};
use serde::{Deserialize, Deserializer, Serialize};
use soloveyko_core::batch::{SyncOutputFormat, SyncSource, atomic_write_text, base_name, find_adjacent_lyrics, output_path, render_doc, resolve_models_with};
use soloveyko_core::lyrics::lrc::to_lrc;
use soloveyko_core::lyrics::ops::{self, EditOp};
use soloveyko_core::lyrics::plain::to_plain_text;
use soloveyko_core::lyrics::ttml::serialize_ttml;
use soloveyko_core::lyrics::{self, LyricsDoc, Timing};
use soloveyko_core::pipeline::{Pipeline, Request, Stage, Stems};
use soloveyko_core::sync::{LineText, LineTimes};
use soloveyko_core::system::SystemInfo;
use soloveyko_core::transcribe::{LANGUAGES, Language};
use soloveyko_core::words::{self, Correction};

/// What asking several aligners brings, measured on JamendoLyrics.
pub const SEVERAL_ALIGNERS: &str = "Aligner model, or several separated by commas. Three settle on the median time, which put 89.0% of words within 0.1 s, against 85.9% for Music Lyrics alone. Two don't time words better, but they flagged 80 of 95 badly placed words for review, against 21 of 102 for one. Each one adds to the time a song takes [default: the one recommended for this computer]";

pub const SEVERAL_TRANSCRIBERS: &str = "Transcriber model, or several separated by commas. With two, only corrections that both heard are kept: about a third fewer needless ones (63 against 95 on 727 good lines), and somewhat fewer mistakes found [default: the first downloaded one that knows the language]";

/// The song to listen to, and what to listen with.
#[derive(Debug, Clone, Default, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct Song {
    pub audio: PathBuf,
    /// A code or a name; none to find out.
    pub language: Option<String>,
    pub transcriber_id: Option<String>,
    pub aligner_id: Option<String>,
    #[serde(default, deserialize_with = "nullable")]
    pub separator_id: Option<Option<String>>,
    #[serde(flatten)]
    pub stems: Stems,
}

/// Tells `null` from a field that was left out.
pub fn nullable<'de, D: Deserializer<'de>>(deserializer: D) -> Result<Option<Option<String>>, D::Error> {
    Deserialize::deserialize(deserializer).map(Some)
}

/// The models a run uses.
pub struct Plan {
    pub req: Request,
    pub transcribers: Vec<&'static str>,
}

impl Song {
    fn language(&self) -> Result<Option<Language>> {
        let Some(tag) = &self.language else { return Ok(None) };
        let known = || LANGUAGES.iter().map(|l| format!("{} ({})", l.name, l.code)).collect::<Vec<_>>().join(", ");
        Language::find(tag).map(Some).with_context(|| format!("no transcriber knows the language '{tag}'. They know {}", known()))
    }

    fn plan(&self, system: &SystemInfo, language: Option<Language>) -> Result<Plan> {
        for path in std::iter::once(self.audio.as_path()).chain(self.stems.paths()) {
            ensure!(path.exists(), "audio file does not exist: {}", path.display());
        }
        let transcribers = words::transcribers(self.transcriber_id.as_deref(), language)?.iter().map(|m| m.id).collect();
        let separator = self.separator_id.as_ref().map(|s| s.as_deref().filter(|s| !s.eq_ignore_ascii_case("none")));
        let (aligners, separator) = resolve_models_with(system, self.aligner_id.as_deref(), self.stems.separator(separator), true)?;
        Ok(Plan { req: Request { audio: self.audio.clone(), aligners, separator, stems: self.stems.clone() }, transcribers })
    }
}

/// Where the synced lyrics of a song go when nobody says.
pub fn default_output(audio: &Path, format: SyncOutputFormat) -> PathBuf {
    output_path(audio, None).with_extension(match format {
        SyncOutputFormat::Ttml => "ttml",
        SyncOutputFormat::Lrc | SyncOutputFormat::EnhancedLrc => "lrc",
        SyncOutputFormat::Json => "json",
    })
}

#[derive(Debug, Serialize)]
#[serde(rename_all = "camelCase")]
pub struct Written {
    pub audio: PathBuf,
    pub output: Option<PathBuf>,
    pub format: SyncOutputFormat,
    pub skipped: bool,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub skip_reason: Option<String>,
    /// The code of the language the lyrics are in.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub language: Option<String>,
    pub transcriber_id: &'static str,
    pub aligner_id: String,
    pub separator_id: Option<String>,
    pub notices: Vec<String>,
    pub line_count: usize,
    pub total_words: usize,
    pub timed_words: usize,
    /// Without times.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub lyrics: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub rendered: Option<String>,
}

pub struct Write {
    pub song: Song,
    pub output: Option<PathBuf>,
    pub format: SyncOutputFormat,
    pub overwrite: bool,
}

impl Write {
    pub fn plan(&self, system: &SystemInfo) -> Result<Plan> {
        let plan = self.song.plan(system, self.song.language()?)?;
        ensure!(plan.transcribers.len() == 1, "Lyrics are written by one transcriber. Several only help when checking them");
        Ok(plan)
    }

    pub fn run(&self, plan: &Plan, pipeline: &mut Pipeline, cancel: &AtomicBool, progress: &mut dyn FnMut(Stage, f32)) -> Result<Written> {
        let mut out = Written {
            audio: self.song.audio.clone(),
            output: self.output.clone(),
            format: self.format,
            skipped: false,
            skip_reason: None,
            language: None,
            transcriber_id: plan.transcribers[0],
            aligner_id: plan.req.aligners.join(","),
            separator_id: plan.req.separator.clone(),
            notices: Vec::new(),
            line_count: 0,
            total_words: 0,
            timed_words: 0,
            lyrics: None,
            rendered: None,
        };
        if let Some(path) = self.output.as_ref().filter(|path| !self.overwrite && path.exists()) {
            out.skipped = true;
            out.skip_reason = Some(format!("{} already exists", base_name(path)));
            return Ok(out);
        }
        let doc = words::write(pipeline, &plan.req, plan.transcribers[0], self.song.language()?, cancel, progress);
        out.notices = pipeline.take_notices();
        let doc = doc?;
        let about = ops::inspect_doc(&doc, None);
        (out.line_count, out.total_words, out.timed_words) = (about.line_count, about.total_words, about.timed_words);
        let rendered = render_doc(&doc, self.format)?;
        if let Some(path) = &self.output {
            atomic_write_text(path, &rendered)?;
        }
        out.lyrics = Some(to_plain_text(&doc));
        out.rendered = Some(rendered);
        out.language = Some(doc.language);
        Ok(out)
    }
}

#[derive(Debug, Serialize)]
#[serde(rename_all = "camelCase")]
pub struct Checked {
    pub audio: PathBuf,
    pub lyrics_path: Option<PathBuf>,
    pub language: Option<&'static str>,
    pub transcriber_id: String,
    pub aligner_id: String,
    pub separator_id: Option<String>,
    pub notices: Vec<String>,
    /// In the order to apply them in, which is that of the lyrics.
    pub corrections: Vec<Correction>,
    pub applied: usize,
    /// The file the corrected lyrics went to.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub output: Option<PathBuf>,
    /// The corrected lyrics, when no file took them.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub rendered: Option<String>,
}

pub struct Check {
    song: Song,
    language: Option<Language>,
    path: Option<PathBuf>,
    doc: LyricsDoc,
    /// Leaves out corrections that gain less.
    pub min_gain: f32,
    pub apply: bool,
    /// Where corrected lyrics go, instead of the file they came from.
    pub output: Option<PathBuf>,
}

impl Check {
    /// Reads the lyrics of `song`: `source`, or else the file next to the audio.
    pub fn of(song: Song, source: Option<SyncSource>) -> Result<Check> {
        let named = song.language()?;
        let source = source.or_else(|| find_adjacent_lyrics(&song.audio).map(SyncSource::File));
        let (text, name, path) = match source {
            Some(SyncSource::File(path)) => (fs::read_to_string(&path).with_context(|| format!("reading lyrics {}", path.display()))?, Some(base_name(&path)), Some(path)),
            Some(SyncSource::Inline { text, file_name }) => (text, file_name, None),
            None => bail!("no lyrics were given and no matching lyrics file is next to {}", song.audio.display()),
        };
        let (doc, _) = lyrics::parse_lyrics(&text, "", name.as_deref())?;
        let language = named.or_else(|| words::language_of(&doc));
        Ok(Check { song, language, path, doc, min_gain: 0.0, apply: false, output: None })
    }

    pub fn plan(&self, system: &SystemInfo) -> Result<Plan> {
        self.song.plan(system, self.language)
    }

    #[cfg(test)]
    pub fn doc(&self) -> &LyricsDoc {
        &self.doc
    }

    pub fn run(self, plan: &Plan, pipeline: &mut Pipeline, cancel: &AtomicBool, progress: &mut dyn FnMut(Stage, f32)) -> Result<Checked> {
        let found = words::check(pipeline, &plan.req, &plan.transcribers, self.language, &self.doc, cancel, progress);
        let notices = pipeline.take_notices();
        Ok(Checked { notices, ..self.finish(plan, found?, &|lines| pipeline.align(lines, None, &mut |_| {}))? })
    }

    fn finish(mut self, plan: &Plan, mut corrections: Vec<Correction>, align: Align) -> Result<Checked> {
        corrections.retain(|c| c.gain >= self.min_gain);
        let (mut applied, mut output, mut rendered) = (0, None, None);
        if self.apply {
            let timing = self.doc.timing;
            applied = correct(&mut self.doc, &corrections, align)?;
            // With nothing to change, the file stays as it was written.
            output = self.output.or(self.path.clone().filter(|_| applied > 0));
            if output.is_some() || self.path.is_none() {
                let text = render_for(&self.doc, output.as_deref(), timing)?;
                match &output {
                    Some(path) => atomic_write_text(path, &text)?,
                    None => rendered = Some(text),
                }
            }
        }
        Ok(Checked {
            audio: self.song.audio,
            lyrics_path: self.path,
            language: self.language.map(|l| l.code),
            transcriber_id: plan.transcribers.join(","),
            aligner_id: plan.req.aligners.join(","),
            separator_id: plan.req.separator.clone(),
            notices: Vec::new(),
            corrections,
            applied,
            output,
            rendered,
        })
    }
}

/// Times every line of a song.
type Align<'a> = &'a dyn Fn(&[LineText]) -> Result<Vec<LineTimes>>;

/// Applies `corrections`, and times the lines that came out of it without times when the others have them.
fn correct(doc: &mut LyricsDoc, corrections: &[Correction], align: Align) -> Result<usize> {
    let timing = doc.timing;
    let edits: Vec<EditOp> = corrections.iter().map(|c| c.edit.clone()).collect();
    let applied = ops::apply_edits(doc, &edits)?;
    let untimed = untimed(doc, timing);
    if untimed.is_empty() {
        return Ok(applied);
    }
    // The whole song at once, so that every line stays between its neighbours.
    let (ids, texts): (Vec<_>, Vec<_>) = ops::align_lines_input(doc, None).into_iter().unzip();
    let times: HashMap<_, _> = ids.into_iter().zip(align(&texts)?).collect();
    let fresh: Vec<_> = untimed.into_iter().filter_map(|id| times.get(&id).map(|t| (id, t.clone()))).collect();
    if timing == Timing::Word {
        ops::apply_aligned(doc, &fresh);
        return Ok(applied);
    }
    for (id, times) in fresh {
        let sung = || times.words.iter().chain(&times.background).flatten();
        if let Some(line) = ops::find_line_mut(doc, &id) {
            line.begin = sung().map(|w| ops::clamp_time(w.start)).reduce(f64::min);
            line.end = sung().map(|w| ops::clamp_time(w.end)).reduce(f64::max);
        }
    }
    ops::settle(doc);
    Ok(applied)
}

/// The lines of `doc` that lack times the lyrics had before they were edited, by id.
pub fn untimed(doc: &LyricsDoc, timing: Timing) -> Vec<String> {
    ops::all_lines(doc)
        .into_iter()
        .filter(|l| match timing {
            Timing::Word => l.words.iter().chain(&l.background).any(|w| w.begin.is_none()),
            Timing::Line => ops::line_begin(l).is_none(),
            Timing::None => false,
        })
        .map(|l| l.id.clone())
        .collect()
}

/// `doc` in the format of the file at `path`, or as TTML. `timing` is what the lyrics had before they were
/// edited: a new line without word times doesn't cost the others theirs.
pub fn render_for(doc: &LyricsDoc, path: Option<&Path>, timing: Timing) -> Result<String> {
    let extension = path.and_then(Path::extension).map(|e| e.to_string_lossy().to_ascii_lowercase()).unwrap_or_default();
    Ok(match extension.as_str() {
        "lrc" => to_lrc(doc, timing == Timing::Word),
        "txt" => to_plain_text(doc),
        "json" => serde_json::to_string_pretty(doc)?,
        _ => serialize_ttml(doc),
    })
}

#[cfg(test)]
mod tests {
    use soloveyko_core::aligner::WordTime;

    use super::*;

    fn edit(line: &str, text: &str, gain: f32) -> Correction {
        Correction { edit: EditOp::EditLine { line_id: line.into(), text: text.into() }, now: None, at: None, gain }
    }

    /// A line every 10 s, a word every second.
    fn every_ten_seconds(lines: &[LineText]) -> Result<Vec<LineTimes>> {
        let time = |line: usize, word: usize| Some(WordTime { start: (line * 10 + word) as f64, end: (line * 10 + word) as f64 + 0.5, confidence: 0.0 });
        Ok(lines.iter().enumerate().map(|(l, text)| LineTimes { words: (0..text.words.len()).map(|w| time(l, w)).collect(), background: vec![] }).collect())
    }

    /// Applies `corrections` to the lyrics file `name` holding `text`, and gives back the file and the result.
    fn applied(name: &str, text: &str, corrections: Vec<Correction>, min_gain: f32, output: Option<&str>) -> (String, Checked, PathBuf) {
        static RUNS: std::sync::atomic::AtomicUsize = std::sync::atomic::AtomicUsize::new(0);
        let run = RUNS.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
        let dir = std::env::temp_dir().join(format!("soloveyko-check-{}-{run}", std::process::id()));
        fs::create_dir_all(&dir).unwrap();
        fs::write(dir.join(name), text).unwrap();
        // Finds the lyrics by the song's name.
        let mut check = Check::of(Song { audio: dir.join("song.mp3"), ..Default::default() }, None).unwrap();
        (check.min_gain, check.apply, check.output) = (min_gain, true, output.map(|o| dir.join(o)));
        let req = Request { audio: check.song.audio.clone(), aligners: vec!["a".into()], separator: None, stems: Stems::default() };
        let plan = Plan { req, transcribers: vec!["t"] };
        let done = check.finish(&plan, corrections, &every_ten_seconds).unwrap();
        let after = fs::read_to_string(dir.join(name)).unwrap();
        (after, done, dir)
    }

    #[test]
    fn applies_what_gains_enough() {
        let (after, done, dir) = applied("song.txt", "[Chorus]\none\ntwo", vec![edit("L1", "won", 20.0), edit("L2", "too", 4.0)], 10.0, None);
        assert_eq!(after, "[Chorus]\nwon\ntwo");
        assert_eq!((done.corrections.len(), done.applied, done.output), (1, 1, Some(dir.join("song.txt"))));
        fs::remove_dir_all(dir).unwrap();
    }

    #[test]
    fn leaves_the_file_alone_when_told_or_when_nothing_changes() {
        let text = "one\n\n\n\ntwo\n";
        let (after, done, dir) = applied("song.txt", text, vec![edit("L1", "won", 20.0)], 0.0, Some("fixed/song.ttml"));
        assert_eq!((after.as_str(), done.applied), (text, 1));
        assert!(fs::read_to_string(dir.join("fixed/song.ttml")).unwrap().contains("won"));
        fs::remove_dir_all(dir).unwrap();
        let (after, done, dir) = applied("song.txt", text, vec![edit("L1", "won", 20.0)], 30.0, None);
        assert_eq!((after.as_str(), done.applied, done.output), (text, 0, None));
        fs::remove_dir_all(dir).unwrap();
    }

    #[test]
    fn only_lines_that_need_times_get_new_ones() {
        let insert = || Correction { edit: EditOp::InsertLine { after: Some("L1".into()), before: None, text: "new line".into() }, now: None, at: None, gain: 9.0 };
        let words = "[00:01.00]<00:01.00>hold <00:02.00>on <00:03.00>\n[00:24.00]<00:24.00>three <00:25.00>";
        let (after, _, dir) = applied("song.lrc", words, vec![edit("L1", "told on", 20.0), insert(), edit("L2", "three four", 9.0)], 0.0, None);
        assert_eq!(after, "[00:01.00]<00:01.00>told <00:02.00>on <00:03.00>\n[00:10.00]<00:10.00>new <00:11.00>line <00:11.50>\n[00:20.00]<00:20.00>three <00:21.00>four <00:21.50>");
        fs::remove_dir_all(dir).unwrap();
        let (after, _, dir) = applied("song.lrc", "[00:01.00]hold on\n[00:24.00]three", vec![insert(), edit("L2", "three four", 9.0)], 0.0, None);
        assert_eq!(after, "[00:01.00]hold on\n[00:10.00]new line\n[00:24.00]three four");
        fs::remove_dir_all(dir).unwrap();
    }

    #[test]
    fn languages_go_by_code_and_name() {
        let language = |tag: Option<&str>| Song { language: tag.map(String::from), ..Default::default() }.language();
        assert_eq!(language(None).unwrap(), None);
        assert_eq!(language(Some("Spanish")).unwrap(), language(Some("es-MX")).unwrap());
        let error = language(Some("klingon")).unwrap_err().to_string();
        assert!(error.contains("klingon") && error.contains("Turkish (tr)"), "{error}");
    }
}
