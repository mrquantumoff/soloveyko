//! The lyrics themselves, rather than their times: writes them from the song, and checks them against it.

use std::sync::atomic::AtomicBool;

use anyhow::{Context, Result, bail, ensure};
use serde::Serialize;
use whatlang::Lang;

use crate::lyrics::ops::{self, EditOp};
use crate::lyrics::{LyricsDoc, plain};
use crate::models::{self, Kind, Model, Role};
use crate::pipeline::{Pipeline, Request, Stage};
use crate::suggest::{self, Change, Line, Options, Suggestion};
use crate::sync::LineText;
use crate::transcribe::{self, Dialect, Language};

/// The transcribers to use: the ones `chosen` (separated by commas), or else the first one on this computer
/// that knows the language.
pub fn transcribers(chosen: Option<&str>, language: Option<Language>) -> Result<Vec<&'static Model>> {
    let knows = |m: &Model| matches!(m.kind, Kind::Transcriber(d) if language.is_none_or(|l| d.knows(l)));
    let named = language.map_or("this song".into(), |l| l.name.to_string());
    let Some(chosen) = chosen else {
        let able: Vec<_> = models::all().into_iter().filter(|m| knows(m)).collect();
        let found = able.iter().find(|m| m.installed()).copied();
        // One of them may only lack the program that runs it.
        let nearest = able.iter().filter(|m| m.missing_bytes() < m.download_bytes()).min_by_key(|m| m.missing_bytes()).or(able.first());
        return Ok(vec![found.with_context(|| match nearest {
            Some(m) => format!("No model that can write down {named} is ready. {}. Run `soloveyko models download {}` first.", m.missing().unwrap_or_default(), m.id),
            None => format!("No model can write down {named}"),
        })?]);
    };
    let mut out: Vec<&Model> = Vec::new();
    for id in chosen.split(',').map(str::trim).filter(|id| !id.is_empty()) {
        let model = models::get(id).with_context(|| format!("unknown transcriber model '{id}'"))?;
        if model.role != Role::Transcriber {
            bail!("'{}' is not a transcriber. Its role is {}", model.id, model.role.name());
        }
        ensure!(knows(model), "{} doesn't know {named}", model.name);
        if let Some(missing) = model.missing() {
            bail!("{missing}. Run `soloveyko models download {}` first.", model.id);
        }
        if !out.iter().any(|m| m.id == model.id) {
            out.push(model);
        }
    }
    ensure!(!out.is_empty(), "no transcriber was named");
    Ok(out)
}

/// The language lyrics are written in: what the words look like, or else what the document says. Files often
/// carry a language nobody chose. None when the two don't fit, or when no built-in transcriber knows the language.
pub fn language_of(doc: &LyricsDoc) -> Option<Language> {
    // Of guesses this sure 19 in 20 are right, down to single lines, and of the ones below `VAGUE` few.
    const SURE: f64 = 0.5;
    const VAGUE: f64 = 0.1;
    let tag = Language::find(&doc.language);
    let Some(guess) = guess(doc) else { return tag };
    let known = match guess.lang() {
        // Its codes have three letters, but it knows the languages' names in English.
        Lang::Cmn => Language::find("zh"),
        Lang::Pes => Language::find("fa"),
        Lang::Tgl => Language::find("fil"),
        lang => Language::find(lang.eng_name()),
    };
    match (known.map(|l| l.code), tag.map(|l| l.code)) {
        // It doesn't tell these apart.
        (Some("zh"), Some("yue")) | (Some("id"), Some("ms")) => tag,
        _ if guess.confidence() >= SURE => known,
        _ if guess.confidence() < VAGUE => tag,
        _ => tag.filter(|t| Some(*t) == known),
    }
}

fn guess(doc: &LyricsDoc) -> Option<whatlang::Info> {
    let lines: Vec<String> = ops::all_lines(doc).into_iter().map(plain::line_to_text).collect();
    whatlang::detect(&lines.join("\n"))
}

/// Writes the lyrics of the song in `req`, with word times.
pub fn write(pipeline: &mut Pipeline, req: &Request, transcriber: &str, language: Option<Language>, cancel: &AtomicBool, progress: &mut dyn FnMut(Stage, f32)) -> Result<LyricsDoc> {
    let clips = pipeline.transcribe(req, transcriber, language, cancel, progress)?;
    ensure!(clips.iter().any(|c| c.text.chars().any(char::is_alphanumeric)), "No singing was heard in this song");
    pipeline.emissions(req, cancel, progress)?;
    progress(Stage::Aligning, 0.0);
    // Where the pauses are tells where lines end.
    let mut words = Vec::new();
    for clip in &clips {
        let mut heard = plain::tokenize_words(&clip.text);
        let text = LineText { words: heard.iter().map(|w| w.text.clone()).collect(), ..Default::default() };
        // A clip may have more words than fit in it, when the model made some up.
        let times = pipeline.align(&[text], Some((clip.start, clip.end)), &mut |_| {}).ok().and_then(|mut t| t.pop());
        for (word, time) in heard.iter_mut().zip(times.iter().flat_map(|t| &t.words)) {
            (word.begin, word.end) = (time.map(|t| t.start), time.map(|t| t.end));
        }
        if let Some(last) = heard.last_mut() {
            last.space_after = true;
        }
        words.append(&mut heard);
    }
    let lines = transcribe::lines(&words);
    let text: Vec<&str> = lines.iter().map(|l| l.text.as_str()).collect();
    let mut doc = plain::parse_plain_lyrics(&text.join("\n"), "");
    doc.language = language.or_else(|| language_of(&doc)).map_or("en", |l| l.code).to_string();
    // The transcript tells roughly when each line is sung, which keeps repeated choruses apart.
    let inputs = ops::align_lines_input(&doc, None);
    if inputs.len() == lines.len() {
        for (line, from) in ops::all_lines_mut(&mut doc).into_iter().zip(&lines) {
            line.given_begin = from.begin;
        }
    }
    let (ids, texts): (Vec<_>, Vec<_>) = ops::align_lines_input(&doc, None).into_iter().unzip();
    let times = pipeline.align(&texts, None, &mut |p| progress(Stage::Aligning, p))?;
    pipeline.note_unknown_script(&texts);
    ops::apply_aligned(&mut doc, &ids.into_iter().zip(times).collect::<Vec<_>>());
    Ok(doc)
}

/// A correction to lyrics, ready to apply.
#[derive(Debug, Clone, PartialEq, Serialize)]
#[serde(rename_all = "camelCase")]
pub struct Correction {
    pub edit: EditOp,
    /// What the line says now; none for a line that is missing.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub now: Option<String>,
    /// When it is sung, in seconds.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub at: Option<f64>,
    /// How much better the voice fits it, as a difference of log-likelihoods. 5 is slight, 50 is clear.
    pub gain: f32,
}

/// The language of the lyrics by name, when it is certain and no built-in transcriber knows it.
fn unknown_language(doc: &LyricsDoc) -> Option<&'static str> {
    let guess = guess(doc).filter(whatlang::Info::is_reliable)?;
    language_of(doc).is_none().then(|| if guess.lang() == Lang::Nob { "Norwegian" } else { guess.lang().eng_name() })
}

/// Looks for mistakes in `doc`. With several transcribers, only what at least two of them heard counts.
pub fn check(pipeline: &mut Pipeline, req: &Request, transcribers: &[&str], language: Option<Language>, doc: &LyricsDoc, cancel: &AtomicBool, progress: &mut dyn FnMut(Stage, f32)) -> Result<Vec<Correction>> {
    let (ids, texts): (Vec<String>, Vec<LineText>) = ops::align_lines_input(doc, None).into_iter().unzip();
    ensure!(!ids.is_empty(), "There are no lyrics to check");
    if language.is_none()
        && let Some(name) = unknown_language(doc)
        && let Some(model) = transcribers.iter().filter_map(|t| models::get(t)).find(|m| m.kind != Kind::Transcriber(Dialect::Other))
    {
        bail!("{} doesn't know {name}, which these lyrics are in", model.name);
    }
    let heard = transcribers.iter().map(|t| pipeline.transcribe(req, t, language, cancel, progress)).collect::<Result<Vec<_>>>()?;
    pipeline.emissions(req, cancel, progress)?;
    progress(Stage::Aligning, 0.0);
    let times = pipeline.align(&texts, None, &mut |p| progress(Stage::Aligning, p))?;
    pipeline.note_unknown_script(&texts);
    let lines: Vec<Line> = ids
        .iter()
        .zip(&times)
        .map(|(id, times)| {
            let sung: Vec<_> = times.words.iter().chain(&times.background).flatten().collect();
            let start = sung.iter().map(|w| w.start).reduce(f64::min);
            let end = sung.iter().map(|w| w.end).reduce(f64::max);
            Line { text: ops::find_line(doc, id).map(plain::line_to_text).unwrap_or_default(), time: start.zip(end) }
        })
        .collect();
    let em = pipeline.cached().context("emissions missing after computation")?;
    let options = if heard.len() > 1 { Options::SEVERAL } else { Options::ONE };
    let found = suggest::suggest(em, &|w| pipeline.tokenize(w), &lines, &heard, options);
    Ok(found.into_iter().map(|s| correction(s, &ids, &lines)).collect())
}

fn correction(suggestion: Suggestion, ids: &[String], lines: &[Line]) -> Correction {
    let gain = suggestion.gain;
    let of = |line: usize| (Some(lines[line].text.clone()), lines[line].time.map(|t| t.0));
    match suggestion.change {
        Change::Edit { line, text } => {
            let (now, at) = of(line);
            Correction { edit: EditOp::EditLine { line_id: ids[line].clone(), text }, now, at, gain }
        }
        Change::Delete { line } => {
            let (now, at) = of(line);
            Correction { edit: EditOp::DeleteLine { line_id: ids[line].clone() }, now, at, gain }
        }
        Change::Insert { before, text, start, .. } => {
            let (after, before) = match before {
                0 => (None, Some(ids[0].clone())),
                n => (Some(ids[n - 1].clone()), None),
            };
            Correction { edit: EditOp::InsertLine { after, before, text }, now: None, at: Some(start), gain }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::lyrics::ops::apply_edits;

    #[test]
    fn tells_the_language_from_the_words() {
        let doc = |text: &str, tag: &str| plain::parse_plain_lyrics(text, tag);
        let code = |d: LyricsDoc| language_of(&d).map(|l| l.code);
        assert_eq!(code(doc("Я люблю тебе, моя рідна земля, і ніколи тебе не забуду\nЩе не вмерла надія", "en")), Some("uk"));
        assert_eq!(code(doc("Pensando en ti cuando tus miradas eran distintas y no quiero parar\nLa vida es un sueño que no puedo olvidar porque te llevo en el corazón\nVuelve a suceder la historia de ayer y tengo que salir de aquí", "en")), Some("es"));
        assert_eq!(code(doc("Yeah", "tr-TR")), Some("tr"));
        assert_eq!(code(doc("", "")), None);
        // A tag nobody chose doesn't make a language that no transcriber knows into English.
        let hebrew = doc("אני אוהב אותך כל כך הרבה ואני לא יכול לשכוח\nהלילה הזה הוא שלנו ואין לנו לאן ללכת", "en");
        assert_eq!((code(hebrew.clone()), unknown_language(&hebrew)), (None, Some("Hebrew")));
        assert_eq!(code(doc("Mahal kita at hindi kita malilimutan kahit kailan\nIkaw ang aking buhay at ang aking pag-ibig", "en")), Some("fil"));
    }

    #[test]
    fn corrections_apply_to_the_lyrics_they_were_made_for() {
        let mut doc = plain::parse_plain_lyrics("one two\nthree four\nfive", "en");
        let (ids, _): (Vec<String>, Vec<LineText>) = ops::align_lines_input(&doc, None).into_iter().unzip();
        let lines: Vec<Line> = ["one two", "three four", "five"].iter().enumerate().map(|(i, t)| Line { text: t.to_string(), time: Some((i as f64, i as f64 + 0.5)) }).collect();
        let changes = [
            Change::Insert { before: 0, text: "Zero".into(), start: 0.0, end: 0.5 },
            Change::Edit { line: 0, text: "one too".into() },
            Change::Delete { line: 1 },
            Change::Insert { before: 3, text: "Six".into(), start: 4.0, end: 5.0 },
        ];
        let fixes: Vec<Correction> = changes.into_iter().map(|change| correction(Suggestion { change, gain: 9.0 }, &ids, &lines)).collect();
        assert_eq!((fixes[1].now.as_deref(), fixes[1].at), (Some("one two"), Some(0.0)));
        assert_eq!((fixes[0].now.as_deref(), fixes[3].at), (None, Some(4.0)));
        apply_edits(&mut doc, &fixes.into_iter().map(|f| f.edit).collect::<Vec<_>>()).unwrap();
        assert_eq!(plain::to_plain_text(&doc).trim(), "Zero\none too\nfive\nSix");
    }
}
