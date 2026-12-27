//! The lyrics themselves, rather than their times: writes them from the song, and checks them against it.

use std::sync::atomic::AtomicBool;

use anyhow::{Context, Result, bail, ensure};
use serde::Serialize;

use crate::lyrics::ops::{self, EditOp};
use crate::lyrics::{LyricsDoc, plain};
use crate::models::{self, Kind, Model, Role};
use crate::pipeline::{Pipeline, Request, Stage};
use crate::suggest::{self, Change, Line, Options, Suggestion};
use crate::sync::LineText;
use crate::transcribe::{self, Language};

/// The transcribers to use: the ones `chosen` (separated by commas), or else the first one on this computer
/// that knows the language.
pub fn transcribers(chosen: Option<&str>, language: Option<Language>) -> Result<Vec<&'static Model>> {
    let knows = |m: &Model| matches!(m.kind, Kind::Transcriber(d) if language.is_none_or(|l| d.knows(l)));
    let named = language.map_or("this song".into(), |l| l.name.to_string());
    let Some(chosen) = chosen else {
        let able: Vec<_> = models::all().into_iter().filter(|m| knows(m)).collect();
        let found = able.iter().find(|m| m.installed()).copied();
        let suggested = able.first().map_or("", |m| m.id);
        return Ok(vec![found.with_context(|| format!("No model that can write down {named} is downloaded yet. Run `soloveyko models download {suggested}` first."))?]);
    };
    let mut out: Vec<&Model> = Vec::new();
    for id in chosen.split(',').map(str::trim).filter(|id| !id.is_empty()) {
        let model = models::get(id).with_context(|| format!("unknown transcriber model '{id}'"))?;
        if model.role != Role::Transcriber {
            bail!("'{}' is not a transcriber. Its role is {}", model.id, model.role.name());
        }
        ensure!(knows(model), "{} doesn't know {named}", model.name);
        ensure!(model.installed(), "Transcriber '{}' ({}) is not downloaded yet. Run `soloveyko models download {}` first.", model.name, model.id, model.id);
        if !out.iter().any(|m| m.id == model.id) {
            out.push(model);
        }
    }
    ensure!(!out.is_empty(), "no transcriber was named");
    Ok(out)
}

/// The language lyrics are written in: what the words look like, or else what the document says. Files often
/// carry a language nobody chose.
pub fn language_of(doc: &LyricsDoc) -> Option<Language> {
    let text = plain::to_plain_text(doc);
    let guess = whatlang::detect(&text).filter(whatlang::Info::is_reliable).and_then(|i| {
        // Its codes have three letters, but it knows the languages' names in English.
        match i.lang() {
            whatlang::Lang::Cmn => Language::find("zh"),
            whatlang::Lang::Pes => Language::find("fa"),
            lang => Language::find(lang.eng_name()),
        }
    });
    guess.or_else(|| Language::find(&doc.language))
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
        let text = LineText { words: clip.text.split_whitespace().map(String::from).collect(), ..Default::default() };
        // A clip may have more words than fit in it, when the model made some up.
        let times = pipeline.align(std::slice::from_ref(&text), Some((clip.start, clip.end)), &mut |_| {}).ok().and_then(|mut t| t.pop());
        let times = times.map_or_else(|| vec![None; text.words.len()], |t| t.words);
        words.extend(text.words.into_iter().zip(times));
    }
    let lines = transcribe::lines(&words);
    let text: Vec<&str> = lines.iter().map(|l| l.text.as_str()).collect();
    let mut doc = plain::parse_plain_lyrics(&text.join("\n"), "");
    doc.language = language.or_else(|| language_of(&doc)).map_or("en", |l| l.code).to_string();
    // The transcript tells roughly when each line is sung, which keeps repeated choruses apart.
    let inputs = ops::align_lines_input(&doc, None);
    if inputs.len() == lines.len() {
        for (line, from) in ops::all_lines_mut(&mut doc).into_iter().zip(&lines) {
            line.given_begin = from.times.iter().flatten().next().map(|w| w.start);
        }
    }
    let (ids, texts): (Vec<_>, Vec<_>) = ops::align_lines_input(&doc, None).into_iter().unzip();
    let times = pipeline.align(&texts, None, &mut |p| progress(Stage::Aligning, p))?;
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

/// Looks for mistakes in `doc`. With several transcribers, only what at least two of them heard counts.
pub fn check(pipeline: &mut Pipeline, req: &Request, transcribers: &[&str], language: Option<Language>, doc: &LyricsDoc, cancel: &AtomicBool, progress: &mut dyn FnMut(Stage, f32)) -> Result<Vec<Correction>> {
    let (ids, texts): (Vec<String>, Vec<LineText>) = ops::align_lines_input(doc, None).into_iter().unzip();
    ensure!(!ids.is_empty(), "There are no lyrics to check");
    let heard = transcribers.iter().map(|t| pipeline.transcribe(req, t, language, cancel, progress)).collect::<Result<Vec<_>>>()?;
    pipeline.emissions(req, cancel, progress)?;
    progress(Stage::Aligning, 0.0);
    let times = pipeline.align(&texts, None, &mut |p| progress(Stage::Aligning, p))?;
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
    let runs: Vec<Vec<Suggestion>> = heard.iter().map(|clips| suggest::suggest(em, &|w| pipeline.tokenize(w), &lines, clips, options)).collect();
    let mut found = suggest::shared(runs);
    for suggestion in &mut found {
        // What it was compared in reaches over the lines around it.
        if let Change::Insert { before, text, start, .. } = &mut suggestion.change
            && let Some(at) = sung_at(pipeline, &lines, *before, text)
        {
            *start = at;
        }
    }
    Ok(found.into_iter().map(|s| correction(s, &ids, &lines)).collect())
}

/// When `text` starts, somewhere between the lines before and after it.
fn sung_at(pipeline: &Pipeline, lines: &[Line], before: usize, text: &str) -> Option<f64> {
    let from = lines[..before].iter().rev().find_map(|l| l.time).map_or(0.0, |t| t.1);
    let to = lines[before..].iter().find_map(|l| l.time).map_or(pipeline.cached()?.duration(), |t| t.0);
    let line = LineText { words: text.split_whitespace().map(String::from).collect(), ..Default::default() };
    let times = pipeline.align(&[line], Some((from, to)), &mut |_| {}).ok()?.pop()?;
    times.words.iter().flatten().next().map(|w| w.start)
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
