//! Puts edits into the text a file held, so that everything they don't touch stays as it was written.

use std::collections::HashMap;

use super::BYTE_ORDER_MARK;
use super::lrc::{Entry, info_tags, line_beside, parse_lrc, read_lines};
use super::model::{Line, LyricsDoc, LyricsFormat};
use super::ops::{all_lines, is_empty_line, locate_line, settle};
use super::plain::{line_to_text, parse_plain_lyrics};

/// A line of the lyrics where the file has it.
struct Place<'a> {
    /// The number of the line in the file, from 0. In LRC, several may share one.
    source: usize,
    /// What the file says of this line alone, then what it says of all that share it.
    own: &'a str,
    shared: &'a str,
    entry: Option<Entry<'a>>,
}

impl Place<'_> {
    fn write(&self, line: &Line) -> String {
        self.entry.as_ref().map_or_else(|| line_to_text(line), |entry| line_beside(line, entry))
    }
}

fn places(text: &str, lrc: bool) -> Vec<Place<'_>> {
    if lrc {
        return read_lines(text).into_iter().map(|(e, _)| Place { source: e.source, own: e.tag, shared: e.text, entry: Some(e) }).collect();
    }
    let is_line = |raw: &str| !parse_plain_lyrics(raw, "").sections.is_empty();
    text.lines().enumerate().filter(|(_, raw)| is_line(raw)).map(|(source, own)| Place { source, own, shared: "", entry: None }).collect()
}

/// What becomes of a line of the file.
#[derive(Default)]
struct Row<'a> {
    /// Whether it holds lyrics. Lines that don't stay.
    sung: bool,
    kept: String,
    shared: &'a str,
    added: Vec<String>,
}

/// `text`, the plain or LRC lyrics that `before` was read from, with only the lines rewritten that `after` has
/// differently. None when the text can't take the changes line by line.
pub fn patch(text: &str, format: LyricsFormat, before: &LyricsDoc, after: &LyricsDoc) -> Option<String> {
    let body = text.strip_prefix(BYTE_ORDER_MARK).unwrap_or(text);
    let mut before = before.clone();
    // Edits settle every line, also those they leave alone.
    settle(&mut before);
    let old = all_lines(&before);
    let lrc = format == LyricsFormat::Lrc;
    let places = places(body, lrc);
    if format == LyricsFormat::Ttml || places.len() != old.len() || !lrc && !same_parts(&before, after) {
        return None;
    }
    let known: HashMap<&str, usize> = old.iter().enumerate().map(|(i, l)| (l.id.as_str(), i)).collect();
    let mut rows: Vec<Row<'_>> = body.lines().map(|_| Row::default()).collect();
    for place in &places {
        (rows[place.source].sung, rows[place.source].shared) = (true, place.shared);
    }
    // New lines follow the line before them, or come right before the first one that was there.
    let mut near = None;
    let mut opening = Vec::new();
    let new: Vec<&Line> = all_lines(after).into_iter().filter(|l| !is_empty_line(l)).collect();
    let first = places.get(new.iter().find_map(|l| known.get(l.id.as_str())).copied().unwrap_or(0));
    for line in new {
        let Some(&at) = known.get(line.id.as_str()) else {
            let written = near.or(first)?.write(line);
            near.map_or(&mut opening, |p: &Place<'_>| &mut rows[p.source].added).push(written);
            continue;
        };
        let place = &places[at];
        let row = &mut rows[place.source];
        let written = place.write(line);
        if written == place.write(old[at]) {
            row.kept.push_str(place.own);
        } else {
            row.added.push(written);
        }
        near = Some(place);
    }

    let newline = if body.contains("\r\n") { "\r\n" } else { "\n" };
    let tags = if lrc { info_tags(&after.info) } else { Vec::new() };
    let replaced = |line: &str| tags.iter().any(|tag| line.trim_start().to_ascii_lowercase().starts_with(&tag[..4]));
    let mut out = String::new();
    for tag in &tags {
        out.push_str(tag);
        out.push_str(newline);
    }
    for (i, (raw, row)) in body.split_inclusive('\n').zip(&rows).enumerate() {
        let line = raw.lines().next().unwrap_or_default();
        let mut lines = Vec::new();
        if first.is_some_and(|p| p.source == i) {
            lines.append(&mut opening);
        }
        if !row.kept.is_empty() {
            lines.push(format!("{}{}", row.kept, row.shared));
        } else if !row.sung && !replaced(line) {
            lines.push(line.to_string());
        }
        lines.extend(row.added.iter().cloned());
        if !lines.is_empty() {
            out.push_str(&lines.join(newline));
            out.push_str(&raw[line.len()..]);
        }
    }
    let saved = if lrc { parse_lrc(&out, "") } else { parse_plain_lyrics(&out, "") };
    let mark = &text[..text.len() - body.len()];
    (sung(&saved) == sung(after)).then(|| format!("{mark}{out}"))
}

/// Whether the lines that `after` still has are in the same parts of the song.
fn same_parts(before: &LyricsDoc, after: &LyricsDoc) -> bool {
    let part = |doc: &LyricsDoc, id: &str| locate_line(doc, id).map(|(section, _)| doc.sections[section].song_part.clone());
    all_lines(before).iter().all(|l| part(after, &l.id).is_none_or(|p| Some(p) == part(before, &l.id)))
}

/// What `doc` says, in no order: new times may move lines past each other.
fn sung(doc: &LyricsDoc) -> Vec<String> {
    let mut lines: Vec<String> = all_lines(doc).into_iter().map(|l| line_to_text(l).split_whitespace().collect()).collect();
    lines.retain(|l| !l.is_empty());
    lines.sort();
    lines
}
