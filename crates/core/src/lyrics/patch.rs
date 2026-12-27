//! Puts edits into the text a file held, so that everything they don't touch stays as it was written.

use std::collections::HashMap;

use super::BYTE_ORDER_MARK;
use super::lrc::{Entry, info_tags, line_beside, parse_lrc, read_lines};
use super::model::{Line, LyricsDoc, LyricsFormat, Seconds};
use super::ops::{all_lines, is_empty_line, line_begin, line_end, settle};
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
    if format == LyricsFormat::Ttml || places.len() != old.len() {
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
    if lrc {
        let kept: Vec<_> = new.iter().filter_map(|l| Some((old[*known.get(l.id.as_str())?], *l))).collect();
        if misplaces(&pauses(body, &places), &kept) {
            return None;
        }
    }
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
    let same = if lrc { sung(&parse_lrc(&out, "")) == sung(after) } else { parts(&parse_plain_lyrics(&out, "")) == parts(after) };
    let mark = &text[..text.len() - body.len()];
    same.then(|| format!("{mark}{out}"))
}

/// When the LRC lyrics `body` clear the display: the times of its lines without words.
fn pauses(body: &str, places: &[Place<'_>]) -> Vec<Seconds> {
    let blank = |i: usize| places.iter().all(|p| p.source != i);
    // With a word in them, they are read like any other line.
    let filled: Vec<String> = body.lines().enumerate().map(|(i, raw)| if blank(i) { format!("{raw} x") } else { raw.to_string() }).collect();
    read_lines(&filled.join("\n")).iter().filter(|(e, _)| blank(e.source)).filter_map(|(_, line)| line_begin(line)).collect()
}

/// Whether `pauses` no longer fit the lines in `kept`, each as it was and as it is now.
fn misplaces(pauses: &[Seconds], kept: &[(&Line, &Line)]) -> bool {
    let time = |line: &Line| (line_begin(line), line_end(line));
    let through = |line: &Line, t: Seconds| line_begin(line).is_some_and(|b| b < t) && line_end(line).is_none_or(|e| t < e);
    // Without word times, a line ends where the next pause begins, as long as it starts before that.
    let lasts = |line: &Line, t: Seconds| line_end(line) == Some(t) && line.words.iter().chain(&line.background).all(|w| w.end.is_none());
    let outgrew = |old: &Line, new: &Line, t: Seconds| line_begin(new).is_none_or(|b| b >= t) || line_end(new) != Some(t) && squeezed(old) != squeezed(new);
    let all_moved = !kept.is_empty() && kept.iter().all(|(old, new)| time(old) != time(new));
    let breaks = |t: Seconds| kept.iter().any(|(old, new)| if lasts(old, t) { outgrew(old, new, t) } else { through(new, t) && !through(old, t) });
    !pauses.is_empty() && all_moved || pauses.iter().any(|&t| breaks(t))
}

fn squeezed(line: &Line) -> String {
    line_to_text(line).split_whitespace().collect()
}

/// What `doc` says, in no order: new times may move lines past each other.
fn sung(doc: &LyricsDoc) -> Vec<String> {
    let mut lines: Vec<String> = all_lines(doc).into_iter().filter(|l| !is_empty_line(l)).map(squeezed).collect();
    lines.sort();
    lines
}

/// What each section of `doc` is and says.
fn parts(doc: &LyricsDoc) -> Vec<(Option<&str>, Vec<String>)> {
    let lines = |lines: &[Line]| lines.iter().filter(|l| !is_empty_line(l)).map(squeezed).collect::<Vec<_>>();
    doc.sections.iter().map(|s| (s.song_part.as_deref(), lines(&s.lines))).filter(|(_, l)| !l.is_empty()).collect()
}
