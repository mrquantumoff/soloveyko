use std::sync::OnceLock;

use regex::Regex;

use super::model::{Line, LyricsDoc, Seconds, Section, SongInfo, Word};
use super::ops::{is_empty_line, line_begin, line_end, new_doc, shift_line};
use super::plain::{line_to_text, parse_line};
use super::punctuation::attach_punctuation;

/// Length given to the final word of an enhanced file that has no closing tag and no following line.
const LAST_WORD_FALLBACK: Seconds = 1.0;

fn re_line_tag() -> &'static Regex {
    static RE: OnceLock<Regex> = OnceLock::new();
    RE.get_or_init(|| Regex::new(r"^\s*\[(\d+):(\d{1,2})(?:[.:](\d+))?\]").unwrap())
}

fn re_word_tag() -> &'static Regex {
    static RE: OnceLock<Regex> = OnceLock::new();
    RE.get_or_init(|| Regex::new(r"<(\d+):(\d{1,2})(?:[.:](\d+))?>").unwrap())
}

fn re_offset_tag() -> &'static Regex {
    static RE: OnceLock<Regex> = OnceLock::new();
    RE.get_or_init(|| Regex::new(r"(?i)^\s*\[offset:\s*([+-]?\d+)\s*\]").unwrap())
}

fn to_seconds(m: &str, s: &str, frac: Option<&str>) -> Seconds {
    let mins: f64 = m.parse().unwrap_or(0.0);
    let secs: f64 = s.parse().unwrap_or(0.0);
    let frac_secs: f64 = frac.map_or(0.0, |f| format!("0.{f}").parse().unwrap_or(0.0));
    ((mins * 60.0 + secs + frac_secs) * 1000.0).round() / 1000.0
}

pub(super) struct Entry<'a> {
    time: Seconds,
    pub text: &'a str,
    /// Its time tag, as written.
    pub tag: &'a str,
    /// The number of its line in the file, from 0.
    pub source: usize,
    /// How much later than the tags say the file wants its lines.
    offset: Seconds,
}

fn read_entries(text: &str) -> Vec<Entry<'_>> {
    let mut entries = Vec::new();
    let mut offset = 0.0;
    for (source, raw) in text.lines().enumerate() {
        if let Some(off) = re_offset_tag().captures(raw) {
            if let Ok(ms) = off[1].parse::<f64>() {
                offset = ms / 1000.0;
            }
            continue;
        }
        let mut times = Vec::new();
        let mut rest = raw;
        while let Some(caps) = re_line_tag().captures(rest) {
            let (tag, after) = rest.split_at(caps.get(0).unwrap().end());
            times.push((to_seconds(&caps[1], &caps[2], caps.get(3).map(|m| m.as_str())), tag));
            rest = after;
        }
        for (time, tag) in times {
            entries.push(Entry { time: (time - offset).max(0.0), text: rest, tag, source, offset });
        }
    }
    entries.sort_by(|a, b| a.time.total_cmp(&b.time));
    entries
}

struct Unit<'a> {
    time: Seconds,
    text: &'a str,
}

fn enhanced_words(entry: &Entry<'_>, line_end_hint: Option<Seconds>) -> Vec<Word> {
    let caps: Vec<_> = re_word_tag().captures_iter(entry.text).collect();
    let mut units: Vec<Unit<'_>> = Vec::new();
    let first_start = caps.first().map_or(entry.text.len(), |c| c.get(0).unwrap().start());
    let lead = &entry.text[..first_start];
    if !lead.trim().is_empty() {
        units.push(Unit { time: entry.time, text: lead });
    }
    for (i, c) in caps.iter().enumerate() {
        let start = c.get(0).unwrap().end();
        let end = caps.get(i + 1).map_or(entry.text.len(), |n| n.get(0).unwrap().start());
        let t = to_seconds(&c[1], &c[2], c.get(3).map(|m| m.as_str()));
        units.push(Unit { time: (t - entry.offset).max(0.0), text: &entry.text[start..end] });
    }
    let mut words: Vec<Word> = Vec::new();
    for (i, unit) in units.iter().enumerate() {
        if unit.text.starts_with(char::is_whitespace)
            && let Some(prev) = words.last_mut()
        {
            prev.space_after = true;
        }
        let trimmed = unit.text.trim();
        if trimmed.is_empty() {
            continue;
        }
        let end = units.get(i + 1).map(|u| u.time).or(line_end_hint).unwrap_or(unit.time + LAST_WORD_FALLBACK);
        let space_after = unit.text.ends_with(char::is_whitespace);
        words.push(Word {
            text: trimmed.to_string(),
            begin: Some(unit.time),
            end: Some(end),
            space_after,
        });
    }
    if let Some(last) = words.last_mut() {
        last.space_after = false;
    }
    attach_punctuation(words)
}

/// Parses `[mm:ss.xx]` line-synced LRC and enhanced `<mm:ss.xx>` word-synced LRC.
pub fn parse_lrc(text: &str, language: &str) -> LyricsDoc {
    let lines: Vec<Line> = read_lines(text).into_iter().map(|(_, line)| line).collect();
    let sections = if lines.is_empty() { Vec::new() } else { vec![Section { song_part: None, lines }] };
    new_doc(language, sections)
}

/// The lines sung in `text`, in the order they are sung, each with where it is written.
pub(super) fn read_lines(text: &str) -> Vec<(Entry<'_>, Line)> {
    let mut lines = Vec::new();
    let mut entries = read_entries(text).into_iter().peekable();
    while let Some(entry) = entries.next() {
        let next = entries.peek().map(|e| e.time);
        let body = entry.text.trim();
        if body.is_empty() {
            continue;
        }
        if re_word_tag().is_match(body) {
            let words = enhanced_words(&entry, next);
            if !words.is_empty() {
                let line = Line {
                    id: String::new(),
                    agent: "v1".to_string(),
                    words,
                    background: Vec::new(),
                    begin: None,
                    end: None,
                    given_begin: None,
                };
                lines.push((entry, line));
            }
            continue;
        }
        let mut line = parse_line(body);
        line.begin = Some(entry.time);
        line.end = next;
        // Adlibs written first are what the time belongs to, and nobody says when the lead follows.
        let adlibs_first = body.starts_with('(') && !line.words.is_empty();
        line.given_begin = line.begin.filter(|_| !adlibs_first);
        lines.push((entry, line));
    }
    lines
}

pub fn format_lrc_time(t: Seconds) -> String {
    let cs = (t.max(0.0) * 100.0).round() as u64;
    let m = cs / 6000;
    let s = (cs / 100) % 60;
    let frac = cs % 100;
    format!("{m:02}:{s:02}.{frac:02}")
}

/// The tags that name the song.
pub(super) fn info_tags(info: &SongInfo) -> Vec<String> {
    let artists: Vec<&str> = info.artists.iter().map(String::as_str).filter(|s| !s.trim().is_empty()).collect();
    [("ti", info.title.trim()), ("ar", &artists.join(", ")), ("al", info.album.trim())]
        .into_iter()
        .filter(|(_, value)| !value.is_empty())
        .map(|(tag, value)| format!("[{tag}:{value}]"))
        .collect()
}

/// `line` the way it is written next to `entry`.
pub(super) fn line_beside(line: &Line, entry: &Entry<'_>) -> String {
    let mut line = line.clone();
    shift_line(&mut line, entry.offset);
    line_to_lrc(&line, true)
}

fn line_to_lrc(line: &Line, enhanced: bool) -> String {
    let start = line_begin(line);
    if enhanced && line.words.iter().any(|w| w.begin.is_some()) {
        let mut s = format!("[{}]", format_lrc_time(start.unwrap_or(0.0)));
        for (i, w) in line.words.iter().enumerate() {
            if let Some(b) = w.begin {
                s.push('<');
                s.push_str(&format_lrc_time(b));
                s.push('>');
            }
            s.push_str(&w.text);
            if w.space_after && i + 1 < line.words.len() {
                s.push(' ');
            }
        }
        if let Some(end) = line_end(line) {
            s.push_str(&format!(" <{}>", format_lrc_time(end)));
        }
        if !line.background.is_empty() {
            let bg = super::plain::words_to_text(&line.background);
            let wrapped = if bg.starts_with('(') && bg.ends_with(')') { bg } else { format!("({bg})") };
            s.push(' ');
            s.push_str(&wrapped);
        }
        s
    } else if let Some(t) = start {
        format!("[{}]{}", format_lrc_time(t), line_to_text(line))
    } else {
        line_to_text(line)
    }
}

/// Serializes `doc` as standard line-synced LRC, or as enhanced LRC with the words that have times.
pub fn to_lrc(doc: &LyricsDoc, enhanced: bool) -> String {
    let lines = doc.sections.iter().flat_map(|s| &s.lines).filter(|l| !is_empty_line(l));
    let mut out = info_tags(&doc.info);
    out.extend(lines.map(|line| line_to_lrc(line, enhanced)));
    out.join("\n")
}
