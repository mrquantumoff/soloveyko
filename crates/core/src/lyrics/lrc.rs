use std::sync::OnceLock;

use regex::Regex;

use super::model::{Line, LyricsDoc, Seconds, Section, Word};
use super::ops::{is_empty_line, line_begin, line_end, new_doc};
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

struct Entry {
    time: Seconds,
    text: String,
}

fn read_entries(text: &str) -> Vec<Entry> {
    let mut entries = Vec::new();
    let mut offset = 0.0;
    for raw in text.lines() {
        if let Some(off) = re_offset_tag().captures(raw) {
            if let Ok(ms) = off[1].parse::<f64>() {
                offset = ms / 1000.0;
            }
            continue;
        }
        let mut times = Vec::new();
        let mut rest = raw;
        while let Some(caps) = re_line_tag().captures(rest) {
            times.push(to_seconds(&caps[1], &caps[2], caps.get(3).map(|m| m.as_str())));
            rest = &rest[caps.get(0).unwrap().end()..];
        }
        for time in times {
            entries.push(Entry { time: (time - offset).max(0.0), text: rest.to_string() });
        }
    }
    entries.sort_by(|a, b| a.time.total_cmp(&b.time));
    entries
}

struct Unit<'a> {
    time: Seconds,
    text: &'a str,
}

fn enhanced_words(entry: &Entry, line_end_hint: Option<Seconds>) -> Vec<Word> {
    let caps: Vec<_> = re_word_tag().captures_iter(&entry.text).collect();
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
        units.push(Unit { time: t, text: &entry.text[start..end] });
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
    let entries = read_entries(text);
    let mut lines: Vec<Line> = Vec::new();
    for (i, entry) in entries.iter().enumerate() {
        let next = entries.get(i + 1).map(|e| e.time);
        let body = entry.text.trim();
        if body.is_empty() {
            continue;
        }
        if re_word_tag().is_match(body) {
            let words = enhanced_words(entry, next);
            if !words.is_empty() {
                lines.push(Line {
                    id: String::new(),
                    agent: "v1".to_string(),
                    words,
                    background: Vec::new(),
                    begin: None,
                    end: None,
                    given_begin: None,
                });
            }
            continue;
        }
        let mut line = parse_line(body);
        line.begin = Some(entry.time);
        line.end = next;
        // Adlibs written first are what the time belongs to, and nobody says when the lead follows.
        let adlibs_first = body.starts_with('(') && !line.words.is_empty();
        line.given_begin = line.begin.filter(|_| !adlibs_first);
        lines.push(line);
    }
    let sections = if lines.is_empty() { Vec::new() } else { vec![Section { song_part: None, lines }] };
    new_doc(language, sections)
}

pub fn format_lrc_time(t: Seconds) -> String {
    let cs = (t.max(0.0) * 100.0).round() as u64;
    let m = cs / 6000;
    let s = (cs / 100) % 60;
    let frac = cs % 100;
    format!("{m:02}:{s:02}.{frac:02}")
}

/// Serializes `doc` as standard line-synced LRC or enhanced word-synced LRC.
pub fn to_lrc(doc: &LyricsDoc, enhanced: bool) -> String {
    let mut out = Vec::new();
    if !doc.info.title.trim().is_empty() {
        out.push(format!("[ti:{}]", doc.info.title.trim()));
    }
    let artists: Vec<&str> = doc.info.artists.iter().map(String::as_str).filter(|s| !s.trim().is_empty()).collect();
    if !artists.is_empty() {
        out.push(format!("[ar:{}]", artists.join(", ")));
    }
    if !doc.info.album.trim().is_empty() {
        out.push(format!("[al:{}]", doc.info.album.trim()));
    }
    for section in &doc.sections {
        for line in &section.lines {
            if is_empty_line(line) {
                continue;
            }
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
                out.push(s);
            } else if let Some(t) = start {
                out.push(format!("[{}]{}", format_lrc_time(t), line_to_text(line)));
            } else {
                out.push(line_to_text(line));
            }
        }
    }
    out.join("\n")
}
