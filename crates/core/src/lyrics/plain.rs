use std::sync::OnceLock;

use regex::Regex;

use super::model::{Line, LyricsDoc, Section, Word};
use super::ops::new_doc;
use super::punctuation::{attach_punctuation, is_unsung};

fn re_cjk() -> &'static Regex {
    static RE: OnceLock<Regex> = OnceLock::new();
    RE.get_or_init(|| Regex::new(r"^[\p{Han}\p{Hiragana}\p{Katakana}\p{Thai}ー]$").unwrap())
}

fn re_mark() -> &'static Regex {
    static RE: OnceLock<Regex> = OnceLock::new();
    RE.get_or_init(|| Regex::new(r"^\p{M}$").unwrap())
}

fn re_punct_sym() -> &'static Regex {
    static RE: OnceLock<Regex> = OnceLock::new();
    RE.get_or_init(|| Regex::new(r"^[\p{P}\p{S}]$").unwrap())
}

fn re_open_punct() -> &'static Regex {
    static RE: OnceLock<Regex> = OnceLock::new();
    RE.get_or_init(|| Regex::new(r"^[\p{Ps}\p{Pi}]$").unwrap())
}

fn re_punct_only() -> &'static Regex {
    static RE: OnceLock<Regex> = OnceLock::new();
    RE.get_or_init(|| Regex::new(r"^[\p{P}\p{S}]+$").unwrap())
}

/// Whether `ch` is of a script that leaves no spaces between words.
pub fn is_unspaced(ch: char) -> bool {
    let mut buf = [0u8; 4];
    re_cjk().is_match(ch.encode_utf8(&mut buf))
}

pub fn is_mark(ch: char) -> bool {
    let mut buf = [0u8; 4];
    re_mark().is_match(ch.encode_utf8(&mut buf))
}

fn is_trailing_punct(ch: char) -> bool {
    let mut buf = [0u8; 4];
    let s = ch.encode_utf8(&mut buf);
    re_punct_sym().is_match(s) && !re_open_punct().is_match(s)
}

fn is_punct_only(s: &str) -> bool {
    !s.is_empty() && re_punct_only().is_match(s)
}

fn word(text: String) -> Word {
    Word { text, begin: None, end: None, space_after: false }
}

/// Splits on whitespace; CJK, kana and Thai characters become one word each
/// (combining marks and adjacent punctuation stay with their character).
/// Only the last word of each non-final whitespace chunk gets `space_after`.
pub fn split_words(text: &str) -> Vec<Word> {
    let chunks: Vec<&str> = text.split_whitespace().collect();
    let mut words: Vec<Word> = Vec::new();
    for (index, chunk) in chunks.iter().enumerate() {
        let start = words.len();
        let mut run = String::new();
        let mut last_unspaced = false;
        for ch in chunk.chars() {
            if is_mark(ch) && run.is_empty() && words.len() > start {
                words.last_mut().unwrap().text.push(ch);
            } else if is_unspaced(ch) {
                let prefix = if is_punct_only(&run) {
                    std::mem::take(&mut run)
                } else {
                    if !run.is_empty() {
                        words.push(word(std::mem::take(&mut run)));
                    }
                    String::new()
                };
                let mut w = prefix;
                w.push(ch);
                words.push(word(w));
                last_unspaced = true;
            } else if last_unspaced && run.is_empty() && is_trailing_punct(ch) {
                words.last_mut().unwrap().text.push(ch);
            } else {
                run.push(ch);
                last_unspaced = false;
            }
        }
        if !run.is_empty() {
            words.push(word(run));
        }
        if words.len() > start {
            words.last_mut().unwrap().space_after = index + 1 < chunks.len();
        }
    }
    words
}

/// [`split_words`], with punctuation standing on its own joined to a neighbouring word.
pub fn tokenize_words(text: &str) -> Vec<Word> {
    attach_punctuation(split_words(text))
}

pub fn normalize_song_part(raw: &str) -> Option<String> {
    let name = raw.split(':').next().unwrap_or("");
    let re_sep = {
        static RE: OnceLock<Regex> = OnceLock::new();
        RE.get_or_init(|| Regex::new(r"[\s_-]+").unwrap())
    };
    let re_num = {
        static RE: OnceLock<Regex> = OnceLock::new();
        RE.get_or_init(|| Regex::new(r"\d+$").unwrap())
    };
    let lowered = name.to_lowercase();
    let collapsed = re_sep.replace_all(&lowered, "");
    let key = re_num.replace(&collapsed, "");
    let mapped = match key.as_ref() {
        "verse" => "Verse",
        "chorus" => "Chorus",
        "prechorus" => "PreChorus",
        "bridge" => "Bridge",
        "intro" => "Intro",
        "outro" => "Outro",
        "hook" => "Hook",
        _ => return None,
    };
    Some(mapped.to_string())
}

pub fn parse_line(text: &str) -> Line {
    static RE_PARENS: OnceLock<Regex> = OnceLock::new();
    // The group, and the comma or full stop written right after it.
    let re = RE_PARENS.get_or_init(|| Regex::new(r##"\(([^()]*)\)([\p{Po}&&[^"'¿¡&＆@＠#＃%％*/\\]]*)"##).unwrap());
    let mut bg = Vec::new();
    let mut main = String::new();
    let mut rest = 0;
    for caps in re.captures_iter(text) {
        let group = caps.get(0).unwrap();
        main.push_str(&text[rest..group.start()]);
        rest = group.end();
        let (inner, mark) = (&caps[1], &caps[2]);
        let lead_so_far = !main.trim().is_empty() && !is_unsung(&main);
        // The mark ends the lead's phrase, or the backing vocals' own when no lead came before them.
        if lead_so_far && !mark.is_empty() {
            main.truncate(main.trim_end().len());
            main.push_str(mark);
        }
        if !inner.trim().is_empty() {
            bg.push(format!("({inner}{})", if lead_so_far { "" } else { mark }));
        }
        main.push(' ');
    }
    main.push_str(&text[rest..]);
    Line {
        id: String::new(),
        agent: "v1".to_string(),
        words: tokenize_words(&main),
        background: tokenize_words(&bg.join(" ")),
        begin: None,
        end: None,
        given_begin: None,
    }
}

pub fn parse_plain_lyrics(text: &str, language: &str) -> LyricsDoc {
    static RE_HEADER: OnceLock<Regex> = OnceLock::new();
    let re_header = RE_HEADER.get_or_init(|| Regex::new(r"^\[([^\]]*)\]$").unwrap());
    let mut sections: Vec<Section> = Vec::new();
    let mut current = Section { song_part: None, lines: Vec::new() };
    let flush = |sections: &mut Vec<Section>, current: &mut Section| {
        if !current.lines.is_empty() {
            sections.push(std::mem::replace(current, Section { song_part: None, lines: Vec::new() }));
        }
    };
    for raw in text.lines() {
        let line = raw.trim();
        if line.is_empty() {
            flush(&mut sections, &mut current);
            continue;
        }
        if let Some(caps) = re_header.captures(line) {
            flush(&mut sections, &mut current);
            current.song_part = normalize_song_part(&caps[1]);
            continue;
        }
        current.lines.push(parse_line(line));
    }
    flush(&mut sections, &mut current);
    new_doc(language, sections)
}

pub fn words_to_text(words: &[Word]) -> String {
    let mut out = String::new();
    for w in words {
        out.push_str(&w.text);
        if w.space_after {
            out.push(' ');
        }
    }
    out.trim_end().to_string()
}

pub fn line_to_text(line: &Line) -> String {
    let main = words_to_text(&line.words);
    let mut bg = words_to_text(&line.background);
    if !bg.is_empty() && !(bg.starts_with('(') && bg.ends_with(')')) {
        bg = format!("({bg})");
    }
    match (main.is_empty(), bg.is_empty()) {
        (true, true) => String::new(),
        (false, true) => main,
        (true, false) => bg,
        (false, false) => format!("{main} {bg}"),
    }
}

/// Inverse of [`parse_plain_lyrics`]. Backing vocals always come out as a trailing `(...)`.
pub fn to_plain_text(doc: &LyricsDoc) -> String {
    // A blank line would start another section.
    let lines = |lines: &[Line]| lines.iter().map(line_to_text).filter(|l| !l.is_empty()).collect::<Vec<_>>();
    let sections = doc.sections.iter().map(|s| (&s.song_part, lines(&s.lines))).filter(|(_, l)| !l.is_empty());
    sections.map(|(part, lines)| part.iter().map(|p| format!("[{p}]")).chain(lines).collect::<Vec<_>>().join("\n")).collect::<Vec<_>>().join("\n\n")
}
