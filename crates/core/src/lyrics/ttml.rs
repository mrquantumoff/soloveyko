use std::collections::HashMap;
use std::sync::OnceLock;

use anyhow::{Result, bail};
use regex::{Captures, Regex};
use roxmltree::{Document, Node};

use super::model::{Agent, AgentType, Line, LyricsDoc, Seconds, Section, SongInfo, Timing, Word};
use super::ops::{doc_timing, is_empty_line, line_begin, line_end, round3};
use super::plain::{split_words, words_to_text};
use super::punctuation::attach_punctuation;

const NS_TTML: &str = "http://www.w3.org/ns/ttml";
const NS_ITUNES: &str = "http://music.apple.com/lyric-ttml-internal";
const NS_TTM: &str = "http://www.w3.org/ns/ttml#metadata";
/// AMLL's namespace URI is this placeholder; players match it literally.
const NS_AMLL: &str = "http://www.example.com/ns/amll";

const AMLL_TITLE: &str = "musicName";
const AMLL_ARTISTS: &str = "artists";
const AMLL_ALBUM: &str = "album";
const AMLL_ISRC: &str = "isrc";

/// Accepts `12.345`, `1:02.345`, `01:02:03.456`, `12.3s`, `1500ms`, `2m`, `1h`.
pub fn parse_time(raw: &str) -> Option<Seconds> {
    static RE_UNIT: OnceLock<Regex> = OnceLock::new();
    static RE_CLOCK: OnceLock<Regex> = OnceLock::new();
    static RE_PLAIN: OnceLock<Regex> = OnceLock::new();
    let s = raw.trim();
    let re_unit = RE_UNIT.get_or_init(|| Regex::new(r"^(\d+(?:\.\d+)?|\.\d+)(ms|s|m|h)$").unwrap());
    if let Some(c) = re_unit.captures(s) {
        let num: f64 = c[1].parse().ok()?;
        let scale = match &c[2] {
            "ms" => 0.001,
            "s" => 1.0,
            "m" => 60.0,
            _ => 3600.0,
        };
        return Some(round3(num * scale));
    }
    let re_clock = RE_CLOCK.get_or_init(|| Regex::new(r"^(?:(\d+):)?(\d+):(\d+(?:\.\d+)?)$").unwrap());
    if let Some(c) = re_clock.captures(s) {
        let h: f64 = c.get(1).map_or(Ok(0.0), |m| m.as_str().parse()).ok()?;
        let m: f64 = c[2].parse().ok()?;
        let sec: f64 = c[3].parse().ok()?;
        return Some(round3(h * 3600.0 + m * 60.0 + sec));
    }
    let re_plain = RE_PLAIN.get_or_init(|| Regex::new(r"^(\d+(?:\.\d+)?|\.\d+)$").unwrap());
    if re_plain.is_match(s) {
        return s.parse::<f64>().ok().map(round3);
    }
    None
}

/// Apple style: `ss.mmm` under a minute, `m:ss.mmm` under an hour, `h:mm:ss.mmm` above.
pub fn format_time(t: Seconds) -> String {
    let ms = (t * 1000.0).round().max(0.0) as u64;
    let h = ms / 3_600_000;
    let m = (ms / 60_000) % 60;
    let s = (ms / 1000) % 60;
    let frac = ms % 1000;
    if h > 0 {
        format!("{h}:{m:02}:{s:02}.{frac:03}")
    } else if m > 0 {
        format!("{m}:{s:02}.{frac:03}")
    } else {
        format!("{s}.{frac:03}")
    }
}

// ---- parsing ----

fn child_elements<'a, 'input>(el: Node<'a, 'input>, local: Option<&str>) -> Vec<Node<'a, 'input>> {
    el.children()
        .filter(|c| c.is_element() && local.is_none_or(|name| c.tag_name().name() == name))
        .collect()
}

fn time_attr(el: Node<'_, '_>, name: &str) -> Option<Seconds> {
    el.attribute(name).and_then(parse_time)
}

fn text_content(node: Node<'_, '_>) -> String {
    let mut out = String::new();
    for desc in node.descendants() {
        if desc.is_text()
            && let Some(t) = desc.text()
        {
            out.push_str(t);
        }
    }
    out
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum Group {
    Main,
    Bg,
}

struct Item {
    group: Group,
    word: Word,
}

fn timed_word(span: Node<'_, '_>) -> Option<Word> {
    let text = text_content(span);
    if text.is_empty() {
        return None;
    }
    Some(Word {
        text,
        begin: time_attr(span, "begin"),
        end: time_attr(span, "end"),
        space_after: false,
    })
}

/// Walks inline content, setting `space_after` on the previous word wherever whitespace sits between nodes.
/// Text outside the spans is untimed words, like the lead of an unsynced line that has backing vocals.
fn collect_items(parent: Node<'_, '_>, group: Group, items: &mut Vec<Item>) {
    for node in parent.children() {
        if node.is_text() {
            let text = node.text().unwrap_or("");
            if text.starts_with(char::is_whitespace)
                && let Some(prev) = items.last_mut()
            {
                prev.word.space_after = true;
            }
            let before = items.len();
            items.extend(split_words(text).into_iter().map(|word| Item { group, word }));
            if items.len() > before && text.ends_with(char::is_whitespace) {
                items.last_mut().unwrap().word.space_after = true;
            }
            continue;
        }
        if !node.is_element() || node.tag_name().name() != "span" {
            continue;
        }
        match node.attribute("role") {
            Some("x-bg") => {
                if child_elements(node, Some("span")).is_empty() {
                    for word in split_words(&text_content(node)) {
                        items.push(Item { group: Group::Bg, word });
                    }
                } else {
                    collect_items(node, Group::Bg, items);
                }
            }
            None => {
                if let Some(word) = timed_word(node) {
                    items.push(Item { group, word });
                }
            }
            Some(_) => {}
        }
    }
}

fn min_begin(words: &[Word]) -> Option<Seconds> {
    words.iter().filter_map(|w| w.begin).reduce(f64::min)
}

/// Backing vocals are written before the main words only when they start earlier.
fn bg_comes_first(main: &[Word], bg: &[Word]) -> bool {
    match (min_begin(main), min_begin(bg)) {
        (Some(m), Some(b)) if !main.is_empty() && !bg.is_empty() => b < m,
        _ => false,
    }
}

fn parse_line(p: Node<'_, '_>, fallback_id: String, default_agent: &str) -> Line {
    let has_spans = !child_elements(p, Some("span")).is_empty();
    let mut items = Vec::new();
    if has_spans {
        collect_items(p, Group::Main, &mut items);
    } else {
        for word in split_words(&text_content(p)) {
            items.push(Item { group: Group::Main, word });
        }
    }

    let first_group = items.first().map(|i| i.group);
    let mut main = Vec::new();
    let mut background = Vec::new();
    for item in items {
        match item.group {
            Group::Main => main.push(item.word),
            Group::Bg => background.push(item.word),
        }
    }
    let mut main = attach_punctuation(main);
    let mut background = attach_punctuation(background);

    let gap = match first_group {
        Some(Group::Bg) => background.last().is_some_and(|w| w.space_after),
        Some(Group::Main) => main.last().is_some_and(|w| w.space_after),
        None => false,
    };
    let bg_first = bg_comes_first(&main, &background);
    let (first_empty, second_empty) = if bg_first {
        (background.is_empty(), main.is_empty())
    } else {
        (main.is_empty(), background.is_empty())
    };
    let (first, second) = if bg_first {
        (&mut background, &mut main)
    } else {
        (&mut main, &mut background)
    };
    if !second_empty {
        second.last_mut().unwrap().space_after = false;
    }
    if !first_empty {
        first.last_mut().unwrap().space_after = !second_empty && gap;
    }

    let fully_timed = (!main.is_empty() || !background.is_empty())
        && main.iter().chain(&background).all(|w| w.begin.is_some() && w.end.is_some());

    let begin = if fully_timed { None } else { time_attr(p, "begin") };
    let words_untimed = main.iter().chain(&background).all(|w| w.begin.is_none());

    Line {
        id: p.attribute("key").map(str::to_string).unwrap_or(fallback_id),
        agent: p.attribute("agent").unwrap_or(default_agent).to_string(),
        words: main,
        background,
        begin,
        end: if fully_timed { None } else { time_attr(p, "end") },
        given_begin: begin.filter(|_| words_untimed),
    }
}

fn strip_ranges(src: &str, base: usize, mut cuts: Vec<std::ops::Range<usize>>) -> String {
    cuts.sort_by_key(|r| r.start);
    let mut out = String::with_capacity(src.len());
    let mut cursor = 0;
    for r in cuts {
        let start = r.start.saturating_sub(base).min(src.len());
        let end = r.end.saturating_sub(base).min(src.len());
        if start > cursor {
            out.push_str(&src[cursor..start]);
        }
        cursor = cursor.max(end);
    }
    if cursor < src.len() {
        out.push_str(&src[cursor..]);
    }
    out
}

fn parse_metadata(xml: &str, metadata: Option<Node<'_, '_>>) -> (Vec<Agent>, Vec<String>, SongInfo, String) {
    let mut agents = Vec::new();
    let mut songwriters = Vec::new();
    let mut info = SongInfo::default();
    let mut extra_metadata = String::new();
    let Some(metadata) = metadata else {
        return (agents, songwriters, info, extra_metadata);
    };
    for child in child_elements(metadata, None) {
        let local = child.tag_name().name();
        if local == "agent" {
            let Some(id) = child.attribute("id") else { continue };
            let kind = match child.attribute("type") {
                Some("person") => AgentType::Person,
                Some("group") => AgentType::Group,
                _ => AgentType::Other,
            };
            let name = child_elements(child, Some("name"))
                .first()
                .map(|n| text_content(*n).trim().to_string())
                .filter(|s| !s.is_empty());
            agents.push(Agent { id: id.to_string(), kind, name });
        } else if local == "title" {
            if info.title.is_empty() {
                info.title = text_content(child).trim().to_string();
            }
        } else if local == "meta" && child.tag_name().namespace() == Some(NS_AMLL) {
            let value = child.attribute("value").unwrap_or("").trim();
            if value.is_empty() {
                continue;
            }
            match child.attribute("key") {
                Some(AMLL_ARTISTS) => info.artists.push(value.to_string()),
                Some(AMLL_TITLE) => {
                    if info.title.is_empty() {
                        info.title = value.to_string();
                    }
                }
                Some(AMLL_ALBUM) => {
                    if info.album.is_empty() {
                        info.album = value.to_string();
                    }
                }
                Some(AMLL_ISRC) => {
                    if info.isrc.is_empty() {
                        info.isrc = value.to_string();
                    }
                }
                _ => extra_metadata.push_str(&xml[child.range()]),
            }
        } else if local == "iTunesMetadata" {
            let sw_nodes = child_elements(child, Some("songwriters"));
            for &sw in &sw_nodes {
                for w in child_elements(sw, Some("songwriter")) {
                    let name = text_content(w).trim().to_string();
                    if !name.is_empty() {
                        songwriters.push(name);
                    }
                }
            }
            let remaining = child_elements(child, None).into_iter().any(|c| c.tag_name().name() != "songwriters");
            if remaining {
                let outer = child.range();
                let cuts = sw_nodes.into_iter().map(|n| n.range()).collect();
                extra_metadata.push_str(&strip_ranges(&xml[outer.clone()], outer.start, cuts));
            }
        } else {
            extra_metadata.push_str(&xml[child.range()]);
        }
    }
    (agents, songwriters, info, extra_metadata)
}

fn parse_sections(body: Node<'_, '_>, default_agent: &str) -> Vec<Section> {
    let mut sections: Vec<Section> = Vec::new();
    let mut count = 0usize;
    let mut line_from = |p: Node<'_, '_>| {
        count += 1;
        parse_line(p, format!("L{count}"), default_agent)
    };
    let mut loose: Option<Section> = None;
    for child in child_elements(body, None) {
        match child.tag_name().name() {
            "div" => {
                if let Some(prev) = loose.take() {
                    sections.push(prev);
                }
                let lines: Vec<Line> = child_elements(child, Some("p")).into_iter().map(&mut line_from).collect();
                if !lines.is_empty() {
                    let song_part = child.attribute("songPart").or_else(|| child.attribute("song-part")).map(str::to_string);
                    sections.push(Section { song_part, lines });
                }
            }
            "p" => {
                let line = line_from(child);
                loose.get_or_insert_with(|| Section { song_part: None, lines: Vec::new() }).lines.push(line);
            }
            _ => {}
        }
    }
    if let Some(prev) = loose {
        sections.push(prev);
    }
    sections
}

pub fn parse_ttml(xml: &str) -> Result<LyricsDoc> {
    let dom = match Document::parse(xml) {
        Ok(d) => d,
        Err(e) => bail!("Invalid TTML: {e}"),
    };
    let root = dom.root_element();
    if root.tag_name().name() != "tt" {
        bail!("Invalid TTML: not a well-formed <tt> document");
    }
    let head = child_elements(root, Some("head")).into_iter().next();
    let metadata = head.and_then(|h| child_elements(h, Some("metadata")).into_iter().next());
    let (mut agents, songwriters, info, extra_metadata) = parse_metadata(xml, metadata);
    let default_agent = agents.first().map_or("v1", |a| a.id.as_str()).to_string();
    let body = child_elements(root, Some("body")).into_iter().next();
    let sections = body.map(|b| parse_sections(b, &default_agent)).unwrap_or_default();

    for section in &sections {
        for line in &section.lines {
            if !agents.iter().any(|a| a.id == line.agent) {
                agents.push(Agent { id: line.agent.clone(), kind: AgentType::Person, name: None });
            }
        }
    }

    let mut doc = LyricsDoc {
        language: root.attribute("lang").unwrap_or("").to_string(),
        timing: Timing::None,
        agents,
        sections,
        songwriters,
        info,
        extra_metadata,
    };
    doc.timing = doc_timing(&doc);
    Ok(doc)
}

// ---- serializing ----

fn escape_text(s: &str) -> String {
    let mut out = String::with_capacity(s.len());
    for ch in s.chars() {
        match ch {
            '&' => out.push_str("&amp;"),
            '<' => out.push_str("&lt;"),
            '>' => out.push_str("&gt;"),
            _ => out.push(ch),
        }
    }
    out
}

fn escape_attr(s: &str) -> String {
    let mut out = String::with_capacity(s.len());
    for ch in s.chars() {
        match ch {
            '&' => out.push_str("&amp;"),
            '<' => out.push_str("&lt;"),
            '>' => out.push_str("&gt;"),
            '"' => out.push_str("&quot;"),
            _ => out.push(ch),
        }
    }
    out
}

fn fmt_attrs(pairs: &[(&str, Option<String>)]) -> String {
    let mut out = String::new();
    for (k, v) in pairs {
        if let Some(val) = v {
            out.push(' ');
            out.push_str(k);
            out.push_str("=\"");
            out.push_str(&escape_attr(val));
            out.push('"');
        }
    }
    out
}

fn time_or_none(t: Option<Seconds>) -> Option<String> {
    t.map(format_time)
}

fn span_xml(word: &Word) -> String {
    let attrs = fmt_attrs(&[("begin", time_or_none(word.begin)), ("end", time_or_none(word.end))]);
    format!("<span{attrs}>{}</span>", escape_text(&word.text))
}

/// Whitespace between spans is meaningful, so it is emitted exactly where `space_after` says.
fn group_xml(words: &[Word], timed: bool) -> String {
    if !timed {
        return escape_text(&words_to_text(words));
    }
    let mut out = String::new();
    for (i, w) in words.iter().enumerate() {
        out.push_str(&span_xml(w));
        if w.space_after && i + 1 < words.len() {
            out.push(' ');
        }
    }
    out
}

fn line_xml(line: &Line, key: &str) -> String {
    let timed = line.words.iter().chain(&line.background).any(|w| w.begin.is_some() || w.end.is_some());
    let bg_first = bg_comes_first(&line.words, &line.background);
    let main = group_xml(&line.words, timed);
    let bg = if line.background.is_empty() {
        String::new()
    } else {
        format!("<span ttm:role=\"x-bg\">{}</span>", group_xml(&line.background, timed))
    };
    let (first, second) = if bg_first { (&bg, &main) } else { (&main, &bg) };
    let first_words = if bg_first { &line.background } else { &line.words };
    let gap = if first_words.last().is_some_and(|w| w.space_after) && !first.is_empty() && !second.is_empty() {
        " "
    } else {
        ""
    };
    let open = fmt_attrs(&[
        ("begin", time_or_none(line_begin(line))),
        ("end", time_or_none(line_end(line))),
        ("itunes:key", Some(key.to_string())),
        ("ttm:agent", Some(line.agent.clone())),
    ]);
    format!("<p{open}>{first}{gap}{second}</p>")
}

fn extent(lines: &[Line]) -> (Option<Seconds>, Option<Seconds>) {
    let begin = lines.iter().filter_map(line_begin).reduce(f64::min);
    let end = lines.iter().filter_map(line_end).reduce(f64::max);
    (begin, end)
}

fn agent_xml(agent: &Agent) -> String {
    let kind = match agent.kind {
        AgentType::Person => "person",
        AgentType::Group => "group",
        AgentType::Other => "other",
    };
    let open = format!("<ttm:agent type=\"{kind}\" xml:id=\"{}\"", escape_attr(&agent.id));
    match &agent.name {
        None => format!("{open}/>"),
        Some(name) => format!("{open}><ttm:name type=\"full\">{}</ttm:name></ttm:agent>", escape_text(name)),
    }
}

fn info_xml(info: &SongInfo) -> String {
    let meta = |key: &str, value: &str| {
        let v = value.trim();
        if v.is_empty() {
            String::new()
        } else {
            format!("<amll:meta key=\"{key}\" value=\"{}\"/>", escape_attr(v))
        }
    };
    let mut out = String::new();
    let title = info.title.trim();
    if !title.is_empty() {
        out.push_str(&format!("<ttm:title>{}</ttm:title>", escape_text(title)));
    }
    out.push_str(&meta(AMLL_TITLE, &info.title));
    for a in &info.artists {
        out.push_str(&meta(AMLL_ARTISTS, a));
    }
    out.push_str(&meta(AMLL_ALBUM, &info.album));
    out.push_str(&meta(AMLL_ISRC, &info.isrc));
    out
}

fn extra_xml(doc: &LyricsDoc, metadata: String) -> String {
    static RE_ITUNES_OPEN: OnceLock<Regex> = OnceLock::new();
    let names: Vec<&str> = doc.songwriters.iter().map(String::as_str).filter(|s| !s.trim().is_empty()).collect();
    if names.is_empty() {
        return metadata;
    }
    let sw_inner: String = names.iter().map(|n| format!("<songwriter>{}</songwriter>", escape_text(n))).collect();
    let songwriters = format!("<songwriters>{sw_inner}</songwriters>");
    let re = RE_ITUNES_OPEN.get_or_init(|| Regex::new(r"<iTunesMetadata\b[^>]*[^/]>").unwrap());
    match re.find(&metadata) {
        None => format!("{metadata}<iTunesMetadata xmlns=\"{NS_ITUNES}\">{songwriters}</iTunesMetadata>"),
        Some(m) => format!("{}{}{}", &metadata[..m.end()], songwriters, &metadata[m.end()..]),
    }
}

/// Points the translations and transliterations in `metadata` at the lines' new `keys`, by their old ones.
/// Those of lines that are gone go too.
fn follow_lines(metadata: &str, keys: &HashMap<String, String>) -> String {
    static RE_TEXT: OnceLock<Regex> = OnceLock::new();
    let re = RE_TEXT.get_or_init(|| {
        Regex::new(r#"(?s)(<(?:\w+:)?text\b[^>]*?\sfor\s*=\s*["'])([^"']*)(["'][^>]*?(?:/>|>.*?</(?:\w+:)?text\s*>))"#).unwrap()
    });
    re.replace_all(metadata, |c: &Captures<'_>| match keys.get(&c[2]) {
        Some(key) => format!("{}{key}{}", &c[1], &c[3]),
        None => String::new(),
    })
    .into_owned()
}

/// Compact single-line output like Apple's files. Never indents inside `<p>`.
pub fn serialize_ttml(doc: &LyricsDoc) -> String {
    let sections: Vec<Section> = doc
        .sections
        .iter()
        .map(|s| Section {
            song_part: s.song_part.clone(),
            lines: s.lines.iter().filter(|l| !is_empty_line(l)).cloned().collect(),
        })
        .filter(|s| !s.lines.is_empty())
        .collect();
    let lines: Vec<Line> = sections.iter().flat_map(|s| s.lines.iter().cloned()).collect();

    let mut agents = doc.agents.clone();
    for line in &lines {
        if !agents.iter().any(|a| a.id == line.agent) {
            agents.push(Agent { id: line.agent.clone(), kind: AgentType::Person, name: None });
        }
    }

    let mut n = 0usize;
    let mut keys = HashMap::new();
    let mut divs = String::new();
    for s in &sections {
        let (begin, end) = extent(&s.lines);
        let open = fmt_attrs(&[
            ("begin", time_or_none(begin)),
            ("end", time_or_none(end)),
            ("itunes:songPart", s.song_part.clone()),
        ]);
        divs.push_str("<div");
        divs.push_str(&open);
        divs.push('>');
        for l in &s.lines {
            n += 1;
            let key = format!("L{n}");
            divs.push_str(&line_xml(l, &key));
            keys.entry(escape_attr(&l.id)).or_insert(key);
        }
        divs.push_str("</div>");
    }

    let (_, dur) = extent(&lines);
    let timing = match doc_timing(doc) {
        Timing::Word => "Word",
        Timing::Line => "Line",
        Timing::None => "None",
    };
    let root = fmt_attrs(&[
        ("xmlns", Some(NS_TTML.to_string())),
        ("xmlns:itunes", Some(NS_ITUNES.to_string())),
        ("xmlns:ttm", Some(NS_TTM.to_string())),
        ("xmlns:amll", (!doc.info.is_empty()).then(|| NS_AMLL.to_string())),
        ("itunes:timing", Some(timing.to_string())),
        ("xml:lang", (!doc.language.is_empty()).then(|| doc.language.clone())),
    ]);
    let agents_xml: String = agents.iter().map(agent_xml).collect();
    let body_attrs = fmt_attrs(&[("dur", time_or_none(dur))]);
    format!(
        "<tt{root}><head><metadata>{}{agents_xml}{}</metadata></head><body{body_attrs}>{divs}</body></tt>",
        info_xml(&doc.info),
        extra_xml(doc, follow_lines(&doc.extra_metadata, &keys))
    )
}
