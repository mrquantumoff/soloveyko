use std::collections::{HashMap, HashSet};
use std::sync::OnceLock;

use anyhow::{Result, bail};
use regex::Regex;
use serde::{Deserialize, Serialize};

use crate::aligner::WordTime;
use crate::sync::{LineText, LineTimes};

use super::model::{
    Agent, AgentType, LOW_CONFIDENCE, Lane, Line, LyricsDoc, LyricsFormat, Seconds, Section, SongInfo, Timing, Word,
};
use super::plain::parse_line;

pub fn round3(n: f64) -> f64 {
    (n * 1000.0).round() / 1000.0
}

pub fn clamp_time(t: Seconds) -> Seconds {
    round3(t).max(0.0)
}

pub fn lane_words(line: &Line, lane: Lane) -> &[Word] {
    match lane {
        Lane::Main => &line.words,
        Lane::Bg => &line.background,
    }
}

pub fn lane_words_mut(line: &mut Line, lane: Lane) -> &mut Vec<Word> {
    match lane {
        Lane::Main => &mut line.words,
        Lane::Bg => &mut line.background,
    }
}

pub fn line_begin(line: &Line) -> Option<Seconds> {
    line.words.iter().chain(&line.background).filter_map(|w| w.begin).reduce(f64::min).or(line.begin)
}

pub fn line_end(line: &Line) -> Option<Seconds> {
    line.words.iter().chain(&line.background).filter_map(|w| w.end).reduce(f64::max).or(line.end)
}

pub fn is_empty_line(line: &Line) -> bool {
    line.words.is_empty() && line.background.is_empty()
}

fn is_fully_timed(line: &Line) -> bool {
    line.words.iter().chain(&line.background).all(|w| w.begin.is_some() && w.end.is_some())
}

pub fn doc_timing(doc: &LyricsDoc) -> Timing {
    let lines: Vec<&Line> = doc.sections.iter().flat_map(|s| &s.lines).filter(|l| !is_empty_line(l)).collect();
    if lines.is_empty() {
        return Timing::None;
    }
    if lines.iter().all(|l| is_fully_timed(l)) {
        return Timing::Word;
    }
    if lines.iter().all(|l| line_begin(l).is_some()) {
        return Timing::Line;
    }
    Timing::None
}

/// Builds a doc from importer output: assigns `L1..Ln` ids in order, adds agent `v1`, derives timing.
pub fn new_doc(language: &str, mut sections: Vec<Section>) -> LyricsDoc {
    let mut n = 0usize;
    for section in &mut sections {
        for line in &mut section.lines {
            n += 1;
            line.id = format!("L{n}");
        }
    }
    let mut doc = LyricsDoc {
        language: language.to_string(),
        timing: Timing::None,
        agents: vec![Agent { id: "v1".to_string(), kind: AgentType::Person, name: None }],
        sections,
        songwriters: Vec::new(),
        info: SongInfo::default(),
        extra_metadata: String::new(),
    };
    doc.timing = doc_timing(&doc);
    doc
}

pub fn all_lines(doc: &LyricsDoc) -> Vec<&Line> {
    doc.sections.iter().flat_map(|s| s.lines.iter()).collect()
}

pub fn all_lines_mut(doc: &mut LyricsDoc) -> Vec<&mut Line> {
    doc.sections.iter_mut().flat_map(|s| s.lines.iter_mut()).collect()
}

pub fn find_line<'a>(doc: &'a LyricsDoc, id: &str) -> Option<&'a Line> {
    doc.sections.iter().flat_map(|s| &s.lines).find(|l| l.id == id)
}

pub fn find_line_mut<'a>(doc: &'a mut LyricsDoc, id: &str) -> Option<&'a mut Line> {
    doc.sections.iter_mut().flat_map(|s| &mut s.lines).find(|l| l.id == id)
}

pub fn locate_line(doc: &LyricsDoc, id: &str) -> Option<(usize, usize)> {
    for (s, section) in doc.sections.iter().enumerate() {
        if let Some(i) = section.lines.iter().position(|l| l.id == id) {
            return Some((s, i));
        }
    }
    None
}

pub fn fresh_line_id(doc: &LyricsDoc, extra_taken: Option<&HashSet<String>>) -> String {
    let mut taken: HashSet<String> = doc.sections.iter().flat_map(|s| &s.lines).map(|l| l.id.clone()).collect();
    if let Some(extra) = extra_taken {
        taken.extend(extra.iter().cloned());
    }
    let mut n = taken.len() + 1;
    // A deleted line's translation still goes by its id.
    while taken.contains(&format!("L{n}")) || doc.extra_metadata.contains(&format!("\"L{n}\"")) {
        n += 1;
    }
    format!("L{n}")
}

pub fn dedupe_line_ids(doc: &mut LyricsDoc) {
    let ids: Vec<String> = doc.sections.iter().flat_map(|s| &s.lines).map(|l| l.id.clone()).collect();
    let unique: HashSet<&String> = ids.iter().collect();
    if unique.len() == ids.len() && !ids.iter().any(String::is_empty) {
        return;
    }
    let mut pool: HashSet<String> = ids.into_iter().collect();
    let mut taken = HashSet::new();
    for section in &mut doc.sections {
        for line in &mut section.lines {
            if line.id.is_empty() || taken.contains(&line.id) {
                let mut n = pool.len() + 1;
                while pool.contains(&format!("L{n}")) || taken.contains(&format!("L{n}")) {
                    n += 1;
                }
                let id = format!("L{n}");
                pool.insert(id.clone());
                line.id = id;
            }
            taken.insert(line.id.clone());
        }
    }
}

/// Makes each word start where the one before it ends, so no two words overlap. A word that sits inside the
/// one before it cuts that one short instead. Returns whether any time changed.
pub fn snap_overlaps(words: &mut [Word]) -> bool {
    let mut changed = false;
    let mut prev_idx: Option<usize> = None;
    for i in 0..words.len() {
        let (Some(b), Some(e)) = (words[i].begin, words[i].end) else { continue };
        if let Some(p) = prev_idx {
            let pb = words[p].begin.unwrap();
            let pe = words[p].end.unwrap();
            if b < pe {
                if e > pe {
                    words[i].begin = Some(pe);
                    changed = true;
                } else if b >= pb {
                    words[p].end = Some(b);
                    changed = true;
                }
            }
        }
        prev_idx = Some(i);
    }
    changed
}

pub fn snap_all(doc: &mut LyricsDoc) -> bool {
    let mut changed = false;
    for section in &mut doc.sections {
        for line in &mut section.lines {
            changed = snap_overlaps(&mut line.words) || changed;
            changed = snap_overlaps(&mut line.background) || changed;
        }
    }
    changed
}

/// For each word, whether it starts before the timed word ahead of it ends: what snapping can't fix, a word dragged out of order.
pub fn overlapping(words: &[Word]) -> Vec<bool> {
    let mut prev_end = f64::NEG_INFINITY;
    words
        .iter()
        .map(|w| {
            let (Some(b), Some(e)) = (w.begin, w.end) else { return false };
            let bad = b < prev_end;
            prev_end = e;
            bad
        })
        .collect()
}

pub fn sync_line_times(doc: &mut LyricsDoc) -> bool {
    let mut changed = false;
    for section in &mut doc.sections {
        for line in &mut section.lines {
            let (begin, end) = (line_begin(line), line_end(line));
            if line.begin != begin || line.end != end {
                line.begin = begin;
                line.end = end;
                changed = true;
            }
        }
    }
    changed
}

pub fn settle(doc: &mut LyricsDoc) {
    dedupe_line_ids(doc);
    snap_all(doc);
    sync_line_times(doc);
    doc.timing = doc_timing(doc);
}

fn normalize_word_for_match(text: &str) -> String {
    static RE_PUNCT: OnceLock<Regex> = OnceLock::new();
    let re = RE_PUNCT.get_or_init(|| Regex::new(r"[\p{P}\p{S}]").unwrap());
    re.replace_all(&text.to_lowercase(), "").trim().to_string()
}

/// Maps each new word index to the old index whose timing it should inherit.
pub fn match_words(before: &[&str], after: &[&str]) -> Vec<Option<usize>> {
    let a: Vec<String> = before.iter().map(|s| normalize_word_for_match(s)).collect();
    let b: Vec<String> = after.iter().map(|s| normalize_word_for_match(s)).collect();
    let mut lcs = vec![vec![0usize; b.len() + 1]; a.len() + 1];
    for i in (0..a.len()).rev() {
        for j in (0..b.len()).rev() {
            lcs[i][j] = if a[i] == b[j] { lcs[i + 1][j + 1] + 1 } else { lcs[i + 1][j].max(lcs[i][j + 1]) };
        }
    }
    let mut map = vec![None; b.len()];
    let mut pairs = Vec::new();
    let (mut i, mut j) = (0usize, 0usize);
    while i < a.len() && j < b.len() {
        if a[i] == b[j] {
            pairs.push((i, j));
            i += 1;
            j += 1;
        } else if lcs[i + 1][j] >= lcs[i][j + 1] {
            i += 1;
        } else {
            j += 1;
        }
    }
    let mut prev_i = -1isize;
    let mut prev_j = -1isize;
    pairs.push((a.len(), b.len()));
    for (ci, cj) in pairs {
        let ii = ci as isize;
        let jj = cj as isize;
        if ii - prev_i == jj - prev_j {
            for k in 1..(ii - prev_i) {
                map[(prev_j + k) as usize] = Some((prev_i + k) as usize);
            }
        }
        if cj < b.len() {
            map[cj] = Some(ci);
        }
        prev_i = ii;
        prev_j = jj;
    }
    map
}

fn first_begin_or_inf(words: &[Word]) -> f64 {
    words.iter().filter_map(|w| w.begin).fold(f64::INFINITY, f64::min)
}

/// Converts document lines into alignment inputs, matching the editor's `alignLines`.
pub fn align_lines_input(doc: &LyricsDoc, line_ids: Option<&[String]>) -> Vec<(String, LineText)> {
    let picked = |l: &Line| line_ids.is_none_or(|ids| ids.iter().any(|id| id == &l.id));
    let lines: Vec<&Line> = all_lines(doc).into_iter().filter(|l| !is_empty_line(l)).collect();
    lines
        .iter()
        .enumerate()
        .filter(|(_, l)| picked(l))
        .map(|(i, l)| {
            let until = lines[i + 1..].iter().take_while(|l| !picked(l)).find_map(|l| line_begin(l));
            let words = l.words.iter().map(|w| w.text.clone()).collect();
            let background = l.background.iter().map(|w| w.text.clone()).collect();
            let background_first = first_begin_or_inf(&l.background) < first_begin_or_inf(&l.words);
            (l.id.clone(), LineText { words, background, groups: Vec::new(), background_first, begin: l.given_begin, until })
        })
        .collect()
}

const REALIGN_MARGIN: Seconds = 0.5;

/// The window to re-align selected lines in: from the previous timed line's end to the next timed line's begin.
pub fn realign_range(doc: &LyricsDoc, line_ids: &[String], duration: Seconds) -> (Seconds, Seconds) {
    let lines = all_lines(doc);
    let picked: Vec<usize> = lines.iter().enumerate().filter_map(|(i, l)| line_ids.iter().any(|id| id == &l.id).then_some(i)).collect();
    if picked.is_empty() {
        return (0.0, duration);
    }
    let first = *picked.iter().min().unwrap();
    let last = *picked.iter().max().unwrap();
    let prev_end = lines[..first].iter().filter_map(|l| line_end(l)).next_back().unwrap_or(0.0);
    let next_begin = lines[last + 1..].iter().find_map(|l| line_begin(l)).unwrap_or(duration);
    let mut from = prev_end;
    let mut to = next_begin;
    for &idx in &picked {
        if let Some(b) = line_begin(lines[idx]) {
            from = from.min(b - REALIGN_MARGIN);
        }
        if let Some(e) = line_end(lines[idx]) {
            to = to.max(e + REALIGN_MARGIN);
        }
    }
    (from.max(0.0), to.min(duration))
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct FlaggedWord {
    pub line_id: String,
    pub lane: Lane,
    pub index: usize,
    pub text: String,
    pub start: Seconds,
    pub end: Seconds,
    pub confidence: f32,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct ApplyAlignedReport {
    pub timed_words: usize,
    pub total_words: usize,
    pub untimed_words: usize,
    pub overlaps: usize,
    pub low_confidence: Vec<FlaggedWord>,
}

fn apply_word_times(words: &mut [Word], times: &[Option<WordTime>]) {
    for (word, t) in words.iter_mut().zip(times) {
        if let Some(wt) = t {
            word.begin = Some(clamp_time(wt.start));
            word.end = Some(clamp_time(wt.end.max(wt.start)));
        } else {
            word.begin = None;
            word.end = None;
        }
    }
}

pub fn apply_aligned(doc: &mut LyricsDoc, aligned: &[(String, LineTimes)]) -> ApplyAlignedReport {
    let mut low_confidence = Vec::new();
    for (id, times) in aligned {
        let Some(line) = find_line_mut(doc, id) else { continue };
        if times.words.len() != line.words.len() || times.background.len() != line.background.len() {
            continue;
        }
        apply_word_times(&mut line.words, &times.words);
        apply_word_times(&mut line.background, &times.background);
        for (lane, words, wt_list) in [
            (Lane::Main, &line.words, &times.words),
            (Lane::Bg, &line.background, &times.background),
        ] {
            for (index, (word, wt)) in words.iter().zip(wt_list).enumerate() {
                if let (Some(wt), Some(start), Some(end)) = (wt, word.begin, word.end)
                    && wt.confidence < LOW_CONFIDENCE
                {
                    low_confidence.push(FlaggedWord {
                        line_id: id.clone(),
                        lane,
                        index,
                        text: word.text.clone(),
                        start,
                        end,
                        confidence: wt.confidence,
                    });
                }
            }
        }
    }
    settle(doc);

    let lines = all_lines(doc);
    let total_words: usize = lines.iter().map(|l| l.words.len() + l.background.len()).sum();
    let timed_words: usize = lines
        .iter()
        .flat_map(|l| l.words.iter().chain(&l.background))
        .filter(|w| w.begin.is_some() && w.end.is_some())
        .count();
    let overlaps: usize = lines
        .iter()
        .flat_map(|l| overlapping(&l.words).into_iter().chain(overlapping(&l.background)))
        .filter(|&b| b)
        .count();

    ApplyAlignedReport {
        timed_words,
        total_words,
        untimed_words: total_words.saturating_sub(timed_words),
        overlaps,
        low_confidence,
    }
}

#[derive(Debug, Clone, PartialEq, Deserialize, Serialize)]
#[serde(tag = "op", rename_all = "snake_case")]
pub enum EditOp {
    SetLanguage {
        language: String,
    },
    SetSongInfo {
        title: Option<String>,
        artists: Option<Vec<String>>,
        album: Option<String>,
        isrc: Option<String>,
        songwriters: Option<Vec<String>>,
        agents: Option<Vec<Agent>>,
    },
    EditLine {
        #[serde(alias = "lineId")]
        line_id: String,
        text: String,
    },
    SetWordTime {
        #[serde(alias = "lineId")]
        line_id: String,
        lane: Lane,
        index: usize,
        begin: Option<Seconds>,
        end: Option<Seconds>,
    },
    Offset {
        delta: Seconds,
        #[serde(alias = "lineIds")]
        line_ids: Option<Vec<String>>,
    },
    FillGaps {
        #[serde(alias = "maxGap")]
        max_gap: Seconds,
    },
    SnapOverlaps,
    SplitLine {
        #[serde(alias = "lineId")]
        line_id: String,
        at: usize,
    },
    MergeNext {
        #[serde(alias = "lineId")]
        line_id: String,
    },
    /// After one line or before another. With neither, at the end. Several in one go keep their order.
    InsertLine {
        #[serde(default)]
        after: Option<String>,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        before: Option<String>,
        text: String,
    },
    DeleteLine {
        #[serde(alias = "lineId")]
        line_id: String,
    },
    SetSongPart {
        section: usize,
        #[serde(alias = "songPart")]
        song_part: Option<String>,
    },
    SetAgent {
        #[serde(alias = "lineIds")]
        line_ids: Vec<String>,
        agent: String,
    },
    /// Trades the lines of the first and the second singer.
    SwapSingers,
}

/// What lyrics call the first and the second singer.
pub const SINGERS: [&str; 2] = ["v1", "v2"];

/// Makes sure the lyrics know the singer `id`.
pub fn add_singer(doc: &mut LyricsDoc, id: &str) {
    if !doc.agents.iter().any(|a| a.id == id) {
        doc.agents.push(Agent { id: id.to_string(), kind: AgentType::Person, name: None });
    }
}

/// Gives lines to the first (0) or second (1) singer, by line id. Returns whether any line changed hands.
pub fn label_singers(doc: &mut LyricsDoc, labels: &[(String, usize)]) -> bool {
    let labels: HashMap<&str, usize> = labels.iter().map(|(id, singer)| (id.as_str(), *singer)).collect();
    let mut changed = false;
    for line in all_lines_mut(doc) {
        let Some(singer) = labels.get(line.id.as_str()).map(|s| SINGERS[*s]).filter(|s| *s != line.agent) else { continue };
        line.agent = singer.into();
        changed = true;
    }
    if changed {
        SINGERS.iter().filter(|s| labels.values().any(|l| SINGERS[*l] == **s)).for_each(|s| add_singer(doc, s));
    }
    changed
}

/// Trades the lines of the first and the second singer. Their names stay, as those were never mixed up with the
/// voices. Returns whether any line changed hands.
pub fn swap_singers(doc: &mut LyricsDoc) -> bool {
    let mut changed = false;
    for line in all_lines_mut(doc) {
        let Some(at) = SINGERS.iter().position(|s| *s == line.agent) else { continue };
        line.agent = SINGERS[1 - at].into();
        changed = true;
    }
    if changed {
        SINGERS.iter().for_each(|s| add_singer(doc, s));
    }
    changed
}

fn shift(t: Option<Seconds>, delta: Seconds) -> Option<Seconds> {
    t.map(|v| clamp_time(v + delta))
}

pub(super) fn shift_line(line: &mut Line, delta: Seconds) {
    line.begin = shift(line.begin, delta);
    line.end = shift(line.end, delta);
    line.given_begin = shift(line.given_begin, delta);
    for w in line.words.iter_mut().chain(&mut line.background) {
        w.begin = shift(w.begin, delta);
        w.end = shift(w.end, delta);
    }
}

fn retokenize(old: &[Word], mut fresh: Vec<Word>) -> Vec<Word> {
    let old_texts: Vec<&str> = old.iter().map(|w| w.text.as_str()).collect();
    let new_texts: Vec<&str> = fresh.iter().map(|w| w.text.as_str()).collect();
    let map = match_words(&old_texts, &new_texts);
    for (i, w) in fresh.iter_mut().enumerate() {
        if let Some(Some(from)) = map.get(i) {
            w.begin = old[*from].begin;
            w.end = old[*from].end;
        }
    }
    fresh
}

pub fn apply_edits(doc: &mut LyricsDoc, ops: &[EditOp]) -> Result<usize> {
    let mut applied = 0usize;
    // A new line never takes the id of a deleted one.
    let ids: HashSet<String> = all_lines(doc).iter().map(|l| l.id.clone()).collect();
    // The last new line after each line.
    let mut followed: HashMap<&str, String> = HashMap::new();
    for op in ops {
        match op {
            EditOp::SetLanguage { language } => {
                doc.language = language.clone();
                applied += 1;
            }
            EditOp::SetSongInfo { title, artists, album, isrc, songwriters, agents } => {
                if let Some(t) = title {
                    doc.info.title = t.clone();
                }
                if let Some(a) = artists {
                    doc.info.artists = a.clone();
                }
                if let Some(al) = album {
                    doc.info.album = al.clone();
                }
                if let Some(i) = isrc {
                    doc.info.isrc = i.clone();
                }
                if let Some(sw) = songwriters {
                    doc.songwriters = sw.clone();
                }
                if let Some(ag) = agents {
                    doc.agents = ag.clone();
                }
                applied += 1;
            }
            EditOp::EditLine { line_id, text } => {
                let Some(line) = find_line_mut(doc, line_id) else {
                    bail!("line {line_id} not found");
                };
                let parsed = parse_line(text);
                // The line is still sung then, whatever its words say now.
                (line.begin, line.end) = (line_begin(line), line_end(line));
                line.words = retokenize(&line.words, parsed.words);
                line.background = retokenize(&line.background, parsed.background);
                applied += 1;
            }
            EditOp::SetWordTime { line_id, lane, index, begin, end } => {
                let Some(line) = find_line_mut(doc, line_id) else {
                    bail!("line {line_id} not found");
                };
                let words = lane_words_mut(line, *lane);
                let Some(word) = words.get_mut(*index) else {
                    bail!("word index {index} out of range for line {line_id}");
                };
                if let Some(b) = begin {
                    let b = clamp_time(*b);
                    word.begin = Some(word.end.map_or(b, |e| b.min(e)));
                }
                if let Some(e) = end {
                    let e = clamp_time(*e);
                    word.end = Some(word.begin.map_or(e, |b| e.max(b)));
                }
                applied += 1;
            }
            EditOp::Offset { delta, line_ids } => {
                for line in all_lines_mut(doc) {
                    if line_ids.as_ref().is_some_and(|ids| !ids.iter().any(|id| id == &line.id)) {
                        continue;
                    }
                    shift_line(line, *delta);
                }
                applied += 1;
            }
            EditOp::FillGaps { max_gap } => {
                for line in all_lines_mut(doc) {
                    for lane in Lane::ALL {
                        let words = lane_words_mut(line, lane);
                        for i in 0..words.len().saturating_sub(1) {
                            let next_begin = words[i + 1].begin;
                            if let (Some(end), Some(nb)) = (words[i].end, next_begin) {
                                let gap = nb - end;
                                if gap > 0.0 && gap < *max_gap {
                                    words[i].end = Some(nb);
                                }
                            }
                        }
                    }
                }
                applied += 1;
            }
            EditOp::SnapOverlaps => {
                snap_all(doc);
                applied += 1;
            }
            EditOp::SplitLine { line_id, at } => {
                let Some((sec_idx, line_idx)) = locate_line(doc, line_id) else {
                    bail!("line {line_id} not found");
                };
                let new_id = fresh_line_id(doc, Some(&ids));
                let lines = &mut doc.sections[sec_idx].lines;
                let line = &mut lines[line_idx];
                if *at == 0 || *at >= line.words.len() {
                    bail!("split index {at} out of range for line {line_id}");
                }
                let split_time = line.words[*at].begin;
                let moves_bg = |w: &Word| split_time.is_some() && w.begin.is_some() && w.begin >= split_time;
                let mut bg_keep = Vec::new();
                let mut bg_move = Vec::new();
                for w in line.background.drain(..) {
                    if moves_bg(&w) {
                        bg_move.push(w);
                    } else {
                        bg_keep.push(w);
                    }
                }
                let tail_words = line.words.split_off(*at);
                let tail = Line {
                    id: new_id,
                    agent: line.agent.clone(),
                    words: tail_words,
                    background: bg_move,
                    begin: None,
                    end: None,
                    given_begin: None,
                };
                line.background = bg_keep;
                if let Some(last) = line.words.last_mut() {
                    last.space_after = !line.background.is_empty();
                }
                lines.insert(line_idx + 1, tail);
                applied += 1;
            }
            EditOp::MergeNext { line_id } => {
                let ids: Vec<String> = all_lines(doc).into_iter().map(|l| l.id.clone()).collect();
                let Some(pos) = ids.iter().position(|id| id == line_id) else {
                    bail!("line {line_id} not found");
                };
                let Some(next_id) = ids.get(pos + 1).cloned() else {
                    bail!("line {line_id} has no following line");
                };
                let Some((ns, ni)) = locate_line(doc, &next_id) else {
                    bail!("next line {next_id} not found");
                };
                let next = doc.sections[ns].lines.remove(ni);
                if doc.sections[ns].lines.is_empty() {
                    doc.sections.remove(ns);
                }
                let line = find_line_mut(doc, line_id).expect("line exists");
                if let Some(last) = line.words.last_mut()
                    && !next.words.is_empty()
                {
                    last.space_after = true;
                }
                if let Some(last) = line.background.last_mut()
                    && !next.background.is_empty()
                {
                    last.space_after = true;
                }
                line.words.extend(next.words);
                line.background.extend(next.background);
                line.begin = line.begin.or(next.begin);
                line.end = next.end.or(line.end);
                applied += 1;
            }
            EditOp::InsertLine { after, before, text } => {
                let id = fresh_line_id(doc, Some(&ids));
                let last = after.as_deref().and_then(|a| followed.get(a)).filter(|l| locate_line(doc, l).is_some());
                let next_to = last.map(String::as_str).or(after.as_deref()).or(before.as_deref());
                let loc = next_to.and_then(|l| locate_line(doc, l));
                if let (Some(line), None) = (next_to, loc) {
                    bail!("line {line} not found");
                }
                if doc.sections.is_empty() {
                    doc.sections.push(Section { song_part: None, lines: Vec::new() });
                }
                let sec_idx = loc.map_or(doc.sections.len() - 1, |(s, _)| s);
                let default_agent = doc.agents.first().map_or("v1", |a| a.id.as_str()).to_string();
                let section = &mut doc.sections[sec_idx];
                let neighbour_agent = loc
                    .and_then(|(_, i)| section.lines.get(i))
                    .or_else(|| section.lines.last())
                    .map_or(default_agent, |l| l.agent.clone());
                let mut line = parse_line(text);
                line.id = id;
                line.agent = neighbour_agent;
                let insert_at = loc.map_or(section.lines.len(), |(_, i)| i + usize::from(after.is_some()));
                if let Some(after) = after {
                    followed.insert(after, line.id.clone());
                }
                section.lines.insert(insert_at, line);
                applied += 1;
            }
            EditOp::DeleteLine { line_id } => {
                let Some((s, i)) = locate_line(doc, line_id) else {
                    bail!("line {line_id} not found");
                };
                doc.sections[s].lines.remove(i);
                if doc.sections[s].lines.is_empty() {
                    doc.sections.remove(s);
                }
                applied += 1;
            }
            EditOp::SetSongPart { section, song_part } => {
                let Some(sec) = doc.sections.get_mut(*section) else {
                    bail!("section {section} out of range");
                };
                sec.song_part = song_part.clone();
                applied += 1;
            }
            EditOp::SetAgent { line_ids, agent } => {
                add_singer(doc, agent);
                for line in all_lines_mut(doc) {
                    if line_ids.iter().any(|id| id == &line.id) {
                        line.agent = agent.clone();
                    }
                }
                applied += 1;
            }
            EditOp::SwapSingers => applied += usize::from(swap_singers(doc)),
        }
        settle(doc);
    }
    Ok(applied)
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct OverlapIssue {
    pub line_id: String,
    pub lane: Lane,
    pub index: usize,
    pub text: String,
    pub begin: Seconds,
    pub end: Seconds,
    pub prev_end: Seconds,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct LyricsInspection {
    pub format: Option<LyricsFormat>,
    pub timing: Timing,
    pub language: String,
    pub duration: Option<Seconds>,
    pub section_count: usize,
    pub line_count: usize,
    pub empty_line_count: usize,
    pub total_words: usize,
    pub timed_words: usize,
    pub untimed_words: usize,
    pub overlap_count: usize,
    pub overlaps: Vec<OverlapIssue>,
    pub info: SongInfo,
    pub agents: Vec<Agent>,
    pub songwriters: Vec<String>,
}

pub fn inspect_doc(doc: &LyricsDoc, format: Option<LyricsFormat>) -> LyricsInspection {
    let lines = all_lines(doc);
    let empty_line_count = lines.iter().filter(|l| is_empty_line(l)).count();
    let total_words: usize = lines.iter().map(|l| l.words.len() + l.background.len()).sum();
    let timed_words: usize = lines
        .iter()
        .flat_map(|l| l.words.iter().chain(&l.background))
        .filter(|w| w.begin.is_some() && w.end.is_some())
        .count();
    let duration = lines.iter().filter_map(|l| line_end(l)).reduce(f64::max);
    let mut overlaps = Vec::new();
    for line in &lines {
        for lane in Lane::ALL {
            let words = lane_words(line, lane);
            let mut prev_end = f64::NEG_INFINITY;
            for (index, w) in words.iter().enumerate() {
                if let (Some(b), Some(e)) = (w.begin, w.end) {
                    if b < prev_end {
                        overlaps.push(OverlapIssue {
                            line_id: line.id.clone(),
                            lane,
                            index,
                            text: w.text.clone(),
                            begin: b,
                            end: e,
                            prev_end,
                        });
                    }
                    prev_end = e;
                }
            }
        }
    }
    LyricsInspection {
        format,
        timing: doc_timing(doc),
        language: doc.language.clone(),
        duration,
        section_count: doc.sections.len(),
        line_count: lines.len(),
        empty_line_count,
        total_words,
        timed_words,
        untimed_words: total_words.saturating_sub(timed_words),
        overlap_count: overlaps.len(),
        overlaps,
        info: doc.info.clone(),
        agents: doc.agents.clone(),
        songwriters: doc.songwriters.clone(),
    }
}
