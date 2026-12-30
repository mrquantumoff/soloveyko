//! The open document, its selection, tap-sync state and undo history. Every change to the lyrics goes
//! through [`Editor::edit`], which keeps words from overlapping and lines spanning their words.

mod give_way;
#[cfg(test)]
mod tests;

use std::collections::{BTreeMap, HashMap, HashSet};
use std::sync::Arc;

use soloveyko_core::aligner::WordTime;
use soloveyko_core::lyrics::ops::{
    EditOp, add_singer, all_lines, all_lines_mut, apply_edits, clamp_time, doc_timing, find_line, find_line_mut, fresh_line_id, label_singers, lane_words,
    lane_words_mut, locate_line, match_words, settle, snap_all, swap_singers, sync_line_times,
};
use soloveyko_core::lyrics::plain::{line_to_text, parse_line};
use soloveyko_core::lyrics::{Agent, LOW_CONFIDENCE, Lane, Line, LyricsDoc, Seconds, Section, SongInfo, Word, WordRef};
use soloveyko_core::sync::LineTimes;

use give_way::{Span, earliest_begin, give_way};

pub const HISTORY_LIMIT: usize = 200;
/// A tap held at least this long sets the word's end on release.
pub const HOLD_THRESHOLD: Seconds = 0.3;
/// Longest end a press gives the previous word; sustained notes beyond this need a held press.
pub const MAX_AUTO_END: Seconds = 3.0;

/// Alignment confidence per word. Editor-only; never written to TTML.
pub type Confidence = HashMap<WordRef, f32>;

/// The corrections that were made, by their number, and the line each one changed, added or removed.
pub type Accepted = HashMap<usize, String>;

#[derive(Clone)]
struct Snapshot {
    doc: Arc<LyricsDoc>,
    confidence: Arc<Confidence>,
    accepted: Arc<Accepted>,
    /// For lines that were split off or merged, the line their last words were in.
    ends: Arc<HashMap<String, String>>,
}

#[derive(Debug, Clone, PartialEq)]
pub struct Tap {
    pub next: Option<WordRef>,
    last: Option<WordRef>,
    /// Time of the press still held down.
    down_at: Option<Seconds>,
    /// The last word's end came from a held press, so the next press must not overwrite it.
    last_end_fixed: bool,
}

#[derive(Debug, Clone, Default, PartialEq)]
pub struct Selection {
    /// The word the inspector and nudges act on.
    pub word: Option<WordRef>,
    /// Every selected word; dragging one of them moves them all.
    pub words: Vec<WordRef>,
    pub lines: Vec<String>,
}

impl Selection {
    fn only(word: WordRef) -> Self {
        Selection { lines: vec![word.line_id.clone()], words: vec![word.clone()], word: Some(word) }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Edge {
    Begin,
    End,
}

/// Consecutive edits that carry the same gesture fold into one undo step.
#[derive(Debug, Clone, PartialEq)]
pub enum Gesture {
    /// One press of the pointer. Its steps are measured from the document the drag started on.
    Drag(u64),
    Nudge(Edge, WordRef),
    Tap(Option<WordRef>, Seconds),
}

pub struct Editor {
    now: Snapshot,
    saved: Arc<LyricsDoc>,
    pub selection: Selection,
    past: Vec<Snapshot>,
    future: Vec<Snapshot>,
    /// The gesture that made the latest history entry.
    gesture: Option<Gesture>,
    tap: Option<Tap>,
    /// Every line id so far, so that a new line never passes for one that is gone.
    ids: HashSet<String>,
}

impl Editor {
    pub fn new(mut doc: LyricsDoc) -> Self {
        settle(&mut doc);
        let ids = all_lines(&doc).into_iter().map(|l| l.id.clone()).collect();
        let doc = Arc::new(doc);
        Editor {
            now: Snapshot { doc: doc.clone(), confidence: Arc::default(), accepted: Arc::default(), ends: Arc::default() },
            saved: doc,
            selection: Selection::default(),
            past: Vec::new(),
            future: Vec::new(),
            gesture: None,
            tap: None,
            ids,
        }
    }

    pub fn doc(&self) -> &Arc<LyricsDoc> {
        &self.now.doc
    }

    pub fn tap(&self) -> Option<&Tap> {
        self.tap.as_ref()
    }

    pub fn is_dirty(&self) -> bool {
        !Arc::ptr_eq(&self.now.doc, &self.saved)
    }

    pub fn can_undo(&self) -> bool {
        !self.past.is_empty()
    }

    pub fn can_redo(&self) -> bool {
        !self.future.is_empty()
    }

    pub fn accepted(&self) -> &Accepted {
        &self.now.accepted
    }

    /// The line a line ends in now: its last part once it was split.
    pub fn last_part(&self, line_id: &str) -> Option<&Line> {
        all_lines(self.doc()).into_iter().rev().find(|l| l.id == line_id || self.now.ends.get(&l.id).is_some_and(|end| end == line_id))
    }

    /// Another check numbers its corrections anew, and goes by the lines as they are.
    pub fn forget_accepted(&mut self) {
        for snapshot in self.past.iter_mut().chain(&mut self.future).chain([&mut self.now]) {
            (snapshot.accepted, snapshot.ends) = (Arc::default(), Arc::default());
        }
    }

    fn new_id(&mut self) -> String {
        let id = fresh_line_id(&self.now.doc, Some(&self.ids));
        self.ids.insert(id.clone());
        id
    }

    pub fn is_low_confidence(&self, word: &WordRef) -> bool {
        self.now.confidence.get(word).is_some_and(|&c| c < LOW_CONFIDENCE)
    }

    /// How sure the aligner was of a word, for words it placed.
    pub fn confidence(&self, word: &WordRef) -> Option<f32> {
        self.now.confidence.get(word).copied()
    }

    pub fn low_confidence_count(&self) -> usize {
        self.now.confidence.values().filter(|&&c| c < LOW_CONFIDENCE).count()
    }

    /// Marks `doc`, a version of the document written to disk, as the saved one.
    pub fn mark_saved(&mut self, doc: Arc<LyricsDoc>) {
        self.saved = doc;
        self.gesture = None;
    }

    /// Whether the next step of `drag` would still be measured from where the drag started.
    pub fn continues(&self, drag: u64) -> bool {
        self.gesture == Some(Gesture::Drag(drag))
    }

    pub fn select(&mut self, word: WordRef) {
        self.gesture = None;
        self.selection = Selection::only(word);
    }

    /// Selects `word` without letting go of the selected lines and words it is part of, so they can be
    /// dragged together.
    pub fn grab(&mut self, word: WordRef) {
        self.gesture = None;
        if !self.selection.words.contains(&word) {
            self.selection.words = vec![word.clone()];
        }
        self.selection.word = Some(word);
    }

    pub fn clear_selection(&mut self) {
        self.gesture = None;
        self.selection = Selection::default();
    }

    pub fn select_lines(&mut self, lines: Vec<String>) {
        self.selection.words.retain(|r| lines.contains(&r.line_id));
        self.selection.lines = lines;
    }

    pub fn select_words(&mut self, words: Vec<WordRef>, lines: Vec<String>) {
        self.gesture = None;
        let current = self.selection.word.take().filter(|w| words.contains(w));
        self.selection = Selection { word: current.or_else(|| words.first().cloned()), words, lines };
    }

    pub fn select_step(&mut self, delta: isize) {
        let mut order = word_order(self.doc());
        if order.is_empty() {
            return;
        }
        let last = order.len() - 1;
        let index = match self.selection.word.as_ref().and_then(|w| order.iter().position(|r| r == w)) {
            Some(at) => at.saturating_add_signed(delta).min(last),
            None if delta > 0 => 0,
            None => last,
        };
        self.select(order.swap_remove(index));
    }

    /// Applies `mutate` to a copy of the document and records the undo step, unless it reports no change.
    fn edit(&mut self, gesture: Option<Gesture>, mutate: impl FnOnce(&mut LyricsDoc, &mut Confidence) -> bool) -> bool {
        let folds = gesture.is_some() && gesture == self.gesture;
        // Each step of a drag is applied to the document the drag started on, so neighbours a word
        // pushed come back when it moves away again.
        let from = match (&gesture, self.past.last()) {
            (Some(Gesture::Drag(_)), Some(start)) if folds => &start.doc,
            _ => &self.now.doc,
        };
        let mut doc = LyricsDoc::clone(from);
        let mut confidence = Confidence::clone(&self.now.confidence);
        if !mutate(&mut doc, &mut confidence) {
            return false;
        }
        snap_all(&mut doc);
        sync_line_times(&mut doc);
        doc.timing = doc_timing(&doc);
        let after = Snapshot { doc: Arc::new(doc), confidence: Arc::new(confidence), accepted: self.now.accepted.clone(), ends: self.now.ends.clone() };
        let before = std::mem::replace(&mut self.now, after);
        if !folds {
            if self.past.len() == HISTORY_LIMIT {
                self.past.remove(0);
            }
            self.past.push(before);
        }
        self.future.clear();
        self.gesture = gesture;
        self.drop_stale_selection();
        true
    }

    fn drop_stale_selection(&mut self) {
        let doc = &self.now.doc;
        let Selection { word, words, lines } = &mut self.selection;
        word.take_if(|w| word_at(doc, w).is_none());
        words.retain(|w| word_at(doc, w).is_some());
        lines.retain(|id| find_line(doc, id).is_some());
    }

    pub fn undo(&mut self) {
        if let Some(snapshot) = self.past.pop() {
            self.future.push(std::mem::replace(&mut self.now, snapshot));
            self.after_restore();
        }
    }

    pub fn redo(&mut self) {
        if let Some(snapshot) = self.future.pop() {
            self.past.push(std::mem::replace(&mut self.now, snapshot));
            self.after_restore();
        }
    }

    fn after_restore(&mut self) {
        self.gesture = None;
        self.tap = None;
        self.drop_stale_selection();
    }

    pub fn set_time(&mut self, word: &WordRef, edge: Edge, time: Seconds, drag: Option<u64>) {
        self.edit(drag.map(Gesture::Drag), |doc, confidence| retime_edge(doc, confidence, word, edge, time));
    }

    /// Moves words by `delta`, measured from where the drag started when there is one.
    pub fn move_words(&mut self, words: &[WordRef], delta: Seconds, drag: Option<u64>) {
        self.edit(drag.map(Gesture::Drag), |doc, confidence| move_words(doc, confidence, words, delta));
    }

    pub fn nudge(&mut self, edge: Edge, delta: Seconds) {
        let Some(word) = self.selection.word.clone() else { return };
        self.edit(Some(Gesture::Nudge(edge, word.clone())), |doc, confidence| {
            let time = word_at(doc, &word).and_then(|w| match edge {
                Edge::Begin => w.begin,
                Edge::End => w.end,
            });
            time.is_some_and(|t| retime_edge(doc, confidence, &word, edge, t + delta))
        });
    }

    pub fn tap_start(&mut self, from: Option<WordRef>) {
        self.gesture = None;
        let next = from.or_else(|| word_order(self.doc()).into_iter().next());
        self.tap = Some(Tap { next, last: None, down_at: None, last_end_fixed: false });
    }

    pub fn tap_down(&mut self, time: Seconds) {
        let Some(tap) = self.tap.clone().filter(|t| t.down_at.is_none()) else { return };
        let current = tap.next.clone();
        self.edit(Some(Gesture::Tap(current.clone(), time)), |doc, confidence| {
            let previous = tap.last.as_ref().filter(|_| !tap.last_end_fixed).and_then(|r| word_at_mut(doc, r));
            let mut changed = false;
            if let Some(previous) = previous {
                if let Some(begin) = previous.begin {
                    previous.end = Some(auto_end(begin, time));
                }
                changed = true;
            }
            if let Some(word) = current.as_ref().and_then(|r| word_at_mut(doc, r)) {
                word.begin = Some(clamp_time(time));
                word.end = None;
                changed = true;
            }
            if let Some(current) = &current {
                confidence.remove(current);
            }
            changed
        });
        self.tap = Some(match current {
            None => Tap { last_end_fixed: true, ..tap },
            Some(current) => {
                let next = word_order(self.doc()).into_iter().skip_while(|r| *r != current).nth(1);
                self.selection = Selection::only(current.clone());
                Tap { next, last: Some(current), down_at: Some(time), last_end_fixed: false }
            }
        });
    }

    pub fn tap_up(&mut self, time: Seconds) {
        let Some(tap) = &mut self.tap else { return };
        let Some(down_at) = tap.down_at.take() else { return };
        let held = time - down_at >= HOLD_THRESHOLD;
        tap.last_end_fixed = held;
        if let (true, Some(last)) = (held, tap.last.clone()) {
            self.edit(self.gesture.clone(), |doc, _| word_at_mut(doc, &last).is_some_and(|w| set_edge(w, Edge::End, time)));
        }
    }

    pub fn tap_stop(&mut self, time: Seconds) {
        let Some(tap) = self.tap.take() else { return };
        let Some(last) = tap.last.filter(|_| !tap.last_end_fixed) else { return };
        self.edit(self.gesture.clone(), |doc, _| {
            let Some(word) = word_at_mut(doc, &last) else { return false };
            let (Some(begin), None) = (word.begin, word.end) else { return false };
            word.end = Some(auto_end(begin, time));
            true
        });
    }

    /// Stretches each word to the next one in its lane when the gap between them is shorter than `max_gap`.
    pub fn fill_gaps(&mut self, max_gap: Seconds) {
        self.edit(None, |doc, _| {
            let mut changed = false;
            for line in all_lines_mut(doc) {
                for lane in Lane::ALL {
                    let words = lane_words_mut(line, lane);
                    for i in 1..words.len() {
                        let (Some(end), Some(next)) = (words[i - 1].end, words[i].begin) else { continue };
                        if next > end && next - end < max_gap {
                            words[i - 1].end = Some(next);
                            changed = true;
                        }
                    }
                }
            }
            changed
        });
    }

    /// Shifts the given lines, or the whole song.
    pub fn offset(&mut self, delta: Seconds, lines: Option<&[String]>, drag: Option<u64>) {
        self.edit(drag.map(Gesture::Drag), |doc, _| {
            let shift = |t: &mut Option<Seconds>| *t = t.map(|t| clamp_time(t + delta));
            for line in all_lines_mut(doc) {
                if lines.is_some_and(|ids| !ids.contains(&line.id)) {
                    continue;
                }
                shift(&mut line.begin);
                shift(&mut line.end);
                shift(&mut line.given_begin);
                for word in line.words.iter_mut().chain(&mut line.background) {
                    shift(&mut word.begin);
                    shift(&mut word.end);
                }
            }
            delta != 0.0
        });
    }

    /// Writes an alignment result, skipping lines whose words changed since it was asked for.
    pub fn apply_aligned(&mut self, result: &[(String, LineTimes)]) {
        self.edit(None, |doc, confidence| {
            let mut changed = false;
            for (id, times) in result {
                let Some(line) = find_line_mut(doc, id) else { continue };
                if times.words.len() != line.words.len() || times.background.len() != line.background.len() {
                    continue;
                }
                for (lane, times) in [(Lane::Main, &times.words), (Lane::Bg, &times.background)] {
                    apply_word_times(lane_words_mut(line, lane), times);
                    for (index, time) in times.iter().enumerate() {
                        let word = WordRef { line_id: id.clone(), lane, index };
                        match time {
                            Some(t) => confidence.insert(word, t.confidence),
                            None => confidence.remove(&word),
                        };
                    }
                }
                changed = true;
            }
            changed
        });
    }

    /// Replaces a line's text. Words that stay, and corrected ones, keep their times.
    pub fn edit_line(&mut self, line_id: &str, text: &str) {
        self.edit(None, |doc, confidence| {
            let Some(line) = find_line_mut(doc, line_id) else { return false };
            if line_to_text(line) == text {
                return false;
            }
            let mut fresh = parse_line(text);
            let old = LaneConfidence::take(confidence, line);
            let main = retokenize(&line.words, &mut fresh.words, &old.main);
            let bg = retokenize(&line.background, &mut fresh.background, &old.bg);
            line.words = fresh.words;
            line.background = fresh.background;
            LaneConfidence { main, bg }.put(confidence, line_id);
            true
        });
    }

    /// Makes corrections in one step. Nothing changes when one of them has no line any more.
    pub fn correct(&mut self, corrections: &[(usize, EditOp)]) {
        let mut made = Accepted::clone(&self.now.accepted);
        let ids: Vec<String> = corrections.iter().map(|_| self.new_id()).collect();
        let corrected = self.edit(None, |doc, confidence| {
            !corrections.is_empty() && corrections.iter().zip(ids).all(|((number, edit), id)| correct(doc, confidence, edit, id).map(|line| made.insert(*number, line)).is_some())
        });
        if corrected {
            self.now.accepted = Arc::new(made);
        }
    }

    /// Takes over the lines of `written` and the language they are in, unless the lines aren't those of `old` any
    /// more. What is known about the song stays.
    pub fn replace_lyrics(&mut self, mut written: LyricsDoc, old: &LyricsDoc) -> bool {
        if self.doc().sections != old.sections {
            return false;
        }
        self.selection = Selection::default();
        self.tap = None;
        all_lines_mut(&mut written).into_iter().for_each(|line| line.id = self.new_id());
        self.edit(None, |doc, confidence| {
            doc.sections = written.sections;
            if doc.language == old.language {
                doc.language = written.language;
            }
            if doc.agents.is_empty() {
                doc.agents = written.agents;
            }
            let singer = doc.agents.first().map_or("v1".into(), |a| a.id.clone());
            all_lines_mut(doc).into_iter().for_each(|line| line.agent = singer.clone());
            confidence.clear();
            true
        })
    }

    /// Splits a line before its main word `at`, taking later backing vocals along.
    pub fn split_line(&mut self, line_id: &str, at: usize) {
        let id = self.new_id();
        let split = self.edit(None, |doc, confidence| {
            let Some((section, index)) = locate_line(doc, line_id) else { return false };
            let line = &mut doc.sections[section].lines[index];
            if at == 0 || at >= line.words.len() {
                return false;
            }
            let mut head = LaneConfidence::take(confidence, line);
            let split = line.words[at].begin;
            let background = std::mem::take(&mut line.background).into_iter().zip(std::mem::take(&mut head.bg));
            let (moved, kept): (Vec<_>, Vec<_>) = background.partition(|(w, _)| split.is_some() && w.begin >= split);
            let (tail_background, tail_bg) = moved.into_iter().unzip();
            (line.background, head.bg) = kept.into_iter().unzip();
            let tail = Line {
                id: id.clone(),
                agent: line.agent.clone(),
                words: line.words.split_off(at),
                background: tail_background,
                begin: None,
                end: None,
                given_begin: None,
            };
            line.words[at - 1].space_after = !line.background.is_empty();
            LaneConfidence { main: head.main.split_off(at), bg: tail_bg }.put(confidence, &id);
            head.put(confidence, line_id);
            doc.sections[section].lines.insert(index + 1, tail);
            true
        });
        if split {
            let ends = Arc::make_mut(&mut self.now.ends);
            let end = ends.remove(line_id).unwrap_or_else(|| line_id.into());
            ends.insert(id, end);
        }
    }

    pub fn merge_next(&mut self, line_id: &str) {
        let Some(next_id) = all_lines(self.doc()).iter().skip_while(|l| l.id != line_id).nth(1).map(|l| l.id.clone()) else { return };
        let merged = self.edit(None, |doc, confidence| {
            let Some(next) = remove_line(doc, &next_id) else { return false };
            let Some(line) = find_line_mut(doc, line_id) else { return false };
            let mut joined = LaneConfidence::take(confidence, line);
            let tail = LaneConfidence::take(confidence, &next);
            joined.main.extend(tail.main);
            joined.bg.extend(tail.bg);
            for lane in Lane::ALL {
                let words = lane_words_mut(line, lane);
                if let Some(last) = words.last_mut().filter(|_| !lane_words(&next, lane).is_empty()) {
                    last.space_after = true;
                }
                words.extend_from_slice(lane_words(&next, lane));
            }
            line.begin = line.begin.or(next.begin);
            line.end = next.end.or(line.end);
            joined.put(confidence, line_id);
            true
        });
        if merged {
            let ends = Arc::make_mut(&mut self.now.ends);
            let end = ends.remove(&next_id).unwrap_or(next_id);
            ends.insert(line_id.into(), end);
        }
    }

    /// Adds an empty line and selects it. Returns its id.
    pub fn insert_line(&mut self, after: Option<&str>) -> String {
        let id = self.new_id();
        self.edit(None, |doc, _| {
            let at = after.and_then(|id| locate_line(doc, id));
            if doc.sections.is_empty() {
                doc.sections.push(Section { song_part: None, lines: Vec::new() });
            }
            let first_agent = doc.agents.first().map_or("v1", |a| &a.id).to_string();
            let last = doc.sections.len() - 1;
            let lines = &mut doc.sections[at.map_or(last, |(s, _)| s)].lines;
            let index = at.map_or(lines.len(), |(_, i)| i + 1);
            let agent = index.checked_sub(1).and_then(|i| lines.get(i)).map_or(first_agent, |l| l.agent.clone());
            lines.insert(index, Line { id: id.clone(), agent, ..parse_line("") });
            true
        });
        self.selection = Selection { word: None, words: Vec::new(), lines: vec![id.clone()] };
        id
    }

    pub fn delete_line(&mut self, line_id: &str) {
        self.edit(None, |doc, confidence| {
            let Some(line) = remove_line(doc, line_id) else { return false };
            LaneConfidence::take(confidence, &line);
            true
        });
    }

    /// Starts a section at the line, or joins its section to the one before when it already starts one.
    pub fn toggle_section_break(&mut self, line_id: &str) {
        self.edit(None, |doc, _| match locate_line(doc, line_id) {
            None | Some((0, 0)) => false,
            Some((section, 0)) => {
                let lines = doc.sections.remove(section).lines;
                doc.sections[section - 1].lines.extend(lines);
                true
            }
            Some((section, index)) => {
                let lines = doc.sections[section].lines.split_off(index);
                doc.sections.insert(section + 1, Section { song_part: None, lines });
                true
            }
        });
    }

    pub fn set_song_part(&mut self, section: usize, song_part: Option<String>) {
        self.edit(None, |doc, _| match doc.sections.get_mut(section) {
            Some(section) if section.song_part != song_part => {
                section.song_part = song_part;
                true
            }
            _ => false,
        });
    }

    pub fn set_agent(&mut self, line_ids: &[String], agent: &str) {
        self.edit(None, |doc, _| {
            add_singer(doc, agent);
            for line in all_lines_mut(doc) {
                if line_ids.contains(&line.id) {
                    line.agent = agent.to_string();
                }
            }
            true
        });
    }

    /// Gives lines to the first (0) or second (1) singer.
    pub fn label_singers(&mut self, labels: &[(String, usize)]) {
        self.edit(None, |doc, _| label_singers(doc, labels));
    }

    pub fn swap_singers(&mut self) {
        self.edit(None, |doc, _| swap_singers(doc));
    }

    pub fn set_language(&mut self, language: &str) {
        self.edit(None, |doc, _| {
            let changed = doc.language != language;
            doc.language = language.to_string();
            changed
        });
    }

    pub fn set_song_info(&mut self, info: SongInfo, songwriters: Vec<String>, mut agents: Vec<Agent>) {
        self.edit(None, |doc, _| {
            // Singers may have been added while the names were being typed.
            let new: Vec<Agent> = doc.agents.iter().filter(|a| !agents.iter().any(|b| b.id == a.id)).cloned().collect();
            agents.extend(new);
            let changed = doc.info != info || doc.songwriters != songwriters || doc.agents != agents;
            doc.info = info;
            doc.songwriters = songwriters;
            doc.agents = agents;
            changed
        });
    }
}

pub fn word_at<'a>(doc: &'a LyricsDoc, word: &WordRef) -> Option<&'a Word> {
    lane_words(find_line(doc, &word.line_id)?, word.lane).get(word.index)
}

fn word_at_mut<'a>(doc: &'a mut LyricsDoc, word: &WordRef) -> Option<&'a mut Word> {
    lane_words_mut(find_line_mut(doc, &word.line_id)?, word.lane).get_mut(word.index)
}

/// How many words have times, and how many there are.
pub fn word_counts(doc: &LyricsDoc) -> (usize, usize) {
    let lines = all_lines(doc);
    let words = || lines.iter().flat_map(|l| Lane::ALL.into_iter().flat_map(|lane| lane_words(l, lane)));
    (words().filter(|w| w.begin.is_some() && w.end.is_some()).count(), words().count())
}

/// Reading order used by tap-sync and stepping: each line's main words, then its backing vocals.
pub fn word_order(doc: &LyricsDoc) -> Vec<WordRef> {
    all_lines(doc).into_iter().flat_map(line_words).collect()
}

pub fn line_words(line: &Line) -> impl Iterator<Item = WordRef> {
    Lane::ALL.into_iter().flat_map(move |lane| {
        (0..lane_words(line, lane).len()).map(move |index| WordRef { line_id: line.id.clone(), lane, index })
    })
}

/// The end a press or stop at `time` gives the word that began at `begin`.
fn auto_end(begin: Seconds, time: Seconds) -> Seconds {
    clamp_time(time.max(begin).min(begin + MAX_AUTO_END))
}

fn set_edge(word: &mut Word, edge: Edge, time: Seconds) -> bool {
    let time = clamp_time(time);
    let (slot, next) = match edge {
        Edge::Begin => (&mut word.begin, word.end.map_or(time, |end| time.min(end))),
        Edge::End => (&mut word.end, word.begin.map_or(time, |begin| time.max(begin))),
    };
    slot.replace(next) != Some(next)
}

/// Moves one edge of a word; timed neighbours it runs into give way. An untimed word, or one whose
/// other edge is still unset, just takes the time.
fn retime_edge(doc: &mut LyricsDoc, confidence: &mut Confidence, word: &WordRef, edge: Edge, time: Seconds) -> bool {
    let Some(words) = find_line_mut(doc, &word.line_id).map(|l| lane_words_mut(l, word.lane)) else { return false };
    let index = word.index;
    if index >= words.len() {
        return false;
    }
    confidence.remove(word);
    let Some(mut span) = Span::of(&words[index]) else { return set_edge(&mut words[index], edge, time) };
    match edge {
        Edge::Begin => span.begin = clamp_time(time).max(earliest_begin(words, index, |i| i == index)).min(span.end),
        Edge::End => span.end = clamp_time(time).max(span.begin),
    }
    give_way(words, &BTreeMap::from([(index, span)]))
}

/// Shifts words by `delta`, each lane's untouched neighbours giving way.
fn move_words(doc: &mut LyricsDoc, confidence: &mut Confidence, words: &[WordRef], delta: Seconds) -> bool {
    let mut lanes: HashMap<(&str, Lane), BTreeMap<usize, Span>> = HashMap::new();
    for word in words {
        let Some(span) = word_at(doc, word).and_then(Span::of) else { continue };
        lanes.entry((&word.line_id, word.lane)).or_default().insert(word.index, span);
        confidence.remove(word);
    }
    let mut by = delta;
    for ((line_id, lane), moving) in &lanes {
        let Some(line) = find_line(doc, line_id) else { continue };
        for (&i, span) in moving {
            by = by.max(earliest_begin(lane_words(line, *lane), i, |i| moving.contains_key(&i)) - span.begin);
        }
    }
    if by == 0.0 {
        return false;
    }
    let mut changed = false;
    for ((line_id, lane), moving) in lanes {
        let Some(line) = find_line_mut(doc, line_id) else { continue };
        let moved = moving.into_iter().map(|(i, span)| (i, span.shifted(by))).collect();
        changed |= give_way(lane_words_mut(line, lane), &moved);
    }
    changed
}

fn apply_word_times(words: &mut [Word], times: &[Option<WordTime>]) {
    for (word, time) in words.iter_mut().zip(times) {
        word.begin = time.map(|t| clamp_time(t.start));
        word.end = time.map(|t| clamp_time(t.end.max(t.start)));
    }
}

/// Gives `fresh` words the times of the old words they stand for, and returns their confidences.
fn retokenize(old: &[Word], fresh: &mut [Word], confidence: &[Option<f32>]) -> Vec<Option<f32>> {
    let texts = |words: &[Word]| words.iter().map(|w| w.text.clone()).collect::<Vec<_>>();
    let (before, after) = (texts(old), texts(fresh));
    let map = match_words(&before.iter().map(String::as_str).collect::<Vec<_>>(), &after.iter().map(String::as_str).collect::<Vec<_>>());
    let inherit = |(word, from): (&mut Word, Option<usize>)| {
        let from = from?;
        word.begin = old[from].begin;
        word.end = old[from].end;
        confidence[from]
    };
    fresh.iter_mut().zip(map).map(inherit).collect()
}

/// A line's confidences lifted out of the map, aligned with its words, while the words move around.
struct LaneConfidence {
    main: Vec<Option<f32>>,
    bg: Vec<Option<f32>>,
}

impl LaneConfidence {
    fn take(confidence: &mut Confidence, line: &Line) -> Self {
        let mut lane = |lane| {
            let word = |index| WordRef { line_id: line.id.clone(), lane, index };
            (0..lane_words(line, lane).len()).map(|index| confidence.remove(&word(index))).collect()
        };
        LaneConfidence { main: lane(Lane::Main), bg: lane(Lane::Bg) }
    }

    fn put(self, confidence: &mut Confidence, line_id: &str) {
        for (lane, values) in [(Lane::Main, self.main), (Lane::Bg, self.bg)] {
            for (index, value) in values.into_iter().enumerate() {
                if let Some(value) = value {
                    confidence.insert(WordRef { line_id: line_id.to_string(), lane, index }, value);
                }
            }
        }
    }
}

/// Makes one correction, and returns the line it is about. A line it adds gets the id `new`.
fn correct(doc: &mut LyricsDoc, confidence: &mut Confidence, edit: &EditOp, new: String) -> Option<String> {
    let old = match edit {
        EditOp::EditLine { line_id, .. } | EditOp::DeleteLine { line_id } => Some(find_line(doc, line_id)?.clone()),
        _ => None,
    };
    apply_edits(doc, std::slice::from_ref(edit)).ok()?;
    if let Some(old) = old {
        let known = LaneConfidence::take(confidence, &old);
        if let Some(line) = find_line_mut(doc, &old.id) {
            let main = retokenize(&old.words, &mut line.words, &known.main);
            let bg = retokenize(&old.background, &mut line.background, &known.bg);
            LaneConfidence { main, bg }.put(confidence, &old.id);
        }
        return Some(old.id);
    }
    let EditOp::InsertLine { after, before, .. } = edit else { return None };
    let (section, beside) = locate_line(doc, after.as_ref().or(before.as_ref())?)?;
    let added = if after.is_some() { beside + 1 } else { beside.checked_sub(1)? };
    doc.sections[section].lines[added].id = new.clone();
    Some(new)
}

/// Takes a line out, and its section when that leaves it empty.
fn remove_line(doc: &mut LyricsDoc, id: &str) -> Option<Line> {
    let (section, index) = locate_line(doc, id)?;
    let line = doc.sections[section].lines.remove(index);
    if doc.sections[section].lines.is_empty() {
        doc.sections.remove(section);
    }
    Some(line)
}
