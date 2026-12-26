//! Where words and lines sit in the timeline, and what a point or a box in it touches. Positions are
//! pixels from the timeline's top left corner.

use std::collections::HashMap;

use soloveyko_core::lyrics::ops::{all_lines, lane_words};
use soloveyko_core::lyrics::{Lane, Line, LyricsDoc, Seconds, Word, WordRef};

use crate::layout::{LaneRows, Row};

/// How close to a word's end a press takes the end rather than the word.
const EDGE_PX: f32 = 6.0;
/// Words narrower than this are moved from inside and stretched from just outside their ends.
const NARROW_PX: f32 = 8.0;
const HIT_MARGIN_PX: f32 = 3.0;
const MIN_WIDTH: f32 = 3.0;

#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Area {
    pub x: f32,
    pub y: f32,
    pub w: f32,
    pub h: f32,
}

impl Area {
    fn holds(&self, x: f32, y: f32, margin: f32) -> bool {
        (self.y..=self.y + self.h).contains(&y) && (self.x - margin..=self.x + self.w + margin).contains(&x)
    }
}

/// The part of the song in view.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct View {
    /// The time at the left edge.
    pub from: Seconds,
    /// Pixels per second.
    pub scale: f64,
    pub width: f32,
}

impl View {
    pub fn to(&self) -> Seconds {
        self.from + f64::from(self.width) / self.scale
    }

    pub fn x(&self, t: Seconds) -> f32 {
        ((t - self.from) * self.scale) as f32
    }

    pub fn time(&self, x: f32) -> Seconds {
        self.from + f64::from(x) / self.scale
    }

    fn area(&self, begin: Seconds, end: Seconds, row: Row) -> Area {
        Area { x: self.x(begin), y: row.top, w: (((end - begin) * self.scale) as f32).max(MIN_WIDTH), h: row.height }
    }

    fn shows(&self, begin: Seconds, end: Seconds) -> bool {
        end >= self.from && begin <= self.to()
    }
}

/// Which end of a word a press took hold of.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Part {
    Begin,
    End,
    Body,
}

pub struct WordShape {
    pub word: WordRef,
    pub area: Area,
}

pub struct LineShape {
    /// Its place in the lyrics, from 0.
    pub index: usize,
    pub id: String,
    pub area: Area,
    /// It shares the row with a line sung at the same time.
    pub half: bool,
}

/// The words and lines in view.
#[derive(Default)]
pub struct Shapes {
    pub words: Vec<WordShape>,
    pub lines: Vec<LineShape>,
}

fn timed(words: &[Word]) -> impl Iterator<Item = (Seconds, Seconds)> {
    words.iter().filter_map(|w| w.begin.zip(w.end))
}

fn span(times: impl Iterator<Item = (Seconds, Seconds)>) -> Option<(Seconds, Seconds)> {
    times.reduce(|(a, b), (begin, end)| (a.min(begin), b.max(end)))
}

/// When a line's timed words begin and end, backing vocals included.
pub fn line_span(line: &Line) -> Option<(Seconds, Seconds)> {
    span(timed(&line.words).chain(timed(&line.background)))
}

/// Which half of its row each line takes, by line id; lines alone in the row aren't listed. Lines overlap
/// when one singer starts before another finishes, and neither may hide the other.
fn halves<'a>(lines: &[&'a Line], span_of: impl Fn(&Line) -> Option<(Seconds, Seconds)>) -> HashMap<&'a str, usize> {
    let spans: Vec<_> = lines.iter().filter_map(|l| Some((l.id.as_str(), span_of(l)?))).collect();
    let mut halves = HashMap::new();
    let mut half = 0;
    for (k, &(id, (begin, end))) in spans.iter().enumerate() {
        let after_previous = k.checked_sub(1).is_some_and(|p| begin < spans[p].1.1);
        let before_next = spans.get(k + 1).is_some_and(|n| n.1.0 < end);
        half = if after_previous { 1 - half } else { 0 };
        if after_previous || before_next {
            halves.insert(id, half);
        }
    }
    halves
}

fn track(row: Row, half: Option<usize>) -> Row {
    let Some(half) = half else { return row };
    let height = row.height / 2.0 - 1.0;
    Row { top: row.top + half as f32 * (height + 2.0), height }
}

fn lane_row(rows: &LaneRows, lane: Lane) -> Row {
    match lane {
        Lane::Main => rows.main,
        Lane::Bg => rows.bg,
    }
}

pub fn snap_time(t: Seconds, targets: &[Seconds], tolerance: Seconds) -> Option<Seconds> {
    targets.iter().copied().filter(|c| (c - t).abs() <= tolerance).min_by(|a, b| (a - t).abs().total_cmp(&(b - t).abs()))
}

impl Shapes {
    pub fn new(doc: &LyricsDoc, rows: &LaneRows, view: &View) -> Shapes {
        let all = all_lines(doc);
        let line_halves = halves(&all, line_span);
        let lane_halves = Lane::ALL.map(|lane| halves(&all, |l| span(timed(lane_words(l, lane)))));
        let mut shapes = Shapes::default();
        for (index, line) in all.into_iter().enumerate() {
            let Some((begin, end)) = line_span(line).filter(|(b, e)| view.shows(*b, *e)) else { continue };
            let half = line_halves.get(line.id.as_str()).copied();
            shapes.lines.push(LineShape { index, id: line.id.clone(), area: view.area(begin, end, track(rows.line, half)), half: half.is_some() });
            for (lane, halves) in Lane::ALL.into_iter().zip(&lane_halves) {
                let row = track(lane_row(rows, lane), halves.get(line.id.as_str()).copied());
                for (index, word) in lane_words(line, lane).iter().enumerate() {
                    if let Some((begin, end)) = word.begin.zip(word.end).filter(|(b, e)| view.shows(*b, *e)) {
                        shapes.words.push(WordShape { word: WordRef { line_id: line.id.clone(), lane, index }, area: view.area(begin, end, row) });
                    }
                }
            }
        }
        shapes
    }

    pub fn word_at(&self, x: f32, y: f32) -> Option<(&WordRef, Part)> {
        // A word's own box beats a neighbour's margin, so where two words touch the pointer takes the one it is over.
        let holding = |margin| self.words.iter().rev().find(move |s| s.area.holds(x, y, margin));
        let shape = holding(0.0).or_else(|| holding(HIT_MARGIN_PX))?;
        let area = &shape.area;
        let zone = if area.w < NARROW_PX { 0.0 } else { EDGE_PX.min(area.w / 4.0) };
        let part = if x < area.x + zone {
            Part::Begin
        } else if x > area.x + area.w - zone {
            Part::End
        } else {
            Part::Body
        };
        Some((&shape.word, part))
    }

    pub fn line_at(&self, x: f32, y: f32) -> Option<&str> {
        self.lines.iter().find(|s| s.area.holds(x, y, 0.0)).map(|s| s.id.as_str())
    }
}

/// The words and lines a box touches, from one time to another and between two heights. A box drawn only
/// over the waveform takes every row in its time range.
pub fn boxed(doc: &LyricsDoc, rows: &LaneRows, (from, to): (Seconds, Seconds), (top, bottom): (f32, f32)) -> (Vec<WordRef>, Vec<String>) {
    let within = |begin: Seconds, end: Seconds| from < end && to > begin;
    let touches = |row: Row| bottom < rows.line.top || (top < row.bottom() && bottom > row.top);
    let (mut words, mut lines) = (Vec::new(), Vec::new());
    for line in all_lines(doc) {
        let before = words.len();
        for lane in Lane::ALL.into_iter().filter(|lane| touches(lane_row(rows, *lane))) {
            let touched = lane_words(line, lane).iter().enumerate().filter(|(_, w)| w.begin.zip(w.end).is_some_and(|(b, e)| within(b, e)));
            words.extend(touched.map(|(index, _)| WordRef { line_id: line.id.clone(), lane, index }));
        }
        if words.len() > before || (touches(rows.line) && line_span(line).is_some_and(|(b, e)| within(b, e))) {
            lines.push(line.id.clone());
        }
    }
    (words, lines)
}

/// The time between marks on the ruler, leaving room for their labels.
pub fn tick_step(scale: f64) -> Seconds {
    const STEPS: [Seconds; 11] = [0.1, 0.25, 0.5, 1.0, 2.0, 5.0, 10.0, 15.0, 30.0, 60.0, 120.0];
    STEPS.into_iter().find(|s| s * scale >= 70.0).unwrap_or(300.0)
}

pub fn tick_label(t: Seconds, step: Seconds) -> String {
    let digits = match step {
        s if s < 0.5 => 2,
        s if s < 1.0 => 1,
        _ => 0,
    };
    let minutes = (t / 60.0 + 1e-9).floor();
    let width = if digits > 0 { digits + 3 } else { 2 };
    format!("{minutes}:{:0width$.digits$}", (t - minutes * 60.0).max(0.0))
}

#[cfg(test)]
mod tests {
    use soloveyko_core::lyrics::ops::new_doc;
    use soloveyko_core::lyrics::parse_lyrics;

    use super::*;
    use crate::layout::{Lanes, lane_rows};

    const VIEW: View = View { from: 0.0, scale: 100.0, width: 1000.0 };

    fn rows() -> LaneRows {
        lane_rows(300.0, &Lanes::default())
    }

    fn words(times: &[(f64, f64)]) -> Vec<Word> {
        times.iter().map(|&(b, e)| Word { text: "x".into(), begin: Some(b), end: Some(e), space_after: true }).collect()
    }

    /// Lines L1, L2, ... with these lead and backing words.
    fn doc(lines: &[(&[(f64, f64)], &[(f64, f64)])]) -> LyricsDoc {
        let (mut doc, _) = parse_lyrics(&"x\n".repeat(lines.len()), "en", None).unwrap();
        for (line, (main, bg)) in doc.sections[0].lines.iter_mut().zip(lines) {
            (line.words, line.background) = (words(main), words(bg));
        }
        new_doc("en", doc.sections)
    }

    fn y_of(row: Row) -> f32 {
        row.top + row.height / 2.0
    }

    #[test]
    fn a_press_near_an_end_takes_the_end() {
        let doc = doc(&[(&[(1.0, 2.0), (2.0, 2.05)], &[])]);
        let shapes = Shapes::new(&doc, &rows(), &VIEW);
        let y = y_of(rows().main);
        let at = |x| shapes.word_at(x, y).map(|(w, part)| (w.index, part));
        assert_eq!([at(102.0), at(150.0), at(198.0)], [Some((0, Part::Begin)), Some((0, Part::Body)), Some((0, Part::End))]);
        // The second word is 5 px wide: all of it moves, and its end is taken from just outside.
        assert_eq!([at(202.0), at(207.0), at(210.0)], [Some((1, Part::Body)), Some((1, Part::End)), None]);
        assert_eq!(shapes.line_at(150.0, y_of(rows().line)), Some("L1"));
    }

    #[test]
    fn overlapping_lines_share_the_row_and_others_fill_it() {
        let doc = doc(&[(&[(0.0, 2.0)], &[]), (&[(1.0, 3.0)], &[]), (&[(4.0, 5.0)], &[])]);
        let shapes = Shapes::new(&doc, &rows(), &VIEW);
        let row = rows().main;
        let tops: Vec<_> = shapes.words.iter().map(|w| (w.area.y, w.area.h)).collect();
        let half = row.height / 2.0 - 1.0;
        assert_eq!(tops, [(row.top, half), (row.top + half + 2.0, half), (row.top, row.height)]);
        assert_eq!(shapes.lines.iter().map(|l| l.half).collect::<Vec<_>>(), [true, true, false]);
    }

    #[test]
    fn a_box_takes_the_rows_it_touches_or_all_when_over_the_waveform() {
        let doc = doc(&[(&[(0.0, 1.0)], &[(1.0, 2.0)]), (&[(5.0, 6.0)], &[])]);
        let rows = rows();
        let pick = |from, to, top, bottom| {
            let (words, lines) = boxed(&doc, &rows, (from, to), (top, bottom));
            (words.iter().map(|w| w.lane).collect::<Vec<_>>(), lines.concat())
        };
        assert_eq!(pick(0.0, 3.0, 30.0, 60.0), (vec![Lane::Main, Lane::Bg], "L1".into()));
        assert_eq!(pick(0.0, 3.0, rows.bg.top + 1.0, rows.bg.bottom()), (vec![Lane::Bg], "L1".into()));
        assert_eq!(pick(0.0, 9.0, rows.main.top + 1.0, rows.main.top + 2.0), (vec![Lane::Main, Lane::Main], "L1L2".into()));
        assert_eq!(pick(0.0, 0.5, rows.line.top + 1.0, rows.line.top + 2.0), (vec![], "L1".into()));
        assert_eq!(pick(3.0, 4.0, 30.0, 60.0), (vec![], String::new()));
    }

    #[test]
    fn times_snap_to_the_nearest_target_in_reach() {
        assert_eq!(snap_time(1.0, &[0.95, 1.02, 3.0], 0.1), Some(1.02));
        assert_eq!(snap_time(1.0, &[0.5], 0.1), None);
    }

    #[test]
    fn ruler_labels_show_as_many_digits_as_they_need() {
        assert_eq!([tick_step(800.0), tick_step(90.0), tick_step(0.1)], [0.1, 1.0, 300.0]);
        assert_eq!([tick_label(61.25, 0.25), tick_label(61.5, 0.5), tick_label(125.0, 5.0)], ["1:01.25", "1:01.5", "2:05"]);
    }
}
