//! The preview's rows and which of them are sung at a given time.

use soloveyko_core::lyrics::{Line, Seconds, Word};

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Side {
    Left,
    Right,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum RowState {
    Past,
    Active,
    Future,
}

#[derive(Debug, Clone, PartialEq)]
pub enum RowKind {
    Main(Vec<Word>),
    Bg(Vec<Word>),
    Interlude,
}

#[derive(Debug, Clone, PartialEq)]
pub struct Row {
    pub kind: RowKind,
    pub line_id: String,
    pub side: Side,
    pub begin: Option<Seconds>,
    pub end: Option<Seconds>,
}

/// A pause at least this long between lead lines shows the interlude dots.
pub const INTERLUDE_GAP: Seconds = 3.0;

/// Apple Music duets put even-numbered singers (`v2`, `v4`, ...) on the right.
pub fn side_of(agent: &str) -> Side {
    let digits = agent.strip_prefix('v').filter(|d| (1..=3).contains(&d.len()) && d.bytes().all(|b| b.is_ascii_digit()));
    match digits.and_then(|d| d.parse::<u32>().ok()) {
        Some(n) if n % 2 == 0 => Side::Right,
        _ => Side::Left,
    }
}

fn span_of(words: &[Word], line: &Line) -> (Option<Seconds>, Option<Seconds>) {
    let begin = words.iter().filter_map(|w| w.begin).reduce(f64::min).or(line.begin);
    let end = words.iter().filter_map(|w| w.end).reduce(f64::max).or(line.end);
    (begin, end.or(begin))
}

/// Each line gives a row for its lead words and one for its backing vocals, each timed on its own words, with interludes in the long gaps.
pub fn build_rows(lines: &[&Line]) -> Vec<Row> {
    let mut rows = Vec::new();
    let mut latest_end: Option<Seconds> = None;
    for line in lines {
        let side = side_of(&line.agent);
        let line_id = line.id.clone();
        if !line.words.is_empty() {
            let (begin, end) = span_of(&line.words, line);
            let gap_start = latest_end.unwrap_or(0.0);
            if begin.is_some_and(|b| b - gap_start >= INTERLUDE_GAP) {
                rows.push(Row { kind: RowKind::Interlude, line_id: line_id.clone(), side, begin: Some(gap_start), end: begin });
            }
            rows.push(Row { kind: RowKind::Main(line.words.clone()), line_id: line_id.clone(), side, begin, end });
            latest_end = match (latest_end, end) {
                (Some(a), Some(b)) => Some(a.max(b)),
                (a, b) => a.or(b),
            };
        }
        if !line.background.is_empty() {
            let (begin, end) = span_of(&line.background, line);
            rows.push(Row { kind: RowKind::Bg(line.background.clone()), line_id, side, begin, end });
        }
    }
    rows
}

pub fn row_state(row: &Row, t: Seconds) -> RowState {
    match (row.begin, row.end) {
        (Some(begin), _) if t < begin => RowState::Future,
        (None, _) => RowState::Future,
        (_, Some(end)) if t < end => RowState::Active,
        _ => RowState::Past,
    }
}

/// The row to keep centred, or None when nothing is active. A line and its backing row count as one
/// place; when lines further apart overlap, follow the latest.
pub fn scroll_target(states: &[RowState]) -> Option<usize> {
    let first = states.iter().position(|s| *s == RowState::Active)?;
    let last = states.iter().rposition(|s| *s == RowState::Active)?;
    Some(if last - first <= 1 { first } else { last })
}

#[cfg(test)]
mod tests {
    use super::*;

    fn w(begin: f64, end: f64) -> Word {
        Word { text: "x".into(), begin: Some(begin), end: Some(end), space_after: true }
    }

    fn line(id: &str, agent: &str, words: &[(f64, f64)], background: &[(f64, f64)]) -> Line {
        let words_of = |spans: &[(f64, f64)]| spans.iter().map(|&(b, e)| w(b, e)).collect();
        Line { id: id.into(), agent: agent.into(), words: words_of(words), background: words_of(background), begin: None, end: None, given_begin: None }
    }

    fn rows(lines: &[Line]) -> Vec<Row> {
        build_rows(&lines.iter().collect::<Vec<_>>())
    }

    fn summary(rows: &[Row]) -> Vec<(&'static str, f64, f64)> {
        let kind = |row: &Row| match row.kind {
            RowKind::Main(_) => "main",
            RowKind::Bg(_) => "bg",
            RowKind::Interlude => "interlude",
        };
        rows.iter().map(|r| (kind(r), r.begin.unwrap(), r.end.unwrap())).collect()
    }

    fn active_at(rows: &[Row], t: f64) -> Vec<usize> {
        (0..rows.len()).filter(|&i| row_state(&rows[i], t) == RowState::Active).collect()
    }

    #[test]
    fn overlapping_lines_are_active_together_with_no_tail() {
        let rows = rows(&[line("a", "v1", &[(1.0, 2.0), (2.0, 5.0)], &[]), line("b", "v2", &[(3.0, 4.0), (4.0, 6.0)], &[])]);
        assert_eq!(active_at(&rows, 3.0), [0, 1]);
        assert_eq!(active_at(&rows, 5.0), [1]);
        assert_eq!(row_state(&rows[0], 5.0), RowState::Past);
        assert_eq!(row_state(&rows[1], 2.9), RowState::Future);
    }

    #[test]
    fn backing_vocals_get_their_own_row_and_span() {
        let rows = rows(&[line("a", "v1", &[(1.0, 2.0)], &[(2.5, 4.0)])]);
        assert_eq!(summary(&rows), [("main", 1.0, 2.0), ("bg", 2.5, 4.0)]);
        assert_eq!(active_at(&rows, 3.0), [1]);
        assert_eq!(summary(&self::rows(&[line("a", "v1", &[], &[(1.0, 2.0)])])), [("bg", 1.0, 2.0)]);
    }

    #[test]
    fn untimed_words_take_the_lines_own_times() {
        let untimed = Word { text: "x".into(), begin: None, end: None, space_after: true };
        let line = Line { words: vec![untimed], begin: Some(1.0), end: Some(2.0), ..line("a", "v1", &[], &[]) };
        assert_eq!(summary(&rows(&[line])), [("main", 1.0, 2.0)]);
    }

    #[test]
    fn even_numbered_singers_and_their_backing_rows_sit_on_the_right() {
        let rows = rows(&[line("a", "v2", &[(1.0, 2.0)], &[(2.0, 3.0)]), line("b", "v3", &[(3.0, 4.0)], &[])]);
        assert_eq!(rows.iter().map(|r| r.side).collect::<Vec<_>>(), [Side::Right, Side::Right, Side::Left]);
        assert_eq!(["v1", "v4", "v1000", "chorus", "v2x"].map(side_of), [Side::Left, Side::Right, Side::Left, Side::Left, Side::Left]);
    }

    #[test]
    fn an_interlude_comes_before_a_lead_line_3_s_after_every_earlier_one_ends() {
        let rows = rows(&[
            line("a", "v1", &[(0.0, 2.0)], &[]),
            line("b", "v1", &[(1.0, 6.0)], &[]),
            line("c", "v1", &[(8.0, 9.0)], &[]),
            line("d", "v2", &[(12.0, 13.0)], &[]),
        ]);
        assert_eq!(
            summary(&rows),
            [("main", 0.0, 2.0), ("main", 1.0, 6.0), ("main", 8.0, 9.0), ("interlude", 9.0, 12.0), ("main", 12.0, 13.0)]
        );
        assert_eq!(rows[3].side, Side::Right);
    }

    #[test]
    fn backing_rows_do_not_count_towards_the_gap() {
        let rows = rows(&[line("a", "v1", &[(0.0, 1.0)], &[(1.0, 3.5)]), line("b", "v1", &[(4.0, 5.0)], &[])]);
        assert_eq!(summary(&rows).iter().map(|r| r.0).collect::<Vec<_>>(), ["main", "bg", "interlude", "main"]);
    }

    #[test]
    fn a_long_intro_shows_an_interlude() {
        assert_eq!(summary(&rows(&[line("a", "v1", &[(3.0, 4.0)], &[])]))[0], ("interlude", 0.0, 3.0));
        assert_eq!(rows(&[line("a", "v1", &[(2.9, 4.0)], &[])]).len(), 1);
    }

    #[test]
    fn scrolling_follows_the_line_or_the_latest_of_several() {
        let rows = rows(&[
            line("a", "v1", &[(1.0, 3.0)], &[(1.5, 3.0)]),
            line("b", "v1", &[(2.0, 4.0)], &[]),
            line("c", "v1", &[(5.0, 6.0)], &[]),
        ]);
        let at = |t: f64| scroll_target(&rows.iter().map(|r| row_state(r, t)).collect::<Vec<_>>());
        assert_eq!(at(1.6), Some(0));
        assert_eq!(at(2.5), Some(2));
        assert_eq!(at(4.5), None);
    }
}
