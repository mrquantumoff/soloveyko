//! What happens to a word's neighbours when it is moved or stretched into them.

use std::collections::BTreeMap;

use soloveyko_core::lyrics::ops::round3;
use soloveyko_core::lyrics::{Seconds, Word};

/// The shortest a neighbour is squeezed to before a timing edit pushes it along instead.
pub const SQUEEZE_FLOOR: Seconds = 0.05;

#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Span {
    pub begin: Seconds,
    pub end: Seconds,
}

impl Span {
    pub fn of(word: &Word) -> Option<Span> {
        Some(Span { begin: word.begin?, end: word.end? })
    }

    pub fn shifted(self, by: Seconds) -> Span {
        Span { begin: self.begin + by, end: self.end + by }
    }
}

/// The earliest `index` can begin when every timed word before it, back to the previous moving word or
/// the start of the song, is squeezed to [`SQUEEZE_FLOOR`] and packed against it.
pub fn earliest_begin(words: &[Word], index: usize, moving: impl Fn(usize) -> bool) -> Seconds {
    let mut packed = 0.0;
    for j in (0..index).rev() {
        let Some(span) = Span::of(&words[j]) else { continue };
        if moving(j) {
            return round3(span.end + packed);
        }
        packed += SQUEEZE_FLOOR;
    }
    round3(packed)
}

/// Gives the `moved` words of one lane their new spans and makes the neighbours they run into give way:
/// a neighbour shrinks down to [`SQUEEZE_FLOOR`], then moves, so words never overlap or pass each other.
/// Each chain stops at the first word that doesn't collide. Returns whether anything changed.
pub fn give_way(words: &mut [Word], moved: &BTreeMap<usize, Span>) -> bool {
    let mut changed = false;
    let mut set = |word: &mut Word, begin, end| {
        changed |= word.begin != Some(begin) || word.end != Some(end);
        word.begin = Some(begin);
        word.end = Some(end);
    };
    for (&i, span) in moved {
        set(&mut words[i], round3(span.begin), round3(span.end));
    }
    for &i in moved.keys() {
        let Some(own) = Span::of(&words[i]) else { continue };
        let mut edge = own.end;
        for j in i + 1..words.len() {
            let Some(span) = Span::of(&words[j]) else { continue };
            if moved.contains_key(&j) || span.begin >= edge {
                break;
            }
            let end = round3(span.end.max(edge + SQUEEZE_FLOOR));
            set(&mut words[j], edge, end);
            edge = end;
        }
        edge = own.begin;
        for j in (0..i).rev() {
            let Some(span) = Span::of(&words[j]) else { continue };
            if moved.contains_key(&j) || span.end <= edge {
                break;
            }
            let begin = round3(span.begin.min(edge - SQUEEZE_FLOOR).max(0.0));
            set(&mut words[j], begin, edge);
            edge = begin;
        }
    }
    changed
}

#[cfg(test)]
mod tests {
    use soloveyko_core::lyrics::ops::snap_overlaps;

    use super::*;

    fn words(spans: &[Option<(f64, f64)>]) -> Vec<Word> {
        let word = |(i, s): (usize, &Option<(f64, f64)>)| Word {
            text: format!("w{i}"),
            begin: s.map(|s| s.0),
            end: s.map(|s| s.1),
            space_after: false,
        };
        spans.iter().enumerate().map(word).collect()
    }

    fn spans(words: &[Word]) -> Vec<Option<(f64, f64)>> {
        words.iter().map(|w| Span::of(w).map(|s| (s.begin, s.end))).collect()
    }

    fn moved(index: usize, begin: f64, end: f64) -> BTreeMap<usize, Span> {
        BTreeMap::from([(index, Span { begin, end })])
    }

    #[test]
    fn skips_untimed_words_and_keeps_their_places() {
        let mut ws = words(&[Some((0.0, 1.0)), None, Some((1.0, 2.0))]);
        give_way(&mut ws, &moved(0, 0.5, 1.5));
        assert_eq!(spans(&ws), [Some((0.5, 1.5)), None, Some((1.5, 2.0))]);
    }

    #[test]
    fn stops_each_chain_at_the_first_word_that_doesnt_collide() {
        let mut ws = words(&[Some((0.0, 1.0)), Some((1.0, 2.0)), Some((5.0, 6.0)), Some((5.5, 7.0))]);
        give_way(&mut ws, &moved(0, 0.5, 1.5));
        assert_eq!(spans(&ws), [Some((0.5, 1.5)), Some((1.5, 2.0)), Some((5.0, 6.0)), Some((5.5, 7.0))]);
    }

    #[test]
    fn reports_when_nothing_moved() {
        assert!(!give_way(&mut words(&[Some((0.0, 1.0)), Some((1.0, 2.0))]), &moved(1, 1.0, 2.0)));
    }

    #[test]
    fn never_leaves_an_overlap_or_a_word_out_of_order_wherever_a_word_is_dropped() {
        for index in 0..4 {
            for step in 0..=16 {
                let begin = step as f64 * 0.37;
                let mut ws = words(&[Some((0.5, 1.0)), Some((1.0, 2.0)), Some((2.2, 3.0)), Some((3.0, 4.0))]);
                let own = Span::of(&ws[index]).unwrap();
                let len = own.end - own.begin;
                let from = earliest_begin(&ws, index, |i| i == index).max(begin);
                give_way(&mut ws, &moved(index, from, from + len));
                assert!(!snap_overlaps(&mut ws.clone()));
                let after: Vec<Span> = ws.iter().map(|w| Span::of(w).unwrap()).collect();
                assert!(after.iter().all(|s| s.end - s.begin >= len.min(SQUEEZE_FLOOR) - 1e-9));
                assert!(after.windows(2).all(|p| p[1].begin >= p[0].end - 1e-9));
            }
        }
    }
}
