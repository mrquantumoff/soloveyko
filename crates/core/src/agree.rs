//! Settles where words are when several aligners were asked.
//!
//! The middle of two answers is no better than either: where they differ, one is usually right and the other far
//! off, and the middle is wrong too. A majority is better, so three or more settle on the median, and two on
//! the surer one. See "Asking several aligners" in the README for the numbers.

use crate::aligner::WordTime;
use crate::lyrics::LOW_CONFIDENCE;
use crate::sync::LineTimes;

/// Answers this close mean the same place, in seconds.
const CLOSE: f64 = 0.3;

/// One set of times out of each aligner's times for the same lines. The first is the one mainly trusted. Words
/// the aligners put in different places get a confidence below [`LOW_CONFIDENCE`], and the others one above it.
pub fn settle(mut runs: Vec<Vec<LineTimes>>) -> Vec<LineTimes> {
    if runs.len() < 2 {
        return runs.pop().unwrap_or_default();
    }
    let lane = |pick: fn(&LineTimes) -> &Vec<Option<WordTime>>| {
        let lanes: Vec<Vec<Option<WordTime>>> = runs.iter().map(|run| run.iter().flat_map(|l| pick(l).iter().copied()).collect()).collect();
        settle_words(&lanes).into_iter()
    };
    let (mut words, mut background) = (lane(|l| &l.words), lane(|l| &l.background));
    let mut out = Vec::new();
    for line in &runs[0] {
        out.push(LineTimes { words: words.by_ref().take(line.words.len()).collect(), background: background.by_ref().take(line.background.len()).collect() });
    }
    out
}

fn settle_words(runs: &[Vec<Option<WordTime>>]) -> Vec<Option<WordTime>> {
    // How sure each aligner is differs in scale, so sureness is told from its own usual.
    let usual: Vec<f32> = runs.iter().map(|run| median(run.iter().flatten().map(|w| f64::from(w.confidence)).collect()) as f32).collect();
    let mut out: Vec<Option<WordTime>> = (0..runs[0].len())
        .map(|i| {
            let all: Vec<WordTime> = runs.iter().filter_map(|run| run[i]).collect();
            let first = *all.first()?;
            let start = if all.len() > 2 { median(all.iter().map(|w| w.start).collect()) } else { first.start };
            let end = if all.len() > 2 { median(all.iter().map(|w| w.end).collect()) } else { first.end };
            let with = all.iter().filter(|w| (w.start - start).abs() <= CLOSE).count();
            let best = all.iter().map(|w| w.confidence).fold(f32::NEG_INFINITY, f32::max);
            let agreed = with * 2 > all.len();
            let confidence = if all.len() < 2 { first.confidence } else if agreed { best.max(LOW_CONFIDENCE) } else { best.min(2.0 * LOW_CONFIDENCE) };
            Some(WordTime { start, end, confidence })
        })
        .collect();
    if let [first, second] = runs {
        // Neighbours stray together, so a whole run of words goes to whichever aligner was surer of it.
        let apart = |i: usize| matches!((first[i], second[i]), (Some(a), Some(b)) if (a.start - b.start).abs() > CLOSE);
        let mut at = 0;
        while at < out.len() {
            let end = (at..out.len()).find(|&i| !apart(i)).unwrap_or(out.len());
            let sure = |run: &[Option<WordTime>], usual: f32| run[at..end].iter().flatten().map(|w| w.confidence - usual).sum::<f32>();
            if end > at && sure(second, usual[1]) > sure(first, usual[0]) {
                for i in at..end {
                    out[i] = second[i].map(|w| WordTime { confidence: w.confidence.min(2.0 * LOW_CONFIDENCE), ..w });
                }
                // The words around the run are the other aligner's, and may reach into it.
                for i in [at, end] {
                    if let Some(Some(next)) = out.get(i).copied()
                        && let Some(Some(word)) = i.checked_sub(1).map(|i| &mut out[i])
                    {
                        word.end = word.end.min(next.start.max(word.start));
                    }
                }
            }
            at = end.max(at + 1);
        }
    }
    out
}

fn median(mut all: Vec<f64>) -> f64 {
    all.sort_by(f64::total_cmp);
    match all.len() {
        0 => 0.0,
        n if n % 2 == 1 => all[n / 2],
        n => (all[n / 2 - 1] + all[n / 2]) / 2.0,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn run(words: &[(f64, f32)]) -> Vec<LineTimes> {
        let word = |&(start, confidence): &(f64, f32)| Some(WordTime { start, end: start + 0.2, confidence });
        vec![LineTimes { words: words.iter().map(word).collect(), background: vec![None] }]
    }

    fn starts(lines: &[LineTimes]) -> Vec<f64> {
        lines[0].words.iter().flatten().map(|w| w.start).collect()
    }

    fn flagged(lines: &[LineTimes]) -> Vec<bool> {
        lines[0].words.iter().flatten().map(|w| w.confidence < LOW_CONFIDENCE).collect()
    }

    #[test]
    fn one_aligner_has_the_last_word() {
        let only = run(&[(1.0, -5.0)]);
        assert_eq!(starts(&settle(vec![only])), [1.0]);
        assert!(settle(vec![]).is_empty());
    }

    #[test]
    fn three_aligners_outvote_one_that_strayed() {
        let settled = settle(vec![run(&[(1.0, -1.0), (9.0, -1.0)]), run(&[(1.1, -9.0), (2.0, -1.0)]), run(&[(1.2, -9.0), (2.1, -1.0)])]);
        assert_eq!(starts(&settled), [1.1, 2.1]);
        assert_eq!(flagged(&settled), [false, false]);
        assert_eq!(settled[0].background.len(), 1);
    }

    #[test]
    fn words_nobody_agrees_on_are_flagged() {
        let settled = settle(vec![run(&[(1.0, -0.1)]), run(&[(5.0, -0.1)]), run(&[(9.0, -0.1)])]);
        assert_eq!((starts(&settled), flagged(&settled)), (vec![5.0], vec![true]));
    }

    #[test]
    fn of_two_the_surer_one_wins_where_they_differ() {
        // The second is less sure in general, yet surer than usual of the words in question.
        let a = run(&[(1.0, -0.1), (2.0, -0.1), (3.0, -4.0), (4.0, -4.0), (8.0, -0.1)]);
        let b = run(&[(1.1, -2.0), (2.1, -2.0), (5.0, -1.0), (6.0, -1.5), (8.1, -2.0)]);
        let settled = settle(vec![a, b]);
        assert_eq!(starts(&settled), [1.0, 2.0, 5.0, 6.0, 8.0]);
        assert_eq!(flagged(&settled), [false, false, true, true, false]);
    }

    #[test]
    fn a_word_only_one_could_place_stays() {
        let mut a = run(&[(1.0, -0.5)]);
        a[0].words[0] = None;
        assert_eq!(starts(&settle(vec![a, run(&[(2.0, -0.5)])])), [2.0]);
    }
}
