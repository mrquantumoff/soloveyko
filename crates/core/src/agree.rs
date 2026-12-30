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
/// The least time from one word to the next, in seconds.
const SHORTEST: f64 = 0.08;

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
    // Not every aligner can spell every word. Those that all can settle first, and hold the others in place.
    let whole: Vec<usize> = (0..runs[0].len()).filter(|&i| runs.iter().all(|run| run[i].is_some())).collect();
    let full: Vec<Vec<WordTime>> = runs.iter().map(|run| whole.iter().filter_map(|&i| run[i]).collect()).collect();
    let mut settled: Vec<WordTime> = (0..whole.len())
        .map(|i| {
            let all: Vec<WordTime> = full.iter().map(|run| run[i]).collect();
            let middle = |pick: fn(&WordTime) -> f64| if all.len() > 2 { median(all.iter().map(pick).collect()) } else { pick(&all[0]) };
            let start = middle(|w| w.start);
            WordTime { start, end: middle(|w| w.end), confidence: confidence(&all, start) }
        })
        .collect();
    if let [first, second] = &full[..] {
        // Neighbours stray together, so a whole run of words goes to whichever aligner was surer of it.
        let apart = |i: usize| (first[i].start - second[i].start).abs() > CLOSE;
        let mut at = 0;
        while at < whole.len() {
            let end = (at..whole.len()).find(|&i| !apart(i)).unwrap_or(whole.len());
            let sure = |run: &[WordTime]| run[at..end].iter().map(|w| w.confidence).sum::<f32>();
            if end > at && sure(second) > sure(first) {
                hand_over(&mut settled, second, at, end);
            }
            at = end.max(at + 1);
        }
    }
    let mut out = vec![None; runs[0].len()];
    for (&i, word) in whole.iter().zip(settled) {
        out[i] = Some(word);
    }
    for i in 0..out.len() {
        let all: Vec<WordTime> = runs.iter().filter_map(|run| run[i]).collect();
        if out[i].is_none() && !all.is_empty() {
            let (before, after) = out.split_at_mut(i);
            after[0] = Some(fit(&all, before.iter_mut().rev().flatten().next(), after.iter().flatten().next()));
        }
    }
    out
}

/// How sure to be of a word at `start` that `all` have a time for.
fn confidence(all: &[WordTime], start: f64) -> f32 {
    let best = all.iter().map(|w| w.confidence).fold(f32::NEG_INFINITY, f32::max);
    match all.iter().filter(|w| (w.start - start).abs() <= CLOSE).count() {
        _ if all.len() < 2 => best,
        with if with * 2 > all.len() => best.max(LOW_CONFIDENCE),
        _ => best.min(2.0 * LOW_CONFIDENCE),
    }
}

/// Takes the words `at..end` from `other`, and as many next to them as it needs to stay in order: words the two
/// agree on may still start up to [`CLOSE`] apart.
fn hand_over(settled: &mut [WordTime], other: &[WordTime], mut at: usize, mut end: usize) {
    let crowded = |settled: &[WordTime], i: usize| settled[i].start < settled[i - 1].start + SHORTEST;
    let take = |settled: &mut [WordTime], i: usize| settled[i] = WordTime { confidence: settled[i].confidence, ..other[i] };
    (at..end).for_each(|i| take(settled, i));
    while at > 0 && settled[at - 1].start != other[at - 1].start && crowded(settled, at) {
        at -= 1;
        take(settled, at);
    }
    while end < settled.len() && settled[end].start != other[end].start && crowded(settled, end) {
        take(settled, end);
        end += 1;
    }
    for i in at..=end {
        if i > 0 && i < settled.len() {
            settled[i - 1].end = settled[i - 1].end.min(settled[i].start.max(settled[i - 1].start));
        }
    }
}

/// A word that only some aligners could place, between its neighbours. They may come from another aligner, so a
/// time that isn't between them gives way to one that is.
fn fit(all: &[WordTime], before: Option<&mut WordTime>, after: Option<&WordTime>) -> WordTime {
    let (low, high) = (before.as_ref().map(|w| w.start), after.map(|w| w.start));
    let between = |w: &&WordTime| low.is_none_or(|l| w.start > l) && high.is_none_or(|h| w.start < h);
    let mut word = match all.iter().find(between) {
        Some(word) => WordTime { confidence: confidence(all, word.start), ..*word },
        None => {
            let length = all[0].end - all[0].start;
            let to = high.unwrap_or(f64::INFINITY);
            let mut start = before.as_ref().map_or((to - length).max(0.0), |w| w.end);
            if to - start < SHORTEST {
                start = (low.unwrap_or(0.0) + to) / 2.0;
            }
            WordTime { start, end: start + length, confidence: confidence(all, start).min(2.0 * LOW_CONFIDENCE) }
        }
    };
    if let Some(high) = high {
        word.end = word.end.min(high.max(word.start));
    }
    if let Some(before) = before {
        before.end = before.end.min(word.start.max(before.start));
    }
    word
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
        // The second is less sure in general, yet surer of the words in question.
        let a = run(&[(1.0, -0.1), (2.0, -0.1), (3.0, -4.0), (4.0, -4.0), (8.0, -0.1)]);
        let b = run(&[(1.1, -2.0), (2.1, -2.0), (5.0, -1.0), (6.0, -1.5), (8.1, -2.0)]);
        let settled = settle(vec![a, b]);
        assert_eq!(starts(&settled), [1.0, 2.0, 5.0, 6.0, 8.0]);
        assert_eq!(flagged(&settled), [false, false, true, true, false]);
    }

    #[test]
    fn of_two_a_certain_one_is_not_overruled() {
        // The second is surer than its usual where they differ, and still less sure than the first.
        let settled = settle(vec![run(&[(1.0, 0.0), (3.0, 0.0), (8.0, 0.0)]), run(&[(1.0, -4.5), (5.0, -3.5), (8.0, -4.5)])]);
        assert_eq!(starts(&settled), [1.0, 3.0, 8.0]);
    }

    fn spans(lines: &[LineTimes]) -> Vec<(f64, f64)> {
        lines[0].words.iter().flatten().map(|w| ((w.start * 100.0).round() / 100.0, (w.end * 100.0).round() / 100.0)).collect()
    }

    #[test]
    fn words_stay_in_order_where_the_aligner_changes() {
        // Both agree on the first and the last word, up to a quarter of a second.
        let a = run(&[(0.5, -0.1), (1.3, -0.1), (1.6, -4.0), (3.0, -0.1), (4.0, -0.1)]);
        let b = run(&[(0.5, -2.0), (1.05, -2.0), (1.15, -1.0), (3.05, -2.0), (4.0, -2.0)]);
        assert_eq!(spans(&settle(vec![a, b])), [(0.5, 0.7), (1.05, 1.15), (1.15, 1.35), (3.0, 3.2), (4.0, 4.2)]);
        let a = run(&[(1.0, -0.1), (1.5, -4.0), (3.0, -0.1), (3.2, -0.1)]);
        let b = run(&[(1.0, -2.0), (3.1, -1.0), (3.25, -2.0), (3.45, -2.0)]);
        let settled = settle(vec![a, b]);
        assert_eq!(spans(&settled), [(1.0, 1.2), (3.1, 3.25), (3.25, 3.45), (3.45, 3.65)]);
        assert_eq!(flagged(&settled), [false, true, false, false]);
    }

    #[test]
    fn a_word_only_some_could_place_stays_between_its_neighbours() {
        let without = |mut run: Vec<LineTimes>, i: usize| {
            run[0].words[i] = None;
            run
        };
        // The second has no digits, and is surer of the words around "24", which the first strayed on.
        let a = || run(&[(1.0, -0.1), (20.0, -4.0), (20.5, -0.1), (21.0, -4.0), (30.0, -0.1)]);
        let b = || without(run(&[(1.0, -2.0), (10.0, -1.0), (0.0, 0.0), (11.0, -1.0), (30.0, -2.0)]), 2);
        let settled = settle(vec![a(), b()]);
        assert_eq!(spans(&settled), [(1.0, 1.2), (10.0, 10.2), (10.2, 10.4), (11.0, 11.2), (30.0, 30.2)]);
        assert_eq!(flagged(&settled), [false, true, true, true, false]);
        // Of three, one strayed and one can't spell it.
        let c = run(&[(1.0, -1.0), (10.1, -1.0), (10.6, -1.0), (11.1, -1.0), (30.0, -1.0)]);
        assert_eq!(starts(&settle(vec![a(), b(), c])), [1.0, 10.1, 10.6, 11.1, 30.0]);
        // No room is left between the others.
        let settled = settle(vec![run(&[(5.0, -0.1), (9.0, -0.1), (5.2, -0.1)]), without(run(&[(5.0, -0.1), (0.0, 0.0), (5.2, -0.1)]), 1)]);
        assert_eq!(spans(&settled), [(5.0, 5.1), (5.1, 5.2), (5.2, 5.4)]);
    }

    #[test]
    fn a_word_only_one_could_place_stays() {
        let mut a = run(&[(1.0, -0.5)]);
        a[0].words[0] = None;
        assert_eq!(starts(&settle(vec![a, run(&[(2.0, -0.5)])])), [2.0]);
    }
}
