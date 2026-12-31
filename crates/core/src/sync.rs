//! Turns emissions plus lyric lines into word times, the way the editor shows them.

use anyhow::Result;

use crate::aligner::{self, Emissions, Pull, Stars, WordTime};
use crate::nudge::nudge;

/// One lyric line: lead words, plus backing-vocal words (the parenthesised parts).
#[derive(Debug, Clone, Default)]
pub struct LineText {
    pub words: Vec<String>,
    pub background: Vec<String>,
    /// Where each parenthesised group sat, when the text showed it.
    pub groups: Vec<Group>,
    /// The backing vocals come before the lead words, so they may start before the line does.
    pub background_first: bool,
    /// When the lead begins (the backing vocals, on a line of only those), if the lyrics came line-synced.
    pub begin: Option<f64>,
    /// When the next line begins, if that is known and it isn't aligned along with this one.
    pub until: Option<f64>,
}

/// A run of backing-vocal words written after `after` lead words.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Group {
    pub after: usize,
    pub len: usize,
}

/// How the backing-vocal pass places adlibs. The defaults are what scored best in the eval tool's `BG` sweep.
#[derive(Debug, Clone, Copy)]
pub struct Background {
    /// Log-probability taken off every letter in frames a lead word occupies, so an adlib that echoes
    /// the lead lands on its own repeat instead of on the lead's word.
    pub lead_penalty: f32,
    /// Sing each `(...)` group as one phrase: wildcards only between groups, not between their words.
    pub contiguous: bool,
    /// How long before the line's first lead word its backing vocals may start, in seconds. Lyrics write
    /// almost every adlib after the first lead word; lines marked `background_first` get a second.
    pub lead_in: f64,
}

impl Default for Background {
    fn default() -> Self {
        Background { lead_penalty: 6.0, contiguous: true, lead_in: 0.0 }
    }
}

/// How the lead uses the lyrics' own line times. The defaults are what scored best in the eval tool's `LINE_TIMES` sweep.
pub const LINE_PULL: Pull = Pull { slack: 0.3, per_second: 10.0, max: 30.0 };

#[derive(Debug, Clone)]
pub struct LineTimes {
    pub words: Vec<Option<WordTime>>,
    pub background: Vec<Option<WordTime>>,
}

impl LineText {
    /// The words sung in turn with other lines': the lead, or the backing vocals of a line that is only those.
    fn sung(&self) -> &[String] {
        if self.words.is_empty() { &self.background } else { &self.words }
    }

    /// Splits `(...)` groups into the background lane, like the editor's plain-text import.
    pub fn parse(text: &str) -> Self {
        let mut main = String::new();
        let mut background: Vec<String> = Vec::new();
        let mut groups = Vec::new();
        let mut rest = text;
        while let Some(open) = rest.find('(') {
            let Some(close) = rest[open + 1..].find(['(', ')']).map(|i| open + 1 + i) else { break };
            if rest.as_bytes()[close] == b'(' {
                main.push_str(&rest[..close]);
                rest = &rest[close..];
                continue;
            }
            main.push_str(&rest[..open]);
            main.push(' ');
            let words: Vec<String> = rest[open + 1..close].split_whitespace().map(str::to_string).collect();
            if !words.is_empty() {
                groups.push(Group { after: main.split_whitespace().count(), len: words.len() });
            }
            background.extend(words);
            rest = &rest[close + 1..];
        }
        main.push_str(rest);
        let background_first = groups.first().is_some_and(|g| g.after == 0);
        LineText { words: main.split_whitespace().map(str::to_string).collect(), background, groups, background_first, begin: None, until: None }
    }
}

/// The longest gap to close after a word that ends at its last letter, in seconds: it was likely held a little longer.
const LETTER_GAP: f64 = 0.35;

/// Karaoke wants words to hold until the next one starts, so gaps shorter than `max_gap` close.
pub fn fill_short_gaps(words: &mut [Option<WordTime>], max_gap: f64) {
    const MIN_LEN: f64 = 0.08;
    let timed: Vec<usize> = (0..words.len()).filter(|&i| words[i].is_some()).collect();
    for pair in timed.windows(2) {
        let next_start = words[pair[1]].unwrap().start;
        let w = words[pair[0]].as_mut().unwrap();
        if next_start - w.end < max_gap {
            w.end = next_start;
        }
    }
    for w in words.iter_mut().flatten() {
        w.end = w.end.max(w.start + MIN_LEN);
    }
    // Lengthening a word can run it into the next one, which then starts where it ends.
    for pair in timed.windows(2) {
        let (prev, next) = (words[pair[0]].unwrap(), words[pair[1]].as_mut().unwrap());
        if next.start < prev.end {
            if next.end > prev.end {
                next.start = prev.end;
            } else {
                words[pair[0]].as_mut().unwrap().end = next.start;
            }
        }
    }
}

/// Lengthens the words of `lines` for as long as the voice goes on after their last letter, up to the next word and never past `to`.
fn hold_words(em: &Emissions, lines: &[LineText], times: &mut [Vec<Option<WordTime>>], to: f64) {
    let Some(loudness) = &em.loudness else { return };
    // Where the next word begins, and whether one comes before it that the aligner can't spell.
    let (mut next, mut unknown) = (to, false);
    for (line, times) in lines.iter().zip(times).rev() {
        next = line.until.map_or(next, |until| until.min(next));
        for (text, time) in line.sung().iter().zip(times).rev() {
            let Some(word) = time else {
                unknown |= text.chars().any(char::is_alphanumeric);
                continue;
            };
            let limit = if unknown { next.min(word.end + LETTER_GAP) } else { next };
            let end = em.frame_at(word.end);
            let until = loudness.held_until(em.frame_at(word.start), end, em.frame_at(limit));
            if until > end {
                word.end = until as f64 * em.frame_secs;
            }
            (next, unknown) = (word.start, false);
        }
    }
}

/// When each line should begin in this recording, from the lyrics' line times and a first alignment without them.
///
/// Line times are often all early or late by the same amount, or made for an upload with a longer intro, so they
/// are shifted by the offset most lines agree on. When too few agree, the times belong to another recording and
/// `None` leaves them out.
fn expected_begins(lines: &[LineText], heard: &[Vec<Option<WordTime>>]) -> Option<Vec<Option<f64>>> {
    const AGREE: f64 = 0.5;
    const MIN_LINES: usize = 4;
    const MIN_SHARE: f64 = 1.0 / 3.0;
    let mut offsets: Vec<f64> =
        lines.iter().zip(heard).filter_map(|(l, words)| Some(words.iter().flatten().next()?.start - l.begin?)).collect();
    offsets.sort_by(f64::total_cmp);
    let agreeing = (0..offsets.len())
        .map(|i| &offsets[i..offsets.partition_point(|o| *o <= offsets[i] + 2.0 * AGREE)])
        .max_by_key(|run| run.len())?;
    if agreeing.len() < MIN_LINES || (agreeing.len() as f64) < offsets.len() as f64 * MIN_SHARE {
        return None;
    }
    let offset = agreeing[agreeing.len() / 2];
    Some(lines.iter().map(|l| l.begin.map(|b| b + offset)).collect())
}

/// Aligns `lines` within `range` (the whole song when `None`).
///
/// Lead words are aligned in one sequential pass, and in a second one near the lines' own times when the lyrics
/// have them. Backing vocals overlap the lead, so each line's
/// background gets its own pass, from its first lead word to 3 s after its last (see [`Background`]).
/// A line that is all background is sung on its own, so it joins the sequential pass instead.
///
/// With `adlibs`, emissions of the backing vocals recorded on their own, all background words are looked
/// for there and none in `em`. Without it, what a model writes of the backing vocals apart
/// ([`Emissions::adlibs`]) helps to place those of each line.
pub fn sync_lines(
    em: &Emissions,
    adlibs: Option<&Emissions>,
    tokenize: &dyn Fn(&str) -> Vec<u32>,
    lines: &[LineText],
    range: Option<(f64, f64)>,
    progress: &mut dyn FnMut(f32),
) -> Result<Vec<LineTimes>> {
    sync_lines_with(em, adlibs, tokenize, lines, range, Background::default(), LINE_PULL, progress)
}

/// [`sync_lines`] with settings other than the defaults (the eval tool sweeps them).
#[allow(clippy::too_many_arguments)]
pub fn sync_lines_with(
    em: &Emissions,
    adlibs: Option<&Emissions>,
    tokenize: &dyn Fn(&str) -> Vec<u32>,
    lines: &[LineText],
    range: Option<(f64, f64)>,
    bg_opts: Background,
    pull: Pull,
    progress: &mut dyn FnMut(f32),
) -> Result<Vec<LineTimes>> {
    let (from, to) = range.map_or((0.0, em.duration()), |(a, b)| (a.max(0.0), b.min(em.duration())));
    let tok = |words: &[String]| words.iter().map(|w| tokenize(w)).collect::<Vec<_>>();
    let only_background = |l: &LineText| l.words.is_empty() && !l.background.is_empty();
    let sequential: Vec<_> = lines.iter().map(|l| tok(if only_background(l) && adlibs.is_none() { &l.background } else { &l.words })).collect();
    // Only lyrics with times of their own need a first look at where their lines are.
    let begins = match lines.iter().any(|l| l.begin.is_some()) {
        true => expected_begins(lines, &aligner::glance(em, &sequential, from, to)?).unwrap_or_default(),
        false => Vec::new(),
    };
    let mut main = aligner::align_near(em, &sequential, &begins, pull, from, to, Stars::Word)?;
    nudge(em, &sequential, &mut main);
    // Backing vocals are often sung over the end of a held word, so they are placed by its letters.
    let mut letters = main.clone();
    letters.iter_mut().for_each(|words| fill_short_gaps(words, LETTER_GAP));
    if em.loudness.is_some() {
        hold_words(em, lines, &mut main, to);
        // The voice said when words end, so no gap is left to guess about.
        main.iter_mut().for_each(|words| fill_short_gaps(words, 0.0));
    } else {
        main.clone_from(&letters);
    }
    let lead: Vec<(f64, f64)> =
        lines.iter().zip(&letters).filter(|(l, _)| !only_background(l)).flat_map(|(_, w)| w.iter().flatten().map(|w| (w.start, w.end))).collect();
    // Nothing of the lead is on a track of the adlibs' own, so a model that tells them from the lead has no part in it.
    let (bg_em, apart, bg_opts) = match adlibs {
        Some(track) => (track, None, Background { lead_penalty: 0.0, ..bg_opts }),
        None => (em, em.adlibs.as_deref(), bg_opts),
    };
    let mut out: Vec<LineTimes> = Vec::with_capacity(lines.len());
    for (i, (line, words)) in lines.iter().zip(&main).enumerate() {
        if i < out.len() {
            continue;
        }
        let words = words.clone();
        let times = if let (true, Some(adlibs)) = (only_background(line), adlibs) {
            let run: Vec<_> = lines[i..].iter().take_while(|l| only_background(l)).map(|l| tok(&l.background)).collect();
            // Adlibs reach into the lines around them, but come after the ones before.
            const OVERLAP: f64 = 1.0;
            let before = letters[..i].iter().flatten().flatten().next_back().map_or(from, |w| w.end - OVERLAP);
            let sung = out.iter().flat_map(|l| &l.background).flatten().next_back().map_or(from, |w| w.end);
            let after = main[i + run.len()..].iter().flatten().flatten().next().map_or(to, |w| w.start + OVERLAP);
            let times = aligner::align(adlibs, &run, before.max(sung).max(from), after.min(to), Stars::Line);
            // Too little time for the words leaves them untimed, as in any other line.
            let times = times.unwrap_or_else(|_| run.iter().map(|l| vec![None; l.len()]).collect());
            out.extend(times.into_iter().map(|mut background| {
                fill_short_gaps(&mut background, LETTER_GAP);
                LineTimes { words: Vec::new(), background }
            }));
            progress(out.len() as f32 / lines.len() as f32);
            continue;
        } else if only_background(line) {
            LineTimes { words: Vec::new(), background: words }
        } else {
            let mut background = vec![None; line.background.len()];
            let start = letters[i].iter().flatten().map(|w| w.start).next();
            let end = letters[i].iter().flatten().map(|w| w.end).next_back();
            if let (false, Some(s), Some(e)) = (line.background.is_empty(), start, end) {
                let lead_in = if line.background_first { 1.0 } else { bg_opts.lead_in };
                let window = ((s - lead_in).max(from), (e + 3.0).min(to));
                if let Ok(bg) = align_background(bg_em, apart, &tok(&line.background), &line.groups, window, &lead, bg_opts) {
                    background = bg;
                    fill_short_gaps(&mut background, LETTER_GAP);
                }
            }
            LineTimes { words, background }
        };
        out.push(times);
        progress((i + 1) as f32 / lines.len().max(1) as f32);
    }
    Ok(out)
}

/// Aligns one line's backing vocals inside `window`, discouraging letters where `lead` words sit. `apart` is what the
/// model heard of the backing vocals alone, if it tells them from the lead.
#[allow(clippy::too_many_arguments)]
fn align_background(
    em: &Emissions,
    apart: Option<&[f32]>,
    words: &[Vec<u32>],
    groups: &[Group],
    window: (f64, f64),
    lead: &[(f64, f64)],
    opts: Background,
) -> Result<Vec<Option<WordTime>>> {
    // Text with no recorded groups (the editor keeps one backing part per line) is one group.
    let whole = [Group { after: 0, len: words.len() }];
    let groups = if groups.iter().map(|g| g.len).sum::<usize>() == words.len() { groups } else { &whole };
    let phrases: Vec<Vec<Vec<u32>>> = if opts.contiguous {
        let mut rest = words;
        groups
            .iter()
            .map(|g| {
                let (head, tail) = rest.split_at(g.len);
                rest = tail;
                head.to_vec()
            })
            .collect()
    } else {
        vec![words.to_vec()]
    };
    let stars = if opts.contiguous { Stars::Line } else { Stars::Word };
    let (f0, f1) = (em.frame_at(window.0), em.frame_at(window.1));
    let part = f0 * em.vocab..f1 * em.vocab;
    let mut logp = em.logp[part.clone()].to_vec();
    if opts.lead_penalty > 0.0 {
        for &(s, e) in lead.iter().filter(|(s, e)| *e > window.0 && *s < window.1) {
            for f in em.frame_at(s).max(f0)..em.frame_at(e).min(f1) {
                // Blank (first) and the wildcard (last) keep their odds.
                for v in &mut logp[(f - f0) * em.vocab + 1..(f - f0 + 1) * em.vocab - 1] {
                    *v -= opts.lead_penalty;
                }
            }
        }
    }
    // Heard among the lead, adlibs between its words are placed best; heard apart, those over its words. Either may be
    // right, so each counts for half.
    if let Some(apart) = apart {
        for (row, apart) in logp.chunks_mut(em.vocab).zip(apart[part].chunks(em.vocab)) {
            for (p, q) in row.iter_mut().zip(apart).take(em.vocab - 1) {
                let max = p.max(*q);
                *p = max + ((*p - max).exp() + (q - max).exp()).ln() - std::f32::consts::LN_2;
            }
        }
    }
    let local = Emissions { logp, adlibs: None, frames: f1 - f0, vocab: em.vocab, frame_secs: em.frame_secs, loudness: None, bands: None };
    let offset = f0 as f64 * em.frame_secs;
    let mut out: Vec<Option<WordTime>> = aligner::align(&local, &phrases, 0.0, local.duration(), stars)?.into_iter().flatten().collect();
    for w in out.iter_mut().flatten() {
        w.start += offset;
        w.end += offset;
    }
    Ok(out)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn splits_parenthesised_backing_vocals() {
        let l = LineText::parse("I got money (yeah, yeah) on my mind (what)");
        assert_eq!(l.words, ["I", "got", "money", "on", "my", "mind"]);
        assert_eq!(l.background, ["yeah,", "yeah", "what"]);
        assert_eq!(l.groups, [Group { after: 3, len: 2 }, Group { after: 6, len: 1 }]);
        let l = LineText::parse("(ooh ooh)");
        assert!(l.words.is_empty());
        assert_eq!(l.background, ["ooh", "ooh"]);
        assert_eq!(LineText::parse("open (paren").words, ["open", "(paren"]);
    }

    /// Two seconds of emissions over blank, `a`, `b` and the wildcard, with each `(class, frames, logp)` lit.
    fn emissions(lit: &[(usize, std::ops::Range<usize>, f32)]) -> Emissions {
        let vocab = 4;
        let mut logp: Vec<f32> = (0..100).flat_map(|_| [-0.1, -8.0, -8.0, 0.0]).collect();
        for (class, frames, p) in lit {
            for f in frames.clone() {
                logp[f * vocab + class] = *p;
            }
        }
        Emissions { logp, adlibs: None, frames: 100, vocab, frame_secs: 0.02, loudness: None, bands: None }
    }

    /// Lines of one word "a", with the times a line-synced file gave them.
    fn timed_lines(begins: &[f64]) -> Vec<LineText> {
        begins.iter().map(|b| LineText { begin: Some(*b), ..LineText::parse("a") }).collect()
    }

    fn starts(em: &Emissions, lines: &[LineText]) -> Vec<f64> {
        let times = sync_lines(em, None, &|_| vec![1], lines, None, &mut |_| {}).unwrap();
        times.iter().map(|l| (l.words[0].unwrap().start * 100.0).round() / 100.0).collect()
    }

    #[test]
    fn line_times_pick_the_right_one_of_two_repeats() {
        // "a" is sung five times, but the lyrics have it four times: the one at 1.0 s isn't theirs, though it's clearest.
        let em = emissions(&[(1, 5..6, -0.05), (1, 20..21, -0.05), (1, 50..51, -0.05), (1, 80..81, -0.6), (1, 95..96, -0.05)]);
        let sung = [0.1, 0.4, 1.6, 1.9];
        let untimed: Vec<_> = sung.iter().map(|_| LineText::parse("a")).collect();
        assert_eq!(starts(&em, &untimed), [0.1, 0.4, 1.0, 1.9]);
        assert_eq!(starts(&em, &timed_lines(&sung)), sung);
        // The same times, made for an upload that starts 30 s later.
        assert_eq!(starts(&em, &timed_lines(&sung.map(|t| t + 30.0))), sung);
    }

    #[test]
    fn line_times_of_another_recording_are_left_out() {
        let em = emissions(&[(1, 5..6, -0.05), (1, 20..21, -0.05), (1, 50..51, -0.05), (1, 95..96, -0.05)]);
        assert_eq!(starts(&em, &timed_lines(&[3.0, 40.0, 90.0, 200.0])), [0.1, 0.4, 1.0, 1.9]);
    }

    #[test]
    fn an_adlib_echoing_the_lead_lands_on_its_own_repeat() {
        // The lead sings "b a" at 0.2 and 0.4 s; a quieter backing "a" repeats it at 0.8 s.
        let em = emissions(&[(2, 10..13, -0.05), (1, 20..23, -0.05), (1, 40..43, -1.0)]);
        let tokenize = |w: &str| vec![if w == "a" { 1 } else { 2 }];
        let line = LineText { words: vec!["b".into(), "a".into()], background: vec!["a".into()], ..Default::default() };
        let times = sync_lines(&em, None, &tokenize, &[line], None, &mut |_| {}).unwrap();
        let echo = times[0].background[0].unwrap();
        assert!((0.8..0.96).contains(&echo.start), "the echo starts at {}", echo.start);
    }

    #[test]
    fn an_adlib_waits_for_the_line_unless_written_first() {
        // A backing "a" at 0.1 s, before the lead's "b" at 0.4 s, and a weaker one after it at 1.2 s.
        let em = emissions(&[(1, 5..8, -0.05), (2, 20..23, -0.05), (1, 60..63, -1.0)]);
        let tokenize = |w: &str| vec![if w == "a" { 1 } else { 2 }];
        let after = LineText::parse("b (a)");
        let first = LineText::parse("(a) b");
        assert!(first.background_first && !after.background_first);
        let start = |line: LineText| sync_lines(&em, None, &tokenize, &[line], None, &mut |_| {}).unwrap()[0].background[0].unwrap().start;
        assert!(start(after) >= 1.2);
        assert!(start(first) < 0.2);
    }

    #[test]
    fn adlibs_with_a_track_of_their_own_are_timed_from_it() {
        // The lead sings "b" at 0.4 s and 1.6 s, and an "a" of its own at 0.6 s. The adlibs are at 0.5 s, under
        // the lead, and at 1.0 s.
        let lead = emissions(&[(2, 20..21, -0.05), (1, 30..33, -0.05), (2, 80..81, -0.05)]);
        let adlibs = emissions(&[(1, 25..28, -0.05), (1, 50..53, -0.05)]);
        let tokenize = |w: &str| vec![if w == "a" { 1 } else { 2 }];
        let lines = ["b (a)", "(a)", "b"].map(LineText::parse);
        let times = sync_lines(&lead, Some(&adlibs), &tokenize, &lines, None, &mut |_| {}).unwrap();
        let start = |w: &[Option<WordTime>]| w[0].unwrap().start;
        assert!((start(&times[0].words) - 0.4).abs() < 0.03 && (start(&times[2].words) - 1.6).abs() < 0.03);
        assert!((start(&times[0].background) - 0.5).abs() < 0.03, "{:?}", times[0]);
        assert!(times[1].words.is_empty() && (start(&times[1].background) - 1.0).abs() < 0.03, "{:?}", times[1]);
    }

    #[test]
    fn a_model_that_writes_adlibs_apart_is_asked_where_they_are() {
        // The lead sings "b" at 0.4 s and an "a" of its own at 0.6 s. The backing "a" is under that one, and the model
        // hears both only in what it writes of each.
        let mut em = emissions(&[(2, 20..21, -0.05), (1, 30..33, -0.05), (1, 60..63, -2.0)]);
        let tokenize = |w: &str| vec![if w == "a" { 1 } else { 2 }];
        let times = |em: &Emissions| sync_lines(em, None, &tokenize, &["b a (a)", "(b)"].map(LineText::parse), None, &mut |_| {}).unwrap();
        let start = |w: &[Option<WordTime>]| w[0].unwrap().start;
        assert!((start(&times(&em)[0].background) - 1.2).abs() < 0.03);
        em.logp[80 * em.vocab + 2] = -0.05;
        em.adlibs = Some(emissions(&[(1, 31..34, -0.05)]).logp);
        let apart = times(&em);
        assert!((start(&apart[0].background) - 0.62).abs() < 0.03, "{apart:?}");
        assert!((start(&apart[0].words) - 0.4).abs() < 0.03);
        // A line of only backing vocals keeps its turn among the lead's.
        assert!((start(&apart[1].background) - 1.6).abs() < 0.03, "{apart:?}");
        // One it only hears among the lead is still found, between the lead's words.
        em.adlibs = Some(emissions(&[]).logp);
        assert!((start(&times(&em)[0].background) - 1.2).abs() < 0.03);
        // On a track of their own the adlibs are the only voice, which the model takes for a lead.
        let track = Emissions { adlibs: Some(emissions(&[]).logp), ..emissions(&[(1, 45..48, -0.05)]) };
        let times = sync_lines(&em, Some(&track), &tokenize, &[LineText::parse("b a (a)")], None, &mut |_| {}).unwrap();
        assert!((start(&times[0].background) - 0.9).abs() < 0.03, "{times:?}");
    }

    #[test]
    fn gaps_close_only_when_short() {
        let wt = |start, end| Some(WordTime { start, end, confidence: 0.0 });
        let mut w = vec![wt(0.0, 0.5), wt(0.7, 0.72), None, wt(2.0, 2.5)];
        fill_short_gaps(&mut w, LETTER_GAP);
        assert_eq!(w[0].unwrap().end, 0.7);
        assert!((w[1].unwrap().end - 0.78).abs() < 1e-9);
        assert_eq!(w[3].unwrap().end, 2.5);
    }

    #[test]
    fn a_word_starts_where_its_first_letter_is_first_heard() {
        let start = |before: f32| {
            let em = emissions(&[(1, 8..10, before), (1, 10..12, -0.05)]);
            sync_lines(&em, None, &|_| vec![1], &[LineText::parse("a")], None, &mut |_| {}).unwrap()[0].words[0].unwrap().start
        };
        assert!((start(-0.6) - 0.16).abs() < 1e-9);
        assert!((start(-3.0) - 0.2).abs() < 1e-9);
    }

    #[test]
    fn a_held_word_ends_with_the_voice() {
        // "a" at 0.2 s is held until 0.9 s, and "b" comes at 1.4 s.
        let mut em = emissions(&[(1, 10..11, -0.05), (2, 70..71, -0.05)]);
        let lines = ["a", "b"].map(LineText::parse);
        let tokenize = |w: &str| vec![if w == "a" { 1 } else { 2 }];
        let end = |em: &Emissions| sync_lines(em, None, &tokenize, &lines, None, &mut |_| {}).unwrap()[0].words[0].unwrap().end;
        assert!(end(&em) < 0.3);
        let voice: Vec<f32> = (0..32_000).map(|i| if (3_200..14_400).contains(&i) { 0.3 * (i as f32 * 0.3).sin() } else { 0.0 }).collect();
        em.loudness = Some(std::sync::Arc::new(crate::hold::Loudness::new(&voice, crate::hold::Sound::Voice)));
        assert!((end(&em) - 0.9).abs() <= 0.06, "ends at {}", end(&em));
    }

    /// Two seconds of voice from 0.2 s on, over what [`emissions`] makes of `lit`.
    fn held(lit: &[(usize, std::ops::Range<usize>, f32)]) -> Emissions {
        let voice: Vec<f32> = (0..32_000).map(|i| if i >= 3_200 { 0.3 * (i as f32 * 0.3).sin() } else { 0.0 }).collect();
        Emissions { loudness: Some(std::sync::Arc::new(crate::hold::Loudness::new(&voice, crate::hold::Sound::Voice))), ..emissions(lit) }
    }

    #[test]
    fn a_word_is_not_held_into_words_that_are_not_aligned() {
        let end = |em: &Emissions, lines: &[LineText]| {
            let tokenize = |w: &str| if ["24", "-"].contains(&w) { vec![] } else { vec![if w == "a" { 1 } else { 2 }] };
            sync_lines(em, None, &tokenize, lines, None, &mut |_| {}).unwrap()[0].words[0].unwrap().end
        };
        let em = held(&[(1, 10..11, -0.05), (2, 90..91, -0.05)]);
        assert!(end(&em, &[LineText::parse("a b")]) > 1.6);
        assert!(end(&em, &[LineText::parse("a - b")]) > 1.6);
        assert!(end(&em, &[LineText::parse("a 24 b")]) < 0.6);
        let before_another = LineText { until: Some(1.0), ..LineText::parse("a") };
        assert!((end(&em, &[before_another, LineText::parse("b")]) - 1.0).abs() < 1e-6);
    }

    #[test]
    fn backing_vocals_under_a_held_word_keep_their_place() {
        // "a" is held from 0.2 s. The "b" at 0.6 s is clearer than the one at 1.6 s.
        let em = held(&[(1, 10..11, -0.05), (2, 30..31, -0.1), (2, 80..81, -0.6)]);
        let tokenize = |w: &str| vec![if w == "a" { 1 } else { 2 }];
        let times = sync_lines(&em, None, &tokenize, &[LineText::parse("a (b)")], None, &mut |_| {}).unwrap();
        assert!((times[0].background[0].unwrap().start - 0.6).abs() < 1e-9);
        assert!(times[0].words[0].unwrap().end > 1.5);
    }

    #[test]
    fn a_lengthened_word_pushes_the_next_one_back() {
        let wt = |start, end| Some(WordTime { start, end, confidence: 0.0 });
        let mut w = vec![wt(1.0, 1.02), wt(1.04, 1.4), wt(1.42, 1.44), wt(1.46, 1.47)];
        fill_short_gaps(&mut w, LETTER_GAP);
        let w: Vec<_> = w.into_iter().flatten().collect();
        for pair in w.windows(2) {
            assert!(pair[1].start >= pair[0].end && pair[0].end > pair[0].start, "{w:?}");
        }
        assert!((w[1].start - 1.08).abs() < 1e-9);
    }
}
