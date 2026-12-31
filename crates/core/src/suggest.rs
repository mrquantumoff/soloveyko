//! Compares lyrics with what a transcriber heard, and keeps the differences the song itself backs up.
//!
//! A transcript alone is wrong too often to correct lyrics with. Every difference is scored both ways against
//! the aligner's emissions, and only becomes a suggestion when the voice fits the heard words clearly better.

use std::ops::Range;

use icu_normalizer::DecomposingNormalizerBorrowed;
use serde::Serialize;

use crate::aligner::{self, Emissions, Stars, WordTime};
use crate::ctc;
use crate::lyrics::{self, plain};
use crate::transcribe::{self, Clip};

/// A line as the lyrics have it, and when it is sung, where that is known.
#[derive(Debug, Clone)]
pub struct Line {
    pub text: String,
    pub time: Option<(f64, f64)>,
}

#[derive(Debug, Clone, PartialEq, Serialize)]
#[serde(tag = "change", rename_all = "kebab-case")]
pub enum Change {
    /// The line reads better as `text`.
    Edit { line: usize, text: String },
    /// Something is sung before line `before` (the end, when it is the number of lines) that the lyrics leave out,
    /// from `start` to `end`.
    Insert { before: usize, text: String, start: f64, end: f64 },
    /// The line isn't sung.
    Delete { line: usize },
}

#[derive(Debug, Clone, PartialEq, Serialize)]
pub struct Suggestion {
    #[serde(flatten)]
    pub change: Change,
    /// How much better the voice fits the change, as a difference of log-likelihoods.
    pub gain: f32,
}

#[derive(Debug, Clone, Copy)]
pub struct Options {
    /// What a frame of voice that no word covers costs.
    pub gap: f32,
    pub edit: f32,
    pub insert: f32,
    pub delete: f32,
}

impl Options {
    /// For one transcript.
    pub const ONE: Options = Options { gap: -2.0, edit: 4.0, insert: 6.0, delete: 8.0 };
    /// For several, where the others confirm what the voice only hints at.
    pub const SEVERAL: Options = Options { edit: 3.5, insert: 2.0, delete: 4.0, ..Options::ONE };
}

/// How far a word may lie outside the clip it is matched in, in seconds.
const REACH: f64 = 2.5;
/// Voice around a line that belongs to it when nothing else is sung there, in seconds.
const MARGIN: f64 = 0.6;

/// `word` without what can't be heard: case, accents and punctuation. Apostrophes stay, for the letters they stand
/// for, and so do the marks that make another sound of a kana.
fn fold(word: &str) -> String {
    let word = word.to_lowercase().replace(['’', '‘', 'ʼ', '`'], "'").replace('œ', "oe").replace('ß', "ss");
    DecomposingNormalizerBorrowed::new_nfd().normalize_iter(word.chars()).filter(|c| c.is_alphanumeric() || matches!(c, '\'' | '\u{3099}' | '\u{309a}')).collect()
}

/// Whether two spellings are said the same: an apostrophe may stand for up to two letters ("j'suis", "goin'", "'cause").
fn alike(a: &str, b: &str) -> bool {
    fn go(a: &[char], b: &[char]) -> bool {
        let skips = |a: &[char], b: &[char]| a.first() == Some(&'\'') && (0..=2.min(b.len())).any(|n| go(&a[1..], &b[n..]));
        match (a, b) {
            ([], []) => true,
            _ if skips(a, b) || skips(b, a) => true,
            ([x, a @ ..], [y, b @ ..]) => x == y && go(a, b),
            _ => false,
        }
    }
    go(&a.chars().collect::<Vec<_>>(), &b.chars().collect::<Vec<_>>())
}

/// Sounds rather than a word ("oh", "la", "yeah"). Nobody agrees on how to write those, or how many there are.
fn wordless(word: &str) -> bool {
    const SOUNDS: [&str; 24] =
        ["yeah", "whoa", "ooh", "hey", "yea", "ya", "aye", "ay", "uh", "oh", "ah", "eh", "ha", "he", "hu", "la", "na", "da", "wo", "mm", "hm", "o", "u", "a"];
    let mut rest = word;
    while !rest.is_empty() {
        let Some(sound) = SOUNDS.iter().find(|s| rest.starts_with(**s)) else { return false };
        // Held sounds are written with more of the same letter.
        let last = sound.chars().next_back().unwrap_or_default();
        rest = rest[sound.len()..].trim_start_matches([last, 'h']);
    }
    true
}

/// Whether a sound is a word as well, in one language or another ("a", "he", "la", "où").
fn also_word(word: &str) -> bool {
    ["a", "o", "u", "ou", "au", "ao", "he", "ha", "la", "na", "da", "ya", "ay", "wo", "una", "nada", "ola", "hey"].contains(&word)
}

/// The part of `word` between the punctuation around it. An apostrophe on one side only stands for letters.
fn core(word: &str) -> Range<usize> {
    let letter = |c: char| c.is_alphanumeric() || plain::is_mark(c);
    let start = word.find(letter).unwrap_or(word.len());
    let end = start + word[start..].trim_end_matches(|c| !letter(c)).len();
    let apostrophe = ['\'', '’'];
    match (word[..start].strip_suffix(apostrophe), word[end..].strip_prefix(apostrophe)) {
        (Some(before), None) => before.len()..end,
        (None, Some(after)) => start..word.len() - after.len(),
        _ => start..end,
    }
}

#[derive(Debug, Clone)]
struct Word {
    text: String,
    fold: String,
    /// Where a written word is in its line, with and without the punctuation around it.
    whole: Range<usize>,
    core: Range<usize>,
    /// A space comes after it.
    spaced: bool,
    /// Written as a backing vocal.
    aside: bool,
    /// The line of a written word, the clip of a heard one.
    of: usize,
    /// When it is sung, as far as its line or clip tells.
    from: f64,
    to: f64,
}

/// The words of one line or clip. Symbols that stand on their own aren't words.
fn words(text: &str, of: usize, (from, to): (f64, f64)) -> Vec<Word> {
    let mut out = vec![];
    let (mut open, mut at) = (false, 0);
    for word in plain::split_words(text) {
        at += text[at..].find(|c: char| !c.is_whitespace()).unwrap_or(0);
        let whole = at..at + word.text.len();
        at = whole.end;
        open |= word.text.contains('(');
        let aside = open;
        open &= !word.text.contains(')');
        let (fold, core) = (fold(&word.text), core(&word.text));
        if !fold.is_empty() {
            out.push(Word { text: word.text, fold, core: whole.start + core.start..whole.start + core.end, whole, spaced: word.space_after, aside, of, from, to });
        }
    }
    out
}

fn written(lines: &[Line]) -> Vec<Word> {
    let times = lines.iter().enumerate().map(|(of, line)| {
        // A line without times is sung somewhere between its neighbours.
        line.time.unwrap_or_else(|| {
            let before = lines[..of].iter().rev().find_map(|l| l.time).map_or(0.0, |t| t.1);
            (before, lines[of..].iter().find_map(|l| l.time).map_or(f64::INFINITY, |t| t.0))
        })
    });
    lines.iter().zip(times).enumerate().flat_map(|(of, (line, time))| words(&line.text, of, time)).collect()
}

fn heard(clips: &[Clip]) -> Vec<Word> {
    let mut out = vec![];
    for (of, clip) in clips.iter().enumerate() {
        let mut words = words(&clip.text, of, (clip.start, clip.end));
        for word in &mut words {
            word.aside = false;
        }
        if let Some(last) = words.last_mut() {
            last.spaced = !last.text.ends_with(plain::is_unspaced);
        }
        out.append(&mut words);
    }
    out
}

/// How alike two words are written, from 0 to 1.
fn likeness(a: &str, b: &str) -> f32 {
    let (a, b): (Vec<char>, Vec<char>) = (a.chars().collect(), b.chars().collect());
    let mut row: Vec<usize> = (0..=b.len()).collect();
    for (i, x) in a.iter().enumerate() {
        let mut diagonal = std::mem::replace(&mut row[0], i + 1);
        for (j, y) in b.iter().enumerate() {
            let up = row[j + 1];
            row[j + 1] = (diagonal + usize::from(x != y)).min(up + 1).min(row[j] + 1);
            diagonal = up;
        }
    }
    1.0 - row[b.len()] as f32 / a.len().max(b.len()).max(1) as f32
}

/// Pairs written words with heard ones, in order. Words left out or put in pair with nothing.
fn pair(lyrics: &[Word], heard: &[Word]) -> Vec<(Option<usize>, Option<usize>)> {
    const ALONE: f32 = 0.7;
    // Transcribers often leave backing vocals out.
    let left_out = |w: &Word| if w.aside { 0.5 } else { ALONE };
    let width = heard.len() + 1;
    let mut cost = vec![0f32; (lyrics.len() + 1) * width];
    let mut step = vec![0u8; cost.len()];
    for i in 0..=lyrics.len() {
        for j in 0..width {
            if i + j == 0 {
                continue;
            }
            let mut best = (f32::INFINITY, 0);
            if i > 0 {
                best = (cost[(i - 1) * width + j] + left_out(&lyrics[i - 1]), 1);
            }
            if j > 0 && cost[i * width + j - 1] + ALONE < best.0 {
                best = (cost[i * width + j - 1] + ALONE, 2);
            }
            if i > 0 && j > 0 {
                let (a, b) = (&lyrics[i - 1], &heard[j - 1]);
                if a.from < b.to + REACH && a.to > b.from - REACH {
                    let differ = if alike(&a.fold, &b.fold) { 0.0 } else { 0.3 + 0.95 * (1.0 - likeness(&a.fold, &b.fold)) };
                    let both = cost[(i - 1) * width + j - 1] + differ;
                    // Another word there is one the lead sings.
                    let unlike = a.aside && differ > 0.8;
                    if both <= best.0 && !unlike {
                        best = (both, 3);
                    }
                }
            }
            (cost[i * width + j], step[i * width + j]) = best;
        }
    }
    let (mut i, mut j) = (lyrics.len(), heard.len());
    let mut out = vec![];
    while i + j > 0 {
        let step = step[i * width + j];
        i -= usize::from(step & 1);
        j -= usize::from(step >> 1);
        out.push(((step & 1 == 1).then_some(i), (step & 2 == 2).then_some(j)));
    }
    out.reverse();
    out
}

/// Where a change goes.
#[derive(Debug, Clone, Copy, PartialEq)]
enum Place {
    /// In this line, or its backing vocals, which are sung apart from its other words.
    In { line: usize, aside: bool },
    /// Before this line.
    Before(usize),
}

/// One change to the lyrics: the written word at `at` goes, or something comes before it, or both.
#[derive(Debug, Clone)]
struct Step {
    place: Place,
    at: usize,
    gone: bool,
    new: Option<Word>,
    /// The transcript goes on with a small letter.
    midway: bool,
}

/// Steps next to each other, which the voice is asked about together.
#[derive(Debug)]
struct Hunk {
    place: Place,
    old: Range<usize>,
    steps: Vec<Step>,
}

impl Hunk {
    fn new(&self) -> Vec<Word> {
        self.steps.iter().filter_map(|s| s.new.clone()).collect()
    }
}

/// Where the transcript differs from the lyrics, which have so many `lines`.
fn steps(lyrics: &[Word], heard: &[Word], lines: usize) -> Vec<Step> {
    let mut at = 0;
    let mut out = vec![];
    for (a, b) in pair(lyrics, heard) {
        if !matches!((a, b), (Some(a), Some(b)) if alike(&lyrics[a].fold, &heard[b].fold)) {
            let line = lyrics.get(at).map_or(lines, |w| w.of);
            let before = at.checked_sub(1).map(|i| &lyrics[i]).filter(|w| w.of == line);
            // Words put in belong to a line when it goes on after them, and go with the word before them.
            let word = if a.is_some() { Some(&lyrics[at]) } else { before };
            let place = word.map_or(Place::Before(line), |w| Place::In { line, aside: w.aside });
            let midway = b.and_then(|b| heard.get(b + 1)).is_some_and(|w| w.text.starts_with(char::is_lowercase));
            out.push(Step { place, at, gone: a.is_some(), new: b.map(|b| heard[b].clone()), midway });
        }
        at += usize::from(a.is_some());
    }
    out
}

fn hunks(steps: Vec<Step>) -> Vec<Hunk> {
    let mut out: Vec<Hunk> = vec![];
    for step in steps {
        let end = step.at + usize::from(step.gone);
        match out.last_mut() {
            Some(h) if h.old.end == step.at && h.place == step.place => {
                h.old.end = end;
                h.steps.push(step);
            }
            _ => out.push(Hunk { place: step.place, old: step.at..end, steps: vec![step] }),
        }
    }
    out
}

/// The changes at least two transcripts have in common. Where they differ on what is sung in one place, that is
/// the words both have instead of the same written one: which words are left out there says nothing.
fn shared(runs: &[Vec<Hunk>]) -> Vec<Step> {
    let same = |a: &Step, b: &Step| {
        a.place == b.place
            && a.at == b.at
            && a.gone == b.gone
            && match (&a.new, &b.new) {
                (Some(a), Some(b)) => alike(&a.fold, &b.fold),
                (a, b) => a.is_none() && b.is_none(),
            }
    };
    let mut out: Vec<Step> = vec![];
    for (n, run) in runs.iter().enumerate() {
        for (a, b) in run.iter().flat_map(|a| runs[n + 1..].iter().flatten().map(move |b| (a, b))) {
            let all = a.steps.len() == b.steps.len() && a.steps.iter().zip(&b.steps).all(|(a, b)| same(a, b));
            let both = a.steps.iter().filter(|s| all || s.gone && s.new.is_some() && b.steps.iter().any(|t| same(s, t)));
            let fresh: Vec<Step> = both.filter(|s| !out.iter().any(|t| t.at == s.at && t.gone == s.gone)).cloned().collect();
            out.extend(fresh);
        }
    }
    out.sort_by_key(|s| (s.at, s.gone));
    out
}

/// Log-likelihood of `words` sung in this order in frames `f0..f1`, with other sounds between them at `gap` a frame.
pub fn likelihood(em: &Emissions, words: &[Vec<u32>], f0: usize, f1: usize, gap: f32) -> f32 {
    // States: the space before each word, then its letters with a blank between each two; last, the space after all.
    const SPACE: u32 = u32::MAX;
    let mut states = vec![SPACE];
    for word in words.iter().filter(|w| !w.is_empty()) {
        for (n, letter) in word.iter().enumerate() {
            if n > 0 {
                states.push(ctc::BLANK);
            }
            states.push(*letter);
        }
        states.push(SPACE);
    }
    let add = |a: f32, b: f32| {
        let (hi, lo) = (a.max(b), a.min(b));
        if lo == f32::NEG_INFINITY { hi } else { hi + (lo - hi).exp().ln_1p() }
    };
    let mut now = vec![f32::NEG_INFINITY; states.len()];
    now[0] = 0.0;
    for f in f0..f1 {
        let row = &em.logp[f * em.vocab..(f + 1) * em.vocab];
        for s in (0..states.len()).rev() {
            let mut p = now[s];
            if s >= 1 {
                p = add(p, now[s - 1]);
            }
            // Letters may follow each other, or the last word, without a blank, unless they are the same.
            if s >= 2 && s % 2 == 1 && states[s] != states[s - 2] {
                p = add(p, now[s - 2]);
            }
            now[s] = p + if states[s] == SPACE { row[ctc::BLANK as usize].max(gap) } else { row[states[s] as usize] };
        }
    }
    let last = now.len() - 1;
    if last == 0 { now[0] } else { add(now[last], now[last - 1]) }
}

/// Changes to `lines` that both a transcript and the voice speak for, in the order of the lines. Of several
/// transcripts, two have to agree.
pub fn suggest(em: &Emissions, tokenize: &dyn Fn(&str) -> Vec<u32>, lines: &[Line], transcripts: &[Vec<Clip>], options: Options) -> Vec<Suggestion> {
    let lyrics = written(lines);
    let first = |line: usize| lyrics.partition_point(|w| w.of < line);
    let time = |line: usize| lines.get(line).and_then(|l| l.time);
    let cased = |upper: fn(char) -> bool| lines.iter().filter(|l| l.text.chars().find(|c| c.is_alphabetic()).is_some_and(upper)).count();
    let lowercase = cased(char::is_uppercase) * 3 < cased(char::is_lowercase);
    // What is sung from line `from` to line `to` with `new` in place of `old`, and how many words come before that.
    let spelled = |from: usize, to: usize, old: &Range<usize>, new: &[Word]| -> (Vec<Vec<u32>>, usize) {
        let own = |r: Range<usize>| lyrics[r].iter().filter(|w| !w.aside).map(|w| tokenize(&w.text));
        let mut words: Vec<_> = own(first(from)..old.start).collect();
        let before = words.len();
        words.extend(new.iter().map(|w| tokenize(&w.text)));
        words.extend(own(old.end..first(to + 1)));
        (words, before)
    };
    // The frames from `start` to `end`, and a little before and after when nothing else is sung there.
    let frames = |from: usize, to: usize, start: f64, end: f64| {
        let before = from.checked_sub(1).and_then(time).map_or(0.0, |t| t.1);
        let after = time(to + 1).map_or(em.duration(), |t| t.0);
        (em.frame_at((start - MARGIN).max(before.min(start))), em.frame_at((end + MARGIN).min(after.max(end))))
    };
    let gain = |from: usize, to: usize, old: &Range<usize>, new: &[Word], (f0, f1): (usize, usize)| {
        likelihood(em, &spelled(from, to, old, new).0, f0, f1, options.gap) - likelihood(em, &spelled(from, to, old, &lyrics[old.clone()]).0, f0, f1, options.gap)
    };

    let (mut changed, mut missing) = (vec![], vec![]);
    for clips in transcripts {
        let (mut inside, mut found) = (vec![], vec![]);
        for mut hunk in hunks(steps(&lyrics, &heard(clips), lines.len())) {
            let (old, mut new) = (&lyrics[hunk.old.clone()], hunk.new());
            let sounds = |words: &[Word]| words.iter().all(|w| wordless(&w.fold));
            let line = match hunk.place {
                Place::Before(line) => line,
                Place::In { line, .. } => {
                    // Where only sounds are heard, the words aren't sung.
                    let whole = hunk.old == (first(line)..first(line + 1));
                    if sounds(&new) && !sounds(old) && (whole || !new.iter().any(|w| also_word(&w.fold))) {
                        hunk.steps.iter_mut().for_each(|s| s.new = None);
                        hunk.steps.retain(|s| s.gone);
                    }
                    inside.push(hunk);
                    continue;
                }
            };
            if sounds(&new) || has_digits(&new) {
                continue;
            }
            // Between the lines around it, whose words are in the comparison. The clip may reach further.
            let (from, to) = (line.saturating_sub(1), line.min(lines.len().saturating_sub(1)));
            let (above, below) = (line.checked_sub(1).and_then(time), time(line));
            let clip = (new[0].from, new[new.len() - 1].to);
            let start = above.or(below.filter(|b| b.0 < clip.0)).map_or(clip.0, |t| t.0);
            let end = below.or(above.filter(|a| a.1 > clip.1)).map_or(clip.1, |t| t.1);
            let (f0, f1) = frames(from, to, start, end);
            let (all, before) = spelled(from, to, &hunk.old, &new);
            let secs = |f: usize| f as f64 * em.frame_secs;
            let times = aligner::align(em, &[all], secs(f0), secs(f1), Stars::Word).ok().and_then(|mut l| l.pop()).unwrap_or_default();
            let times = &times[before.min(times.len())..(before + new.len()).min(times.len())];
            let Some((start, end)) = times.iter().flatten().next().zip(times.iter().flatten().last()).map(|(a, b)| (a.start, b.end)) else { continue };
            // One character is less than a word in scripts without spaces.
            let size: usize = new.iter().map(|w| if w.text.contains(plain::is_unspaced) { 1 } else { 2 }).sum();
            if size >= 4 {
                let gain = gain(from, to, &hunk.old, &new, (f0, f1));
                if gain >= options.insert {
                    // A whole verse may be missing.
                    let timed = |(w, t): (&Word, &Option<WordTime>)| lyrics::Word { text: w.text.clone(), begin: t.map(|t| t.start), end: t.map(|t| t.end), space_after: w.spaced };
                    let new = transcribe::lines(&new.iter().zip(times).map(timed).collect::<Vec<_>>());
                    let letters = |text: &str| text.chars().count() as f32;
                    let all: f32 = new.iter().map(|l| letters(&l.text)).sum();
                    for l in new {
                        let gain = gain * letters(&l.text) / all;
                        let text = if lowercase { l.text.to_lowercase() } else { l.text };
                        found.push(Suggestion { change: Change::Insert { before: line, text, start: l.begin.unwrap_or(start), end: l.end.unwrap_or(end) }, gain });
                    }
                }
                continue;
            }
            // Too little for a line, so it is the end of the one above or the start of the one below.
            let away = [above.map(|t| start - t.1), below.map(|t| t.0 - end)].map(|t| t.unwrap_or(f64::INFINITY));
            let line = if away[0] < away[1] { line - 1 } else { line };
            if first(line) == first(line + 1) {
                continue;
            }
            for word in &mut new {
                (word.from, word.to) = (start, end);
            }
            let place = Place::In { line, aside: false };
            let steps = new.into_iter().map(|w| Step { place, at: hunk.old.start, gone: false, new: Some(w), midway: hunk.steps.iter().all(|s| s.midway) }).collect();
            inside.push(Hunk { place, old: hunk.old, steps });
        }
        changed.push(inside);
        missing.push(found);
    }

    let mut out = heard_twice(missing);
    let changed = if let [only] = &mut changed[..] { only.drain(..).flat_map(|h| h.steps).collect() } else { shared(&changed) };
    let mut edits: Vec<(usize, Vec<(&Hunk, f32)>)> = vec![];
    let hunks = hunks(changed);
    let unheard = |h: &Hunk| h.steps.iter().all(|s| s.new.is_none());
    for hunk in &hunks {
        let Place::In { line, aside } = hunk.place else { continue };
        let (old, new) = (&lyrics[hunk.old.clone()], hunk.new());
        let joined = |words: &[Word]| words.iter().map(|w| w.fold.as_str()).collect::<String>();
        let sounds = old.iter().chain(&new).all(|w| wordless(&w.fold));
        if sounds || has_digits(&new) || alike(&joined(old), &joined(&new)) || new.is_empty() && aside {
            continue;
        }
        // Nobody sings the line, and its backing vocals aren't heard either.
        let last = first(line + 1);
        let whole = hunk.old.start == first(line) && unheard(hunk) && (hunk.old.end == last || hunks.iter().any(|h| h.old == (hunk.old.end..last) && unheard(h)));
        let (from, to) = if whole { (line.saturating_sub(1), (line + 1).min(lines.len() - 1)) } else { (line, line) };
        // Up to the neighbours, whose words aren't in the comparison.
        let (Some(start), Some(end)) = ((from..=to).find_map(time), (from..=to).rev().find_map(time)) else { continue };
        let (mut start, mut end) = (start.0, end.1);
        // A word put in at either end may lie outside the line.
        if let Some(word) = new.first().filter(|_| old.is_empty() && [first(line), last].contains(&hunk.old.start)) {
            (start, end) = (start.min(word.from), end.max(word.to));
        }
        let gain = gain(from, to, &hunk.old, &new, frames(from, to, start, end));
        if whole {
            if gain >= options.delete {
                out.push(Suggestion { change: Change::Delete { line }, gain });
            }
        } else if gain >= options.edit {
            match edits.iter_mut().find(|(l, _)| *l == line) {
                Some((_, hunks)) => hunks.push((hunk, gain)),
                None => edits.push((line, vec![(hunk, gain)])),
            }
        }
    }
    for (line, hunks) in edits {
        let text = rewritten(&lines[line].text, &lyrics, first(line)..first(line + 1), hunks.iter().map(|h| h.0), lowercase);
        out.push(Suggestion { change: Change::Edit { line, text }, gain: hunks.iter().map(|h| h.1).sum() });
    }
    out.sort_by_key(place);
    out
}

fn has_digits(words: &[Word]) -> bool {
    words.iter().any(|w| w.fold.contains(|c: char| c.is_ascii_digit()))
}

/// The missing lines at least two of the runs have, or all of a single one. Two transcripts rarely have a whole
/// new line word for word, so the same time is enough.
fn heard_twice(mut runs: Vec<Vec<Suggestion>>) -> Vec<Suggestion> {
    if runs.len() < 2 {
        return runs.pop().unwrap_or_default();
    }
    let same = |a: &Change, b: &Change| match (a, b) {
        (Change::Insert { before: a, start: s, end: e, .. }, Change::Insert { before: b, start: t, end: f, .. }) => a == b && s < f && t < e,
        _ => false,
    };
    let mut out: Vec<Suggestion> = vec![];
    for (n, run) in runs.iter().enumerate() {
        for s in run {
            let known = |all: &[Suggestion]| all.iter().any(|o| same(&s.change, &o.change));
            if !known(&out) && runs[n + 1..].iter().any(|other| known(other)) {
                out.push(s.clone());
            }
        }
    }
    out
}

/// A line is put in after the one before it, so that one can only go afterwards.
fn place(s: &Suggestion) -> (usize, usize) {
    match s.change {
        Change::Edit { line, .. } => (line + 1, 0),
        Change::Insert { before, .. } => (before, 1),
        Change::Delete { line } => (line + 1, 2),
    }
}

fn capitalized(word: &str) -> String {
    let mut chars = word.chars();
    chars.next().map(|c| c.to_uppercase().chain(chars).collect()).unwrap_or_default()
}

/// Heard words as they were written down, without the punctuation around each.
fn respelled(words: &[Word], lowercase: bool) -> String {
    let mut out = String::new();
    for word in words {
        let text = &word.text[core(&word.text)];
        out.push_str(&if lowercase { text.to_lowercase() } else { text.to_string() });
        if word.spaced {
            out.push(' ');
        }
    }
    out.truncate(out.trim_end().len());
    out
}

/// The line `text`, whose words are `lyrics[of]`, with `hunks` taken over. All around them stays as it is.
fn rewritten<'a>(text: &str, lyrics: &[Word], of: Range<usize>, hunks: impl Iterator<Item = &'a Hunk>, lowercase: bool) -> String {
    let space = |a: &str, b: &str| {
        let apart = |c: Option<char>| c.is_some_and(|c| !c.is_whitespace() && !plain::is_unspaced(c));
        if apart(a.chars().next_back()) && apart(b.chars().next()) { " " } else { "" }
    };
    // An apostrophe at the edge of a word belongs to it ("goin'"), unless another one makes them quotes. Its length.
    let quote = |word: usize, opening: bool| -> usize {
        let edges = |w: &Word| {
            let core = &text[w.core.clone()];
            let opens = core.starts_with(['\'', '’']) || text[w.whole.start..w.core.start].ends_with('‘');
            (opens, core.ends_with(['\'', '’']))
        };
        let own = &text[lyrics[word].core.clone()];
        let quoted = if opening { edges(&lyrics[word]).0 && lyrics[word..of.end].iter().any(|w| edges(w).1) } else { edges(&lyrics[word]).1 && lyrics[of.start..=word].iter().any(|w| edges(w).0) };
        let edge = if opening { own.chars().next() } else { own.chars().next_back() };
        edge.filter(|c| quoted && ['\'', '’'].contains(c)).map_or(0, char::len_utf8)
    };
    let mut out = String::new();
    let mut at = 0;
    let mut opens = false;
    for hunk in hunks {
        let new = respelled(&hunk.new(), lowercase);
        let first = hunk.old.start == of.start;
        opens |= first;
        if hunk.old.is_empty() {
            let place = if first { lyrics[of.start].core.start } else { lyrics[hunk.old.start - 1].whole.end };
            out.push_str(&text[at..place]);
            let before = if first { "" } else { space(&out, &new) };
            let after = space(&new, &text[place..]);
            out.extend([before, &new, after]);
            at = place;
            if first && hunk.steps.last().is_some_and(|s| s.midway) {
                let word = &text[place..];
                let capital = word.chars().next().unwrap_or_default();
                out.extend(capital.to_lowercase());
                at += capital.len_utf8();
            }
            continue;
        }
        let (a, b) = (&lyrics[hunk.old.start], &lyrics[hunk.old.end - 1]);
        let (from, to) = (a.core.start + quote(hunk.old.start, true), b.core.end - quote(hunk.old.end - 1, false));
        if !new.is_empty() {
            out.extend([&text[at..from], &new]);
            at = to;
            continue;
        }
        out.push_str(&text[at..a.whole.start]);
        at = b.whole.end;
        // The punctuation around words that go passes to their neighbours, unless it encloses only them.
        let (before, after) = (&text[a.whole.start..from], &text[to..b.whole.end]);
        if !before.is_empty() && after.is_empty() {
            out.push_str(before);
            at += text[at..].len() - text[at..].trim_start().len();
            continue;
        }
        out.truncate(out.trim_end().len());
        if before.is_empty() && !out.is_empty() {
            if !after.is_empty() || text[at..].trim().is_empty() {
                out.truncate(out.trim_end_matches([',', ';', ':', '，', '、']).len());
            }
            let ended = !out.ends_with(char::is_alphanumeric);
            out.push_str(if ended { after.trim_start_matches([',', '.', ';', ':', '，', '。', '、']) } else { after });
        }
    }
    out.push_str(&text[at..]);
    let out = out.trim();
    let start = out.find(char::is_alphanumeric).unwrap_or(0);
    if opens && text[lyrics[of.start].core.clone()].starts_with(char::is_uppercase) { format!("{}{}", &out[..start], capitalized(&out[start..])) } else { out.to_string() }
}

#[cfg(test)]
mod tests {
    use super::*;

    const LETTERS: &str = " abcdefghijklmnopqrstuvwxyz";

    fn tokenize(word: &str) -> Vec<u32> {
        word.to_lowercase().chars().filter(|c| c.is_ascii_lowercase()).map(|c| LETTERS.find(c).unwrap() as u32).collect()
    }

    /// A voice that sings each text at its time, a letter every 40 ms.
    fn voice(sung: &[(f64, &str)], length: f64) -> Emissions {
        let vocab = LETTERS.len() + 1;
        let frames = (length / 0.02) as usize;
        let mut heard = vec![0; frames];
        for (at, text) in sung {
            for (n, c) in text.chars().enumerate() {
                heard[(at / 0.02) as usize + n * 2] = if c == ' ' { 0 } else { LETTERS.find(c).unwrap() };
            }
        }
        let logp = heard.iter().flat_map(|&k| (0..vocab).map(move |v| if v == k { -0.05 } else if v + 1 == vocab { 0.0 } else { -8.0 })).collect();
        Emissions { logp, adlibs: None, frames, vocab, frame_secs: 0.02, loudness: None, bands: None }
    }

    fn line(text: &str, start: f64, end: f64) -> Line {
        Line { text: text.into(), time: Some((start, end)) }
    }

    fn clip(text: &str) -> Clip {
        Clip { start: 0.0, end: 10.0, text: text.into() }
    }

    fn changes(em: &Emissions, lines: &[Line], heard: &str) -> Vec<Change> {
        suggest(em, &tokenize, lines, &[vec![clip(heard)]], Options::ONE).into_iter().map(|s| s.change).collect()
    }

    #[test]
    fn the_voice_decides_between_the_lyrics_and_the_transcript() {
        let em = voice(&[(1.0, "hold me closer tonight"), (4.0, "stay with me")], 6.0);
        let sung = [line("Hold me closer tonight,", 1.0, 2.8), line("Stay with me", 4.0, 4.5)];
        assert_eq!(changes(&em, &sung, "Hold me closer tonight. Stay with me."), []);
        assert_eq!(changes(&em, &sung, "Hold me closet tonight. Stay with tea."), [], "the transcript is wrong, not the lyrics");
        let wrong = [line("Hold me closet tonight,", 1.0, 2.8), line("Stay with me", 4.0, 4.5)];
        assert_eq!(changes(&em, &wrong, "hold me closer tonight. Stay with me."), [Change::Edit { line: 0, text: "Hold me closer tonight,".into() }]);
    }

    #[test]
    fn finds_lines_nobody_wrote_down_and_lines_nobody_sings() {
        let em = voice(&[(1.0, "hold me closer"), (3.0, "never let me go"), (5.0, "stay with me")], 7.0);
        let heard = "Hold me closer. Never let me go. Stay with me.";
        let missing = [line("hold me closer", 1.0, 1.6), line("stay with me", 5.0, 5.5)];
        let found = changes(&em, &missing, heard);
        assert!(matches!(&found[..], [Change::Insert { before: 1, text, .. }] if text == "never let me go"), "{found:?}");
        let extra = [line("Hold me closer", 1.0, 1.6), line("Never let me go", 3.0, 3.6), line("Dancing in the rain", 4.0, 4.3), line("Stay with me", 5.0, 5.5)];
        assert_eq!(changes(&em, &extra, heard), [Change::Delete { line: 2 }]);
    }

    #[test]
    fn spelling_that_sounds_the_same_is_left_alone() {
        let em = voice(&[(1.0, "je suis la telephone because")], 4.0);
        assert_eq!(changes(&em, &[line("j'suis là (téléphone) 'cause", 1.0, 3.2)], "Je suis la telephone because"), []);
        for (a, b) in [("goin'", "going"), ("j'suis", "jesuis"), ("'cause", "because"), ("dont", "don't")] {
            assert!(alike(a, b) && alike(b, a), "{a} {b}");
        }
        assert!(!alike("want", "went") && !alike("i've", "you"));
        assert_eq!(fold("Señor’s"), "senor's");
    }

    #[test]
    fn sounds_are_told_from_words() {
        for sound in ["oh", "ooooh", "yeah", "lalala", "whoa", "ah", "mmm", "hey"] {
            assert!(wordless(sound), "{sound}");
        }
        for word in ["love", "hello", "no", "one", "halt"] {
            assert!(!wordless(word), "{word}");
        }
    }

    #[test]
    fn several_transcripts_must_agree() {
        let em = voice(&[(1.0, "stand closer all summer")], 4.0);
        let sung = [line("Stand closet all simmer", 1.0, 3.0)];
        let several = |heard: [&str; 2]| -> Vec<Change> {
            suggest(&em, &tokenize, &sung, &heard.map(|h| vec![clip(h)]), Options::SEVERAL).into_iter().map(|s| s.change).collect()
        };
        let edit = |text: &str| [Change::Edit { line: 0, text: text.into() }];
        assert_eq!(several(["stand closer all summer", "Stand closer, all summer."]), edit("Stand closer all summer"));
        assert_eq!(several(["stand closer all summer", "stand closer all simmer"]), edit("Stand closer all simmer"), "what both heard stays, whatever else one heard");
        assert_eq!(several(["stand closer all simmer", "stand closet all summer"]), []);
        assert!(suggest(&em, &tokenize, &sung, &[], Options::SEVERAL).is_empty());
    }

    #[test]
    fn a_missing_line_has_to_be_heard_by_two() {
        let em = voice(&[(1.0, "hold me closer"), (3.0, "never let me go"), (5.0, "stay with me")], 7.0);
        let lines = [line("hold me closer", 1.0, 1.6), line("stay with me", 5.0, 5.5)];
        let several = |other: &str| suggest(&em, &tokenize, &lines, &[vec![clip("hold me closer never let me go stay with me")], vec![clip(other)]], Options::SEVERAL);
        assert_eq!(several("hold me closer ever let me go stay with me").len(), 1);
        assert!(several("hold me closer stay with me").is_empty());
    }

    #[test]
    fn backing_vocals_outlive_a_change_to_the_words_before_them() {
        let em = voice(&[(1.0, "hold me closer")], 3.0);
        let sung = [line("Hold me tonight (oh baby)", 1.0, 1.6)];
        assert_eq!(changes(&em, &sung, "Hold me closer"), [Change::Edit { line: 0, text: "Hold me closer (oh baby)".into() }]);
    }

    /// What becomes of a line sung at 1 s.
    fn corrected(line_text: &str, sung: &str, heard: &str) -> String {
        let em = voice(&[(1.0, sung)], 5.0);
        match &changes(&em, &[line(line_text, 1.0, 1.0 + 0.04 * sung.len() as f64)], heard)[..] {
            [Change::Edit { text, .. }] => text.clone(),
            other => panic!("{other:?}"),
        }
    }

    #[test]
    fn a_word_missing_before_backing_vocals_goes_before_them() {
        assert_eq!(corrected("Hold me (oh baby)", "hold me closer", "Hold me closer"), "Hold me closer (oh baby)");
    }

    #[test]
    fn punctuation_fits_the_words_that_are_left() {
        assert_eq!(corrected("Where are you, baby?", "where are you", "Where are you?"), "Where are you?");
        assert_eq!(corrected("Hold me now, darling", "hold me now", "Hold me now"), "Hold me now");
        assert_eq!(corrected("You, darling, hold me", "you hold me", "You hold me"), "You, hold me");
        assert_eq!(corrected("'Hold me closet'", "hold me closer", "Hold me closer"), "'Hold me closer'");
        assert_eq!(corrected("She said ‘folded me now’", "she said hold me now", "She said hold me now"), "She said ‘hold me now’");
        assert_eq!(corrected("We were goin' hone", "we were goin home", "We were goin' home"), "We were goin' home");
    }

    #[test]
    fn a_word_put_in_at_the_start_takes_the_capital() {
        assert_eq!(corrected("You hold me closer", "and you hold me closer", "And you hold me closer"), "And you hold me closer");
        assert_eq!(corrected("Maria hold me closer", "when maria hold me closer", "When Maria hold me closer"), "When Maria hold me closer");
    }

    #[test]
    fn a_missing_verse_comes_in_lines() {
        let em = voice(&[(1.0, "hold me closer"), (3.0, "never let me go"), (5.0, "walking in the rain"), (8.0, "stay with me")], 10.0);
        let lines = [line("Hold me closer", 1.0, 1.6), line("Stay with me", 8.0, 8.5)];
        let found = changes(&em, &lines, "Hold me closer. Never let me go. Walking in the rain. Stay with me.");
        let texts: Vec<_> = found.iter().map(|c| if let Change::Insert { before: 1, text, start, .. } = c { (text.as_str(), start.round()) } else { panic!("{c:?}") }).collect();
        assert_eq!(texts, [("Never let me go", 3.0), ("Walking in the rain", 5.0)]);
    }

    #[test]
    fn short_words_are_heard_as_words() {
        assert_eq!(corrected("Tengo mi vida por vivir", "tengo una vida por vivir", "Tengo una vida por vivir"), "Tengo una vida por vivir");
        let em = voice(&[(1.0, "i am a fool for you")], 3.0);
        assert_eq!(changes(&em, &[line("I am the fool for you", 1.0, 1.8)], "I am a fool for you"), [Change::Edit { line: 0, text: "I am a fool for you".into() }]);
        let em = voice(&[(1.0, "and he loves me")], 3.0);
        assert_eq!(changes(&em, &[line("And they loves me", 1.0, 1.7)], "And he loves me"), [Change::Edit { line: 0, text: "And he loves me".into() }]);
    }

    #[test]
    fn symbols_and_punctuation_around_a_change_stay() {
        let em = voice(&[(1.0, "tu es ma vie")], 3.0);
        assert_eq!(changes(&em, &[line("« Tu es ta vie ! »", 1.0, 1.6)], "Tu es ma vie"), [Change::Edit { line: 0, text: "« Tu es ma vie ! »".into() }]);
        let em = voice(&[(1.0, "you me forever")], 3.0);
        assert_eq!(changes(&em, &[line("You & me foreter ❤", 1.0, 1.6)], "you me forever"), [Change::Edit { line: 0, text: "You & me forever ❤".into() }]);
    }

    #[test]
    fn a_line_heard_twice_isnt_missing_and_a_missing_one_is_put_where_it_is_sung() {
        let em = voice(&[(1.0, "hold me closer"), (3.0, "walking in the rain"), (5.0, "hold me closer"), (7.0, "stay with me")], 9.0);
        let all = [line("hold me closer", 1.0, 1.6), line("walking in the rain", 3.0, 3.8), line("hold me closer", 5.0, 5.6), line("stay with me", 7.0, 7.5)];
        assert_eq!(changes(&em, &all, "hold me closer hold me closer walking in the rain hold me closer stay with me"), []);
        let found = changes(&em, &[all[0].clone(), all[2].clone(), all[3].clone()], "hold me closer walking in the rain hold me closer stay with me");
        let [Change::Insert { before: 1, start, end, .. }] = found[..] else { panic!("{found:?}") };
        assert!((start - 3.0).abs() < 0.1 && (end - 3.8).abs() < 0.2, "{start} to {end}");
    }

    #[test]
    fn scripts_without_spaces_are_checked_character_by_character() {
        const SIGNS: &str = "_我爱你他恨她们的";
        let token = |word: &str| -> Vec<u32> { word.chars().filter_map(|c| SIGNS.chars().position(|s| s == c)).map(|t| t as u32).collect() };
        let vocab = SIGNS.chars().count() + 1;
        let mut heard = vec![0; 300];
        for (at, text) in [(50, "我爱你"), (100, "他恨她们"), (150, "你爱我")] {
            for (n, t) in token(text).into_iter().enumerate() {
                heard[at + n * 4] = t as usize;
            }
        }
        let logp = heard.iter().flat_map(|&k| (0..vocab).map(move |v| if v == k { -0.05 } else if v + 1 == vocab { 0.0 } else { -8.0 })).collect();
        let em = Emissions { logp, adlibs: None, frames: 300, vocab, frame_secs: 0.02, loudness: None, bands: None };
        let lines = [line("我爱你", 1.0, 1.2), line("他恨你们", 2.0, 2.3), line("你爱我", 3.0, 3.2)];
        let found: Vec<Change> = suggest(&em, &token, &lines, &[vec![clip("我爱你。他恨她们。你爱我。")]], Options::ONE).into_iter().map(|s| s.change).collect();
        assert_eq!(found, [Change::Edit { line: 1, text: "他恨她们".into() }]);
    }

    #[test]
    fn a_line_goes_only_after_the_ones_put_in_next_to_it() {
        let change = |change| Suggestion { change, gain: 9.0 };
        let insert = |before| change(Change::Insert { before, text: "new".into(), start: 0.0, end: 1.0 });
        let edit = |line| change(Change::Edit { line, text: "other".into() });
        let delete = |line| change(Change::Delete { line });
        let mut all = vec![delete(1), delete(0), insert(2), insert(1), insert(0), edit(2)];
        all.sort_by_key(place);
        assert_eq!(all, [insert(0), insert(1), delete(0), insert(2), delete(1), edit(2)]);
    }
}
