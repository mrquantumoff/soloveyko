//! Compares lyrics with what a transcriber heard, and keeps the differences the song itself backs up.
//!
//! A transcript alone is wrong too often to correct lyrics with. Every difference is scored both ways against
//! the aligner's emissions, and only becomes a suggestion when the voice fits the heard words clearly better.

use icu_normalizer::DecomposingNormalizerBorrowed;
use serde::Serialize;

use crate::aligner::Emissions;
use crate::ctc;
use crate::transcribe::Clip;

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
    /// Something is sung before line `before` (the end, when it is the number of lines) that the lyrics leave out.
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
    pub const SEVERAL: Options = Options { edit: 0.5, insert: 2.0, delete: 4.0, ..Options::ONE };
}

/// How far a word may lie outside the clip it is matched in, in seconds.
const REACH: f64 = 2.5;
/// Voice around a line that belongs to it when nothing else is sung there, in seconds.
const MARGIN: f64 = 0.6;

/// `word` without what can't be heard: case, accents and punctuation. Apostrophes stay, for the letters they stand for.
fn fold(word: &str) -> String {
    let word = word.to_lowercase().replace(['’', '‘', 'ʼ', '`'], "'").replace('œ', "oe").replace('ß', "ss");
    DecomposingNormalizerBorrowed::new_nfd().normalize_iter(word.chars()).filter(|c| c.is_alphanumeric() || *c == '\'').collect()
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

/// `word` split into the punctuation before it, itself, and the punctuation after it.
fn peel(word: &str) -> (&str, &str, &str) {
    let inner = word.trim_start_matches(|c: char| !c.is_alphanumeric());
    let core = inner.trim_end_matches(|c: char| !c.is_alphanumeric());
    (&word[..word.len() - inner.len()], core, &inner[core.len()..])
}

struct Word {
    text: String,
    fold: String,
    /// Written as a backing vocal.
    aside: bool,
    /// The line of a written word, the clip of a heard one.
    of: usize,
    /// When it is sung, as far as its line or clip tells.
    from: f64,
    to: f64,
}

fn written(lines: &[Line]) -> Vec<Word> {
    let mut out = vec![];
    for (of, line) in lines.iter().enumerate() {
        // A line without times is sung somewhere between its neighbours.
        let (from, to) = line.time.unwrap_or_else(|| {
            let before = lines[..of].iter().rev().find_map(|l| l.time).map_or(0.0, |t| t.1);
            (before, lines[of..].iter().find_map(|l| l.time).map_or(f64::INFINITY, |t| t.0))
        });
        let mut open = false;
        for word in line.text.split_whitespace() {
            open |= word.contains('(');
            let fold = fold(word);
            if !fold.is_empty() {
                out.push(Word { text: word.into(), fold, aside: open, of, from, to });
            }
            open &= !word.contains(')');
        }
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
                best = (cost[(i - 1) * width + j] + ALONE, 1);
            }
            if j > 0 && cost[i * width + j - 1] + ALONE < best.0 {
                best = (cost[i * width + j - 1] + ALONE, 2);
            }
            if i > 0 && j > 0 {
                let (a, b) = (&lyrics[i - 1], &heard[j - 1]);
                if a.from < b.to + REACH && a.to > b.from - REACH {
                    let differ = if alike(&a.fold, &b.fold) { 0.0 } else { 0.3 + 0.95 * (1.0 - likeness(&a.fold, &b.fold)) };
                    let both = cost[(i - 1) * width + j - 1] + differ;
                    if both <= best.0 {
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

/// A difference: `lyrics` words the transcript has as `heard` ones.
#[derive(Debug)]
struct Hunk {
    /// The line it is in, or the one it comes before.
    line: usize,
    between: bool,
    lyrics: std::ops::Range<usize>,
    heard: std::ops::Range<usize>,
}

fn hunks(lyrics: &[Word], heard: &[Word], lines: usize) -> Vec<Hunk> {
    let pairs = pair(lyrics, heard);
    let mut out: Vec<Hunk> = vec![];
    let (mut i, mut j) = (0usize, 0usize);
    let mut open = false;
    for (n, (a, b)) in pairs.iter().enumerate() {
        let same = matches!((a, b), (Some(a), Some(b)) if alike(&lyrics[*a].fold, &heard[*b].fold));
        if !same {
            let line = match a {
                Some(a) => Some(lyrics[*a].of),
                // Words put in belong to a line when it goes on after them.
                None => {
                    let before = i.checked_sub(1).map(|i| lyrics[i].of);
                    let after = pairs[n..].iter().find_map(|p| p.0).map(|i| lyrics[i].of);
                    before.filter(|b| Some(*b) == after)
                }
            };
            let (at, between) = match line {
                Some(line) => (line, false),
                None => (lyrics.get(i).map_or(lines, |w| w.of), true),
            };
            let (i1, j1) = (a.map_or(i, |a| a + 1), b.map_or(j, |b| b + 1));
            match out.last_mut() {
                Some(h) if open && h.line == at && h.between == between => (h.lyrics.end, h.heard.end) = (i1, j1),
                _ => out.push(Hunk { line: at, between, lyrics: i..i1, heard: j..j1 }),
            }
        }
        open = !same;
        i += usize::from(a.is_some());
        j += usize::from(b.is_some());
    }
    for h in &mut out {
        // Where only sounds are heard, the words aren't sung.
        if heard[h.heard.clone()].iter().all(|w| wordless(&w.fold)) && !lyrics[h.lyrics.clone()].iter().all(|w| wordless(&w.fold)) {
            h.heard.end = h.heard.start;
        }
    }
    let joined = |words: &[Word]| words.iter().map(|w| w.fold.as_str()).collect::<String>();
    out.retain(|h| {
        let (old, new) = (&lyrics[h.lyrics.clone()], &heard[h.heard.clone()]);
        let digits = new.iter().any(|w| w.fold.contains(|c: char| c.is_ascii_digit()));
        !digits && !old.iter().chain(new).all(|w| wordless(&w.fold)) && !alike(&joined(old), &joined(new)) && !(h.between && new.len() < 2)
    });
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

/// Changes to `lines` that both the transcript and the voice speak for, in the order of the lines.
pub fn suggest(em: &Emissions, tokenize: &dyn Fn(&str) -> Vec<u32>, lines: &[Line], clips: &[Clip], options: Options) -> Vec<Suggestion> {
    let lyrics = written(lines);
    let heard: Vec<Word> = clips
        .iter()
        .enumerate()
        .flat_map(|(of, clip)| {
            clip.text.split_whitespace().filter_map(move |word| {
                let fold = fold(word);
                (!fold.is_empty()).then(|| Word { text: word.into(), fold, aside: false, of, from: clip.start, to: clip.end })
            })
        })
        .collect();
    let first = |line: usize| lyrics.partition_point(|w| w.of < line);
    let time = |line: usize| lines.get(line).and_then(|l| l.time);
    let lowercase = lines.iter().filter(|l| l.text.chars().find(|c| c.is_alphabetic()).is_some_and(char::is_uppercase)).count() * 4 < lines.len();
    let hunks = hunks(&lyrics, &heard, lines.len());
    let mut out: Vec<Suggestion> = vec![];
    // What is sung from line `from` to line `to`, with `hunk` taken over or not.
    let spelled = |from: usize, to: usize, hunk: &Hunk, take: bool| -> Vec<Vec<u32>> {
        let (a, b) = (first(from), first(to + 1));
        let own = |r: std::ops::Range<usize>| r.map(|i| &lyrics[i]).filter(|w| !w.aside).map(|w| tokenize(&w.text)).collect::<Vec<_>>();
        let mut words = own(a..hunk.lyrics.start);
        let changed = if take { &heard[hunk.heard.clone()] } else { &lyrics[hunk.lyrics.clone()] };
        words.extend(changed.iter().map(|w| tokenize(&w.text)));
        words.extend(own(hunk.lyrics.end..b));
        words
    };
    let mut edits: Vec<(usize, Vec<(&Hunk, f32)>)> = vec![];
    for hunk in &hunks {
        let whole = !hunk.between && hunk.heard.is_empty() && hunk.lyrics == (first(hunk.line)..first(hunk.line + 1));
        if hunk.heard.is_empty() && lyrics[hunk.lyrics.clone()].iter().all(|w| w.aside) {
            continue;
        }
        let (from, to) = if hunk.between || whole {
            (hunk.line.saturating_sub(1), if whole { hunk.line + 1 } else { hunk.line }.min(lines.len().saturating_sub(1)))
        } else {
            (hunk.line, hunk.line)
        };
        // Up to the neighbours, whose words aren't in the comparison.
        let (Some(start), Some(end)) = ((from..=to).find_map(|l| time(l)), (from..=to).rev().find_map(|l| time(l))) else { continue };
        let (mut start, mut end) = (start.0, end.1);
        if let Some(clip) = heard.get(hunk.heard.start).filter(|_| hunk.between).map(|w| (w.from, heard[hunk.heard.end - 1].to)) {
            (start, end) = (start.min(clip.0), end.max(clip.1));
        }
        let before = from.checked_sub(1).and_then(time).map_or(0.0, |t| t.1);
        let after = time(to + 1).map_or(em.duration(), |t| t.0);
        let start = (start - MARGIN).max(before.min(start));
        let end = (end + MARGIN).min(after.max(end));
        let (f0, f1) = (em.frame_at(start), em.frame_at(end));
        let new = spelled(from, to, hunk, true);
        let after = likelihood(em, &new, f0, f1, options.gap);
        let gain = after - likelihood(em, &spelled(from, to, hunk, false), f0, f1, options.gap);
        if hunk.between {
            if gain >= options.insert {
                let text = new_line(&heard[hunk.heard.clone()], lowercase);
                out.push(Suggestion { change: Change::Insert { before: hunk.line, text, start, end }, gain });
            }
        } else if whole {
            if gain >= options.delete {
                out.push(Suggestion { change: Change::Delete { line: hunk.line }, gain });
            }
        } else if gain >= options.edit {
            match edits.last_mut() {
                Some((line, hunks)) if *line == hunk.line => hunks.push((hunk, gain)),
                _ => edits.push((hunk.line, vec![(hunk, gain)])),
            }
        }
    }
    for (line, hunks) in edits {
        let gain = hunks.iter().map(|h| h.1).sum();
        let mut words: Vec<String> = vec![];
        let mut at = first(line);
        for (hunk, _) in hunks {
            words.extend(lyrics[at..hunk.lyrics.start].iter().map(|w| w.text.clone()));
            words.extend(replaced(&lyrics[hunk.lyrics.clone()], &heard[hunk.heard.clone()], lowercase, hunk.lyrics.start == first(line)));
            at = hunk.lyrics.end;
        }
        words.extend(lyrics[at..first(line + 1)].iter().map(|w| w.text.clone()));
        out.push(Suggestion { change: Change::Edit { line, text: words.join(" ") }, gain });
    }
    out.sort_by_key(place);
    out
}

/// What at least two of the runs suggest, or all of a single one.
pub fn shared(mut runs: Vec<Vec<Suggestion>>) -> Vec<Suggestion> {
    if runs.len() < 2 {
        return runs.pop().unwrap_or_default();
    }
    let words = |text: &str| text.split_whitespace().map(fold).filter(|w| !w.is_empty()).collect::<Vec<_>>();
    let same = |a: &Change, b: &Change| match (a, b) {
        (Change::Edit { line: a, text: s }, Change::Edit { line: b, text: t }) => a == b && words(s) == words(t),
        (Change::Delete { line: a }, Change::Delete { line: b }) => a == b,
        // Two transcripts rarely have a whole new line word for word.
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
    out.sort_by_key(place);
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

/// The heard words, written the way the words they replace were.
fn replaced(old: &[Word], new: &[Word], lowercase: bool, opens: bool) -> Vec<String> {
    let mut out: Vec<String> = new.iter().map(|w| if lowercase { peel(&w.text).1.to_lowercase() } else { peel(&w.text).1.to_string() }).collect();
    if let (Some(first), Some(last)) = (old.first(), old.last()) {
        if let Some(word) = out.first_mut() {
            let was = peel(&first.text);
            if opens && was.1.starts_with(char::is_uppercase) {
                *word = capitalized(word);
            }
            word.insert_str(0, was.0);
        }
        if let Some(word) = out.last_mut() {
            word.push_str(peel(&last.text).2);
        }
    }
    out
}

fn new_line(words: &[Word], lowercase: bool) -> String {
    let text = words.iter().map(|w| w.text.as_str()).collect::<Vec<_>>().join(" ");
    let text = text.trim_end_matches(['.', ',', ';', ':']);
    if lowercase { text.to_lowercase() } else { capitalized(text) }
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
        Emissions { logp, frames, vocab, frame_secs: 0.02 }
    }

    fn line(text: &str, start: f64, end: f64) -> Line {
        Line { text: text.into(), time: Some((start, end)) }
    }

    fn clip(text: &str) -> Clip {
        Clip { start: 0.0, end: 10.0, text: text.into() }
    }

    fn changes(em: &Emissions, lines: &[Line], heard: &str) -> Vec<Change> {
        suggest(em, &tokenize, lines, &[clip(heard)], Options::ONE).into_iter().map(|s| s.change).collect()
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
        let edit = |line: usize, text: &str, gain: f32| Suggestion { change: Change::Edit { line, text: text.into() }, gain };
        let insert = |start: f64| Suggestion { change: Change::Insert { before: 0, text: format!("{start}"), start, end: start + 1.0 }, gain: 9.0 };
        let runs = vec![vec![insert(1.0), edit(1, "Hold me", 3.0), edit(2, "one", 9.0)], vec![insert(1.5), edit(1, "hold me!", 3.0), edit(2, "two", 9.0)]];
        assert_eq!(shared(runs.clone()), [insert(1.0), edit(1, "Hold me", 3.0)]);
        assert_eq!(shared(runs[..1].to_vec()), runs[0]);
        assert!(shared(vec![]).is_empty());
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
