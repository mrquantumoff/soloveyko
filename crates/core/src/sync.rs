//! Turns emissions plus lyric lines into word times, the way the editor shows them.

use anyhow::Result;

use crate::aligner::{self, Emissions, Stars, WordTime};

/// One lyric line: lead words, plus backing-vocal words (the parenthesised parts).
#[derive(Debug, Clone, Default)]
pub struct LineText {
    pub words: Vec<String>,
    pub background: Vec<String>,
}

#[derive(Debug, Clone)]
pub struct LineTimes {
    pub words: Vec<Option<WordTime>>,
    pub background: Vec<Option<WordTime>>,
}

impl LineText {
    /// Splits `(...)` groups into the background lane, like the editor's plain-text import.
    pub fn parse(text: &str) -> Self {
        let mut main = String::new();
        let mut background = Vec::new();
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
            background.extend(rest[open + 1..close].split_whitespace().map(str::to_string));
            rest = &rest[close + 1..];
        }
        main.push_str(rest);
        LineText { words: main.split_whitespace().map(str::to_string).collect(), background }
    }
}

/// Karaoke wants words to hold until the next one starts; CTC ends a word at its last letter.
pub fn fill_short_gaps(words: &mut [Option<WordTime>]) {
    const MAX_GAP: f64 = 0.35;
    const MIN_LEN: f64 = 0.08;
    let timed: Vec<usize> = (0..words.len()).filter(|&i| words[i].is_some()).collect();
    for pair in timed.windows(2) {
        let next_start = words[pair[1]].unwrap().start;
        let w = words[pair[0]].as_mut().unwrap();
        if next_start - w.end < MAX_GAP {
            w.end = next_start;
        }
    }
    for w in words.iter_mut().flatten() {
        w.end = w.end.max(w.start + MIN_LEN);
    }
}

/// Aligns `lines` within `range` (the whole song when `None`).
///
/// Lead words are aligned in one sequential pass. Backing vocals overlap the lead, so each
/// line's background gets its own pass from 1 s before the line to 3 s after it. A line that is
/// all background is sung on its own, so it joins the sequential pass instead.
pub fn sync_lines(
    em: &Emissions,
    tokenize: &dyn Fn(&str) -> Vec<u32>,
    lines: &[LineText],
    range: Option<(f64, f64)>,
    progress: &mut dyn FnMut(f32),
) -> Result<Vec<LineTimes>> {
    let (from, to) = range.map_or((0.0, em.duration()), |(a, b)| (a.max(0.0), b.min(em.duration())));
    let tok = |words: &[String]| words.iter().map(|w| tokenize(w)).collect::<Vec<_>>();
    let only_background = |l: &LineText| l.words.is_empty() && !l.background.is_empty();
    let sequential: Vec<_> = lines.iter().map(|l| tok(if only_background(l) { &l.background } else { &l.words })).collect();
    let main = aligner::align(em, &sequential, from, to, Stars::Word)?;
    let mut out = Vec::with_capacity(lines.len());
    for (i, (line, mut words)) in lines.iter().zip(main).enumerate() {
        fill_short_gaps(&mut words);
        let times = if only_background(line) {
            LineTimes { words: Vec::new(), background: words }
        } else {
            let mut background = vec![None; line.background.len()];
            let start = words.iter().flatten().map(|w| w.start).next();
            let end = words.iter().flatten().map(|w| w.end).last();
            if let (false, Some(s), Some(e)) = (line.background.is_empty(), start, end) {
                let window = ((s - 1.0).max(from), (e + 3.0).min(to));
                if let Ok(mut bg) = aligner::align(em, &[tok(&line.background)], window.0, window.1, Stars::Word) {
                    background = bg.remove(0);
                    fill_short_gaps(&mut background);
                }
            }
            LineTimes { words, background }
        };
        out.push(times);
        progress((i + 1) as f32 / lines.len().max(1) as f32);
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
        let l = LineText::parse("(ooh ooh)");
        assert!(l.words.is_empty());
        assert_eq!(l.background, ["ooh", "ooh"]);
        assert_eq!(LineText::parse("open (paren").words, ["open", "(paren"]);
    }

    #[test]
    fn gaps_close_only_when_short() {
        let wt = |start, end| Some(WordTime { start, end, confidence: 0.0 });
        let mut w = vec![wt(0.0, 0.5), wt(0.7, 0.72), None, wt(2.0, 2.5)];
        fill_short_gaps(&mut w);
        assert_eq!(w[0].unwrap().end, 0.7);
        assert!((w[1].unwrap().end - 0.78).abs() < 1e-9);
        assert_eq!(w[3].unwrap().end, 2.5);
    }
}
