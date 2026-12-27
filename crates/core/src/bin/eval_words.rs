//! Scores written and checked lyrics against songs whose lyrics are known.
//!
//! `eval_words write <transcribers> <aligners> <separator|none> <folder>` writes the lyrics of every song and
//! counts the words that came out wrong. `eval_words check ...` plants mistakes in the known lyrics and counts
//! how many are found, and how many good lines get a suggestion.
//!
//! The folder holds the songs, and their lyrics as `lyrics/<song>.lrc` (`fetch_jamendo.py` makes one). `SONGS`
//! limits the run to names containing it, `AUTO=1` leaves the language to the transcriber, `VERBOSE=1` prints
//! every suggestion.

use std::collections::BTreeMap;
use std::fs;
use std::path::{Path, PathBuf};
use std::sync::atomic::AtomicBool;
use std::time::Instant;

use anyhow::{Context, Result, bail};
use soloveyko_core::batch::{FileKind, kind_of, resolve_models};
use soloveyko_core::lyrics::ops::{self, EditOp};
use soloveyko_core::lyrics::{LyricsDoc, Word, parse_lyrics, plain};
use soloveyko_core::pipeline::{Pipeline, Request, Stems};
use soloveyko_core::{system, words};

fn main() -> Result<()> {
    let args: Vec<String> = std::env::args().skip(1).collect();
    let [mode, transcribers, aligners, separator, folder] = &args[..] else {
        bail!("usage: eval_words <write|check> <transcriber,...> <aligner,...> <separator|none> <folder>");
    };
    let info = system::detect();
    let (aligners, separator) = resolve_models(&info, Some(aligners), Some((separator != "none").then_some(separator)))?;
    let mut pipeline = Pipeline::new(info)?;
    let only = std::env::var("SONGS").unwrap_or_default();
    let mut songs: Vec<PathBuf> = fs::read_dir(folder)?.flatten().map(|f| f.path()).filter(|p| kind_of(p) == Some(FileKind::Audio) && p.to_string_lossy().contains(&only)).collect();
    songs.sort();
    let mut scores = Scores::default();
    for audio in songs {
        let name = audio.file_stem().context("no name")?.to_string_lossy().into_owned();
        let Ok(text) = fs::read_to_string(Path::new(folder).join(format!("lyrics/{name}.lrc"))) else { continue };
        let (known, _) = parse_lyrics(&text, "", Some("lyrics.lrc"))?;
        let language = words::language_of(&known).filter(|_| std::env::var("AUTO").is_err());
        let req = Request { audio, aligners: aligners.clone(), separator: separator.clone(), stems: Stems::default() };
        let chosen: Vec<&str> = transcribers.split(',').collect();
        let started = Instant::now();
        let short: String = name.chars().take(44).collect();
        match mode.as_str() {
            "write" => {
                let doc = words::write(&mut pipeline, &req, chosen[0], language, &AtomicBool::new(false), &mut |_, _| {});
                let doc = doc.unwrap_or_else(|e| {
                    eprintln!("{name}: {e:#}");
                    plain::parse_plain_lyrics("", "")
                });
                let score = Written::of(&known, &doc);
                println!("{:4} {short:44} {score} {:.1} s", language.map_or("?", |l| l.code), started.elapsed().as_secs_f64());
                scores.written.entry(language.map_or("?", |l| l.code)).or_default().add(&score);
                scores.written.entry("all").or_default().add(&score);
                if std::env::var("VERBOSE").is_ok() {
                    println!("{}", plain::to_plain_text(&doc));
                }
            }
            "check" => {
                let (damaged, planted) = damage(&known, &mut scores.dice);
                let found = words::check(&mut pipeline, &req, &chosen, language, &damaged, &AtomicBool::new(false), &mut |_, _| {})?;
                scores.check(&known, &damaged, &planted, &found);
                println!("{:4} {short:44} {} suggestions for {} mistakes, {:.1} s", language.map_or("?", |l| l.code), found.len(), planted.len(), started.elapsed().as_secs_f64());
            }
            _ => bail!("unknown mode {mode}"),
        }
        for notice in pipeline.take_notices() {
            println!("  {notice}");
        }
    }
    scores.print();
    Ok(())
}

fn tokens(text: &str) -> Vec<String> {
    let word = |w: &str| w.chars().filter(|c| c.is_alphanumeric()).flat_map(char::to_lowercase).collect::<String>();
    plain::split_words(text).iter().map(|w| word(&w.text)).filter(|w| !w.is_empty()).collect()
}

/// Pairs equal items of `a` and `b` along the shortest edit, whose length comes with them.
fn edits<T: PartialEq>(a: &[T], b: &[T]) -> (usize, Vec<(usize, usize)>) {
    let width = b.len() + 1;
    let mut cost = vec![0usize; (a.len() + 1) * width];
    for i in 0..=a.len() {
        for j in 0..width {
            cost[i * width + j] = match (i, j) {
                (0, n) | (n, 0) => n,
                _ => (cost[(i - 1) * width + j - 1] + usize::from(a[i - 1] != b[j - 1])).min(cost[(i - 1) * width + j] + 1).min(cost[i * width + j - 1] + 1),
            };
        }
    }
    let (mut i, mut j, mut same) = (a.len(), b.len(), vec![]);
    while i > 0 && j > 0 {
        let here = cost[i * width + j];
        if cost[(i - 1) * width + j - 1] + usize::from(a[i - 1] != b[j - 1]) == here {
            (i, j) = (i - 1, j - 1);
            if a[i] == b[j] {
                same.push((i, j));
            }
        } else if cost[(i - 1) * width + j] + 1 == here {
            i -= 1;
        } else {
            j -= 1;
        }
    }
    same.reverse();
    (cost[cost.len() - 1], same)
}

#[derive(Default)]
struct Written {
    words: usize,
    wrong_words: usize,
    letters: usize,
    wrong_letters: usize,
    /// Line ends that are in both, only in the known lyrics, and only in the written ones.
    ends: [usize; 3],
}

impl Written {
    fn of(known: &LyricsDoc, written: &LyricsDoc) -> Written {
        let flat = |doc: &LyricsDoc| -> (Vec<String>, Vec<bool>) {
            let mut out = (vec![], vec![]);
            for line in ops::all_lines(doc) {
                let words = tokens(&plain::line_to_text(line));
                out.1.extend((0..words.len()).map(|i| i + 1 == words.len()));
                out.0.extend(words);
            }
            out
        };
        let ((a, a_ends), (b, b_ends)) = (flat(known), flat(written));
        let (wrong_words, same) = edits(&a, &b);
        let letters = |w: &[String]| w.concat().chars().collect::<Vec<char>>();
        let (la, lb) = (letters(&a), letters(&b));
        let mut ends = [0; 3];
        for (i, j) in same {
            match (a_ends[i], b_ends[j]) {
                (true, true) => ends[0] += 1,
                (true, false) => ends[1] += 1,
                (false, true) => ends[2] += 1,
                _ => {}
            }
        }
        Written { words: a.len(), wrong_words, letters: la.len(), wrong_letters: edits(&la, &lb).0, ends }
    }

    fn add(&mut self, other: &Written) {
        self.words += other.words;
        self.wrong_words += other.wrong_words;
        self.letters += other.letters;
        self.wrong_letters += other.wrong_letters;
        for (a, b) in self.ends.iter_mut().zip(other.ends) {
            *a += b;
        }
    }
}

impl std::fmt::Display for Written {
    fn fmt(&self, f: &mut std::fmt::Formatter) -> std::fmt::Result {
        let share = |a: usize, b: usize| 100.0 * a as f64 / b.max(1) as f64;
        let [both, missed, extra] = self.ends;
        write!(f, "words wrong {:5.1}%  letters wrong {:5.1}%  line ends found {:3.0}%, right {:3.0}%", share(self.wrong_words, self.words), share(self.wrong_letters, self.letters), share(both, both + missed), share(both, both + extra))
    }
}

/// The same numbers on every run.
struct Dice(u64);

impl Default for Dice {
    fn default() -> Self {
        Dice(7)
    }
}

impl Dice {
    fn roll(&mut self, sides: usize) -> usize {
        self.0 = self.0.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
        (self.0 >> 33) as usize % sides
    }
}

struct Planted {
    kind: &'static str,
    /// The line it is in, or for a missing one the line before it.
    line: Option<String>,
    was: Option<String>,
}

/// The lyrics with a mistake in about every fourth line.
fn damage(known: &LyricsDoc, dice: &mut Dice) -> (LyricsDoc, Vec<Planted>) {
    let mut doc = known.clone();
    let lines: Vec<(String, Vec<Word>)> = ops::all_lines(known).iter().map(|l| (l.id.clone(), plain::split_words(&plain::line_to_text(l)))).collect();
    let bag: Vec<&Word> = lines.iter().flat_map(|l| &l.1).filter(|w| w.text.chars().count() > 2 || w.text.contains(plain::is_unspaced)).collect();
    let mut planted = vec![];
    let mut before = None;
    for (id, words) in &lines {
        let mut new = words.clone();
        let at = dice.roll(words.len().max(1));
        let mut other = bag[dice.roll(bag.len())].clone();
        other.space_after = words.get(at).is_some_and(|w| w.space_after);
        let kind = match dice.roll(20) {
            0 if words.len() > 1 && tokens(&other.text) != tokens(&words[at].text) => {
                new[at] = other;
                "wrong word"
            }
            1 if words.len() > 1 && words[at].text.chars().filter(|c| c.is_alphabetic()).count() > 3 => {
                // One letter becomes another.
                let mut letters: Vec<char> = words[at].text.chars().collect();
                let place = (0..letters.len()).filter(|&i| letters[i].is_alphabetic()).nth(1 + dice.roll(2)).unwrap_or(0);
                letters[place] = if "aeiou".contains(letters[place]) { ['o', 'i', 'u'][dice.roll(3)] } else { ['t', 'm', 'r', 'l'][dice.roll(4)] };
                new[at].text = letters.into_iter().collect();
                "wrong letter"
            }
            2 if words.len() > 2 => {
                new.remove(at);
                "missing word"
            }
            3 => {
                other.space_after = !other.text.contains(plain::is_unspaced);
                new.insert(at, other);
                "extra word"
            }
            4 => "missing line",
            _ => "",
        };
        if kind == "missing line" {
            ops::apply_edits(&mut doc, &[EditOp::DeleteLine { line_id: id.clone() }]).unwrap();
            planted.push(Planted { kind, line: before.clone(), was: Some(plain::words_to_text(words)) });
            continue;
        }
        if !kind.is_empty() && tokens(&plain::words_to_text(&new)) != tokens(&plain::words_to_text(words)) {
            ops::apply_edits(&mut doc, &[EditOp::EditLine { line_id: id.clone(), text: plain::words_to_text(&new) }]).unwrap();
            planted.push(Planted { kind, line: Some(id.clone()), was: Some(plain::words_to_text(words)) });
        }
        before = Some(id.clone());
    }
    (doc, planted)
}

#[derive(Default)]
struct Scores {
    dice: Dice,
    written: BTreeMap<&'static str, Written>,
    /// By kind: planted, found, and put right.
    planted: BTreeMap<&'static str, [usize; 3]>,
    good_lines: usize,
    needless: usize,
}

impl Scores {
    fn check(&mut self, known: &LyricsDoc, damaged: &LyricsDoc, planted: &[Planted], found: &[words::Correction]) {
        let verbose = std::env::var("VERBOSE").is_ok();
        let place = |edit: &EditOp| match edit {
            EditOp::EditLine { line_id, .. } | EditOp::DeleteLine { line_id } => (false, Some(line_id.clone())),
            EditOp::InsertLine { after, .. } => (true, after.clone()),
            _ => (false, None),
        };
        let mut used = vec![false; found.len()];
        for p in planted {
            let entry = self.planted.entry(p.kind).or_default();
            entry[0] += 1;
            let was = tokens(p.was.as_deref().unwrap_or_default());
            let text = |i: usize| match &found[i].edit {
                EditOp::EditLine { text, .. } | EditOp::InsertLine { text, .. } => text.as_str(),
                _ => "",
            };
            let there: Vec<usize> = (0..found.len()).filter(|&i| !used[i] && place(&found[i].edit) == (p.kind == "missing line", p.line.clone())).collect();
            // A missing line may come in several, and lines missing next to each other share a place.
            let runs = (0..there.len()).flat_map(|from| (from + 1..=there.len()).map(move |to| from..to));
            let heard = |run: &std::ops::Range<usize>| there[run.clone()].iter().flat_map(|&i| tokens(text(i))).collect::<Vec<_>>();
            let Some((wrong, run)) = runs.map(|run| (edits(&heard(&run), &was).0, run)).min_by_key(|(wrong, _)| *wrong) else { continue };
            entry[1] += 1;
            entry[2] += usize::from(wrong == 0);
            for &i in &there[run] {
                used[i] = true;
                if verbose {
                    let f = &found[i];
                    println!("  {} {}: {:?} -> {:?} ({:.0}); was {:?}", if wrong == 0 { "right" } else { "found" }, p.kind, f.now.as_deref().unwrap_or(""), text(i), f.gain, p.was.as_deref().unwrap_or(""));
                }
            }
        }
        self.good_lines += ops::all_lines(damaged).len().min(ops::all_lines(known).len()) - planted.iter().filter(|p| p.kind != "missing line").count();
        for (f, _) in found.iter().zip(&used).filter(|(_, used)| !**used) {
            self.needless += 1;
            if verbose {
                println!("  needless: {:?} -> {:?} ({:.0})", f.now, f.edit, f.gain);
            }
        }
    }

    fn print(&self) {
        for (language, score) in &self.written {
            println!("== {language:4} {score}");
        }
        for (kind, [all, found, right]) in &self.planted {
            println!("== {kind:13} {all:4} planted, {:3.0}% found, {:3.0}% put right", 100.0 * *found as f64 / *all as f64, 100.0 * *right as f64 / *all as f64);
        }
        if self.good_lines > 0 {
            println!("== {} good lines, {} needless suggestions", self.good_lines, self.needless);
        }
    }
}
