//! Word-level forced alignment with CTC acoustic models.

use std::collections::HashMap;
use std::sync::Arc;
use std::sync::atomic::AtomicBool;

use anyhow::{Context, Result, bail, ensure};
use icu_normalizer::DecomposingNormalizerBorrowed;
use ort::session::{Session, SessionInputValue};
use ort::value::{Tensor, TensorRef};
use serde::{Deserialize, Serialize};

use crate::ctc::{BLANK, Pin, certainty, viterbi};
use crate::fbank::{self, Fbank};
use crate::hold::Loudness;
use crate::lyrics::LOW_CONFIDENCE;
use crate::models::{Kind, Model};
use crate::native;
use crate::nudge::Bands;
use crate::vocab;

pub const SAMPLE_RATE: usize = 16_000;
const CONTEXT: usize = 2 * SAMPLE_RATE;
/// wav2vec2-style encoders emit one frame per 320 samples (20 ms).
pub const HOP: usize = 320;

/// Omnilingual's encoder normalizes each window with this epsilon.
const NORM_EPS: f64 = 1e-5;
/// Seconds of audio per model run (plus context); longer windows cost quadratic attention memory.
const WINDOW: usize = 15 * SAMPLE_RATE;
/// Samples in every model run.
pub const INPUT: usize = WINDOW + 2 * CONTEXT;

/// Frames a model may return for them: the context may be cut short, as nothing pads it, but no window may.
pub const FRAMES: std::ops::RangeInclusive<usize> = (CONTEXT + WINDOW) / HOP..=INPUT / HOP;

/// What the wildcard costs per frame in models that hold their letters. Free, it would take all but the clearest
/// moment of each letter, which is often not its first. -0.6 scored best of 0 to -2.5 in the eval tool's `STAR` sweep.
const HELD_STAR: f32 = -0.6;

/// What a CTC model wants to hear and how it says "nothing".
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub struct Ctc {
    pub input: Input,
    /// The output class for "no character here".
    pub blank: u32,
    /// The model marks each letter for as long as it is sung. Most mark only a moment of it.
    #[serde(default)]
    pub holds: bool,
    /// Frames the model marks letters after they are sung, against Omnilingual.
    #[serde(default)]
    pub late: usize,
    /// The model was trained on whole songs, not on voices alone.
    #[serde(default)]
    pub knows_music: bool,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "kebab-case")]
pub enum Input {
    /// 16 kHz samples, at zero mean and unit variance if `normalize`.
    Waveform { normalize: bool },
    /// The log-mel features of w2v-BERT.
    Fbank,
}

pub struct Aligner {
    session: Session,
    ctc: Ctc,
    audio_input: String,
    /// Some exports also ask which samples are padding. None are.
    mask_input: Option<String>,
    fbank: Fbank,
    alphabet: Arc<Alphabet>,
}

/// How a model spells words. Its emissions mean nothing without it, and it outlives the model.
pub struct Alphabet {
    /// Lowercase character → output class.
    chars: HashMap<char, u32>,
    /// (lowercase, uppercase) class pairs whose probabilities are merged, since lyric capitalization is arbitrary.
    fold: Vec<(u32, u32)>,
    /// Output class → text, for greedy transcripts.
    pieces: Vec<String>,
}

impl Aligner {
    /// Wraps a CTC `session` (audio in, one row of character scores every 20 ms out) with `model`'s vocabulary.
    pub fn new(model: &Model, session: Session) -> Result<Self> {
        let Kind::Aligner(ctc) = model.kind else { bail!("{} is not an aligner", model.name) };
        let mut names = session.inputs().iter().map(|i| i.name().to_string());
        let audio_input = names.next().context("the model takes no input")?;
        let mask_input = names.next();
        ensure!(mask_input.as_ref().is_none_or(|n| n.contains("mask")) && names.next().is_none(), "{} wants inputs we don't have", model.name);
        let mut pieces = vocab::load(&model.dir())?;
        // Some lists leave the blank out, and a few classes before it.
        ensure!((ctc.blank as usize) < pieces.len() + 1000, "{} has no blank class {}", model.name, ctc.blank);
        pieces.resize(pieces.len().max(ctc.blank as usize + 1), String::new());
        // Rows are reordered the same way, so the blank comes first whatever the model.
        pieces.swap(BLANK as usize, ctc.blank as usize);
        Ok(Aligner { session, ctc, audio_input, mask_input, fbank: Fbank::default(), alphabet: Arc::new(Alphabet::new(pieces)) })
    }

    pub fn alphabet(&self) -> Arc<Alphabet> {
        self.alphabet.clone()
    }

    /// Runs the model over windows with 2 s of context on each side, then stitches the centre frames.
    pub fn emissions(&mut self, wav: &[f32], cancel: &AtomicBool, progress: &mut dyn FnMut(f32)) -> Result<Emissions> {
        ensure!(!wav.is_empty(), "empty audio");
        let window = WINDOW;
        let windows = wav.len().div_ceil(window);
        let mut padded = vec![0f32; CONTEXT + windows * window + CONTEXT];
        padded[CONTEXT..CONTEXT + wav.len()].copy_from_slice(wav);
        let ctx_frames = CONTEXT / HOP;
        let win_frames = window / HOP;
        let star = if self.ctc.holds { HELD_STAR } else { 0.0 };
        let separate = self.session.outputs().get(1).is_some_and(|o| o.name() == native::ADLIBS);
        let mut heard = vec![Vec::new(); 1 + usize::from(separate)];
        let mut vocab = 0;
        for w in 0..windows {
            ensure!(!cancel.load(std::sync::atomic::Ordering::Relaxed), "cancelled");
            let mut input = padded[w * window..w * window + INPUT].to_vec();
            let shape = match self.ctc.input {
                Input::Waveform { normalize } => {
                    if normalize {
                        standardize(&mut input, NORM_EPS);
                    }
                    vec![1, INPUT]
                }
                Input::Fbank => {
                    input = self.fbank.features(&input);
                    vec![1, fbank::frames(INPUT), fbank::MELS * fbank::STRIDE]
                }
            };
            let steps = shape[1];
            let mut inputs: Vec<(String, SessionInputValue)> = vec![(self.audio_input.clone(), TensorRef::from_array_view((shape, &input[..]))?.into())];
            if let Some(mask) = &self.mask_input {
                inputs.push((mask.clone(), Tensor::from_array(([1, steps], vec![1i64; steps]))?.into()));
            }
            let outputs = self.session.run(inputs)?;
            for (n, logp) in heard.iter_mut().enumerate() {
                let (shape, out) = outputs[n].try_extract_tensor::<f32>()?;
                ensure!(shape.len() == 3, "the model returned a {}-dimensional result, not one row per frame", shape.len());
                let (frames, v) = (shape[1] as usize, shape[2] as usize);
                vocab = v + 1;
                ensure!(FRAMES.contains(&frames) && frames >= ctx_frames + win_frames + self.ctc.late, "the model returned {frames} frames for a window; {} are needed", INPUT / HOP - 1);
                ensure!(v >= self.alphabet.pieces.len(), "the model scores {v} characters but lists {}", self.alphabet.pieces.len());
                let mut row = vec![0f32; v];
                for f in (ctx_frames..ctx_frames + win_frames).map(|f| f + self.ctc.late) {
                    row.copy_from_slice(&out[f * v..(f + 1) * v]);
                    let max = row.iter().cloned().fold(f32::NEG_INFINITY, f32::max);
                    let lse = max + row.iter().map(|x| (x - max).exp()).sum::<f32>().ln();
                    row.iter_mut().for_each(|x| *x -= lse);
                    row.swap(BLANK as usize, self.ctc.blank as usize);
                    for &(lo, up) in &self.alphabet.fold {
                        let (a, b) = (row[lo as usize], row[up as usize]);
                        let m = a.max(b);
                        row[lo as usize] = m + ((a - m).exp() + (b - m).exp()).ln();
                    }
                    logp.extend_from_slice(&row);
                    logp.push(star);
                }
            }
            progress((w + 1) as f32 / windows as f32);
        }
        let frames = wav.len().div_ceil(HOP).min(heard[0].len() / vocab);
        heard.iter_mut().for_each(|logp| logp.truncate(frames * vocab));
        let adlibs = if separate { heard.pop() } else { None };
        Ok(Emissions { logp: heard.remove(0), adlibs, frames, vocab, frame_secs: HOP as f64 / SAMPLE_RATE as f64, loudness: None, bands: None })
    }
}

impl Alphabet {
    /// `pieces` holds the text of every output class, the blank first.
    fn new(pieces: Vec<String>) -> Self {
        let mut chars = HashMap::new();
        for (id, piece) in pieces.iter().enumerate() {
            let mut it = piece.chars();
            if let (Some(c), None) = (it.next(), it.next())
                && (c.is_alphanumeric() || c == '\'')
            {
                chars.entry(c).or_insert(id as u32);
            }
        }
        let fold = chars
            .iter()
            .filter_map(|(&c, &lower)| {
                let mut up = c.to_uppercase();
                let (Some(u), None) = (up.next(), up.next()) else { return None };
                (u != c).then(|| chars.get(&u).map(|&upper| (lower, upper))).flatten()
            })
            .collect();
        Alphabet { chars, fold, pieces }
    }

    pub fn tokenize(&self, word: &str) -> Vec<u32> {
        let lower = word.replace(['’', '‘', 'ʼ'], "'").to_lowercase();
        // A character of a script the vocabulary lacks is romanized.
        let spell = |c: char| -> Vec<u32> {
            let own = self.letters(c);
            if own.is_empty() && c.is_alphanumeric() { deunicode::deunicode_char(c).unwrap_or("").to_lowercase().chars().filter_map(|c| self.letter(c)).collect() } else { own }
        };
        lower.chars().flat_map(spell).collect()
    }

    fn letter(&self, c: char) -> Option<u32> {
        self.chars.get(&c).or_else(|| c.to_uppercase().next().and_then(|u| self.chars.get(&u))).copied()
    }

    /// A character written with those of its own script that the vocabulary has: itself, or else without its accents or
    /// taken apart (Hangul syllables).
    fn letters(&self, c: char) -> Vec<u32> {
        match self.letter(c) {
            Some(id) => vec![id],
            None if c.is_alphanumeric() => DecomposingNormalizerBorrowed::new_nfkd().normalize_iter(std::iter::once(c)).filter_map(|c| self.letter(c)).collect(),
            None => Vec::new(),
        }
    }

    /// Whether it can write `word` in the script it is in.
    pub fn knows(&self, word: &str) -> bool {
        word.to_lowercase().chars().filter(|c| c.is_alphabetic()).all(|c| !self.letters(c).is_empty())
    }

    /// What the model hears, ignoring the lyrics: best class per frame, repeats collapsed, blanks dropped.
    pub fn greedy_transcript(&self, em: &Emissions) -> String {
        let mut out = String::new();
        let mut prev = u32::MAX;
        for row in em.logp.chunks(em.vocab) {
            let best = row[..em.vocab - 1].iter().enumerate().max_by(|a, b| a.1.total_cmp(b.1)).map_or(0, |(i, _)| i as u32);
            if best != prev && best != BLANK {
                out.push_str(self.pieces.get(best as usize).map_or("", String::as_str));
            }
            prev = best;
        }
        out.split_whitespace().collect::<Vec<_>>().join(" ")
    }
}

/// Frame-level log-probabilities over the model vocabulary plus a trailing `<star>` wildcard column.
pub struct Emissions {
    pub logp: Vec<f32>,
    /// The same for the backing vocals alone, from models that tell them from the lead.
    pub adlibs: Option<Vec<f32>>,
    pub frames: usize,
    /// Columns per frame, including the star.
    pub vocab: usize,
    pub frame_secs: f64,
    /// How loud what the model heard was, to tell how long words are held. Without it they end at their last letter.
    pub loudness: Option<Arc<Loudness>>,
    /// The sound itself, to find where words begin more exactly than the letters say.
    pub bands: Option<Arc<Bands>>,
}

impl Emissions {
    pub fn frame_at(&self, secs: f64) -> usize {
        ((secs / self.frame_secs).round().max(0.0) as usize).min(self.frames)
    }

    pub fn duration(&self) -> f64 {
        self.frames as f64 * self.frame_secs
    }

    /// Makes the wildcard cost `logp` per frame.
    pub fn set_star(&mut self, logp: f32) {
        self.logp.iter_mut().skip(self.vocab - 1).step_by(self.vocab).for_each(|v| *v = logp);
    }

    fn star(&self) -> u32 {
        self.vocab as u32 - 1
    }
}

/// Zero-mean, unit-variance, as the model's feature extractor does.
fn standardize(x: &mut [f32], eps: f64) {
    let n = x.len() as f64;
    let mean = x.iter().map(|&v| v as f64).sum::<f64>() / n;
    let var = x.iter().map(|&v| (v as f64 - mean).powi(2)).sum::<f64>() / n;
    let inv = 1.0 / (var + eps).sqrt();
    for v in x {
        *v = ((*v as f64 - mean) * inv) as f32;
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Serialize)]
pub struct WordTime {
    pub start: f64,
    pub end: f64,
    /// How surely the word starts there, not somewhere else: 0 when hardly anything else is possible, and
    /// [`LOW_CONFIDENCE`] when that is one time in ten.
    pub confidence: f32,
}

/// Where `<star>` wildcards go in the target sequence; they absorb audio the lyrics don't cover.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum Stars {
    /// Before every word: robust to ad-libs and untranscribed vocals between words.
    Word,
    /// Only between lines.
    Line,
}

/// The log-probability above which a letter is taken as sung already.
const HEARD: f32 = -1.0;

/// What singing the lyrics leave out costs per frame when telling how sure a word's place is.
const UNKNOWN: f32 = 0.3;

/// The log-odds of nine in ten.
const NINE_IN_TEN: f32 = 2.197_224_6;

/// A probability as [`WordTime::confidence`]: its log-odds, moved so that nine in ten is [`LOW_CONFIDENCE`].
fn confidence(p: f32) -> f32 {
    const LEAST: f32 = -15.0;
    ((p / (1.0 - p)).ln() - NINE_IN_TEN + LOW_CONFIDENCE).clamp(LEAST, 0.0)
}

/// The probability a [`WordTime::confidence`] stands for. The surest words are at 0.994 or more.
pub fn chance(confidence: f32) -> f32 {
    1.0 / (1.0 + (LOW_CONFIDENCE - NINE_IN_TEN - confidence).exp())
}

/// How strongly a line is held near the time it is said to begin.
#[derive(Debug, Clone, Copy)]
pub struct Pull {
    /// How far off a line may begin at no cost, in seconds.
    pub slack: f64,
    /// Log-probability taken off per second beyond that.
    pub per_second: f64,
    /// The most a line can cost, so one wrong time can't drag its words off the voice.
    pub max: f32,
}

/// Aligns `lines` of tokenized words inside `[from, to)` seconds. Words with no tokens get `None`.
pub fn align(em: &Emissions, lines: &[Vec<Vec<u32>>], from: f64, to: f64, stars: Stars) -> Result<Vec<Vec<Option<WordTime>>>> {
    place(em, lines, &[], NO_PULL, from, to, stars, true)
}

/// [`align`] with a wildcard before every word and without saying how sure it is, which takes most of the time.
pub fn glance(em: &Emissions, lines: &[Vec<Vec<u32>>], from: f64, to: f64) -> Result<Vec<Vec<Option<WordTime>>>> {
    place(em, lines, &[], NO_PULL, from, to, Stars::Word, false)
}

/// [`align`] with the time each line should begin near, where one is known (`begins` has one entry per line, or none).
pub fn align_near(
    em: &Emissions,
    lines: &[Vec<Vec<u32>>],
    begins: &[Option<f64>],
    pull: Pull,
    from: f64,
    to: f64,
    stars: Stars,
) -> Result<Vec<Vec<Option<WordTime>>>> {
    place(em, lines, begins, pull, from, to, stars, true)
}

const NO_PULL: Pull = Pull { slack: 0.0, per_second: 0.0, max: 0.0 };

#[allow(clippy::too_many_arguments)]
fn place(
    em: &Emissions,
    lines: &[Vec<Vec<u32>>],
    begins: &[Option<f64>],
    pull: Pull,
    from: f64,
    to: f64,
    stars: Stars,
    rate: bool,
) -> Result<Vec<Vec<Option<WordTime>>>> {
    let (f0, f1) = (em.frame_at(from), em.frame_at(to));
    ensure!(f1 > f0, "empty alignment range");
    let star = em.star();
    let mut targets = Vec::new();
    // For each word, the range of its tokens inside `targets`.
    let mut spans: Vec<Vec<Option<std::ops::Range<usize>>>> = Vec::with_capacity(lines.len());
    for line in lines {
        let mut line_spans = Vec::with_capacity(line.len());
        let mut first_in_line = true;
        for toks in line {
            if toks.is_empty() {
                line_spans.push(None);
                continue;
            }
            if stars == Stars::Word || first_in_line {
                targets.push(star);
            }
            first_in_line = false;
            let start = targets.len();
            targets.extend(toks);
            line_spans.push(Some(start..targets.len()));
        }
        spans.push(line_spans);
    }
    targets.push(star);
    let mut out: Vec<Vec<Option<WordTime>>> = lines.iter().map(|l| vec![None; l.len()]).collect();
    if targets.len() == 1 {
        return Ok(out);
    }
    let slice = &em.logp[f0 * em.vocab..f1 * em.vocab];
    let mut pins = vec![None; targets.len()];
    for (words, begin) in spans.iter().zip(begins) {
        if let (Some(first), Some(begin)) = (words.iter().flatten().next(), begin) {
            pins[first.start] = Some(Pin {
                frame: em.frame_at(*begin).saturating_sub(f0),
                slack: (pull.slack / em.frame_secs) as usize,
                slope: (pull.per_second * em.frame_secs) as f32,
                max: pull.max,
            });
        }
    }
    let path = viterbi(slice, em.vocab, &targets, &pins).context("audio range too short for these lyrics")?;

    let mut first = vec![usize::MAX; targets.len()];
    let mut last = vec![0usize; targets.len()];
    for (t, tok) in path.iter().enumerate() {
        if let Some(i) = *tok {
            first[i] = first[i].min(t);
            last[i] = t;
        }
    }
    // The wildcard is free, so it also takes the first frames of a letter the model isn't quite sure of yet.
    let heard_from = |span: &std::ops::Range<usize>| {
        let is_letter = |t: usize| slice[t * em.vocab + targets[span.start] as usize] > HEARD;
        let at = first[span.start];
        (0..at).rev().take_while(|&t| path[t].is_none_or(|i| targets[i] == star) && is_letter(t)).last().unwrap_or(at)
    };
    let starts: Vec<(usize, usize)> = spans.iter().flatten().flatten().map(|span| (span.start, heard_from(span))).collect();
    let sure = if rate { certainty(slice, em.vocab, &targets, &pins, &path, UNKNOWN, &starts) } else { vec![1.0; starts.len()] };
    let mut starts = starts.iter().zip(sure);
    for (l, line_spans) in spans.iter().enumerate() {
        for (w, span) in line_spans.iter().enumerate() {
            let Some(span) = span else { continue };
            let Some((&(_, start), sure)) = starts.next() else { break };
            out[l][w] = Some(WordTime {
                start: (f0 + start) as f64 * em.frame_secs,
                end: (f0 + last[span.end - 1] + 1) as f64 * em.frame_secs,
                confidence: confidence(sure),
            });
        }
    }
    Ok(out)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_script_it_lacks_is_told_from_accents_it_lacks() {
        let latin = Alphabet::new(["", "a", "e", "m", "n", "s", "t", "'"].map(String::from).to_vec());
        assert!(["Même", "n'est", "2026!", "—"].iter().all(|w| latin.knows(w)));
        assert!(["नमस्ते", "мене"].iter().all(|w| !latin.knows(w)));
        assert!(!latin.tokenize("мене").is_empty(), "it is read romanized all the same");
    }
}
