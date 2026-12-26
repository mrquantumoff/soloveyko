//! Word-level forced alignment with CTC acoustic models.

use std::collections::HashMap;
use std::sync::atomic::AtomicBool;

use anyhow::{Context, Result, ensure};
use ort::session::Session;
use ort::value::TensorRef;
use serde::{Deserialize, Serialize};

use crate::ctc::{Pin, viterbi};
use crate::models::{Kind, Model};
use crate::spm;

pub const SAMPLE_RATE: usize = 16_000;
const CONTEXT: usize = 2 * SAMPLE_RATE;
/// wav2vec2-style encoders emit one frame per 320 samples (20 ms).
const HOP: usize = 320;

/// Omnilingual's encoder normalizes each window with this epsilon.
const NORM_EPS: f64 = 1e-5;
/// Seconds of audio per model run (plus context); longer windows cost quadratic attention memory.
const WINDOW: usize = 15 * SAMPLE_RATE;

pub struct Aligner {
    session: Session,
    /// Lowercase character → output class.
    chars: HashMap<char, u32>,
    /// (lowercase, uppercase) class pairs whose probabilities are merged, since lyric capitalization is arbitrary.
    fold: Vec<(u32, u32)>,
    /// Output class → text, for greedy transcripts.
    pieces: Vec<String>,
}

impl Aligner {
    /// Wraps an Omnilingual CTC `session` (`audio` → `logits`), reading the model's SentencePiece vocabulary.
    pub fn new(model: &Model, session: Session) -> Result<Self> {
        ensure!(model.kind == Kind::Omnilingual, "{} is not an aligner", model.name);
        let pieces = spm::pieces(&std::fs::read(model.dir().join("tokenizer.model"))?)?;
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
        Ok(Aligner { session, chars, fold, pieces })
    }

    pub fn tokenize(&self, word: &str) -> Vec<u32> {
        let lower = word.replace(['’', '‘', 'ʼ'], "'").to_lowercase();
        let lookup = |c: char| self.chars.get(&c).or_else(|| c.to_uppercase().next().and_then(|u| self.chars.get(&u))).copied();
        let direct: Vec<u32> = lower.chars().filter_map(lookup).collect();
        if !direct.is_empty() || lower.chars().all(|c| !c.is_alphanumeric()) {
            return direct;
        }
        // A word in a script the vocabulary lacks: romanize it.
        deunicode::deunicode(&lower).chars().filter_map(lookup).collect()
    }

    /// What the model hears, ignoring the lyrics: best class per frame, repeats collapsed, blanks dropped.
    pub fn greedy_transcript(&self, em: &Emissions) -> String {
        let mut out = String::new();
        let mut prev = u32::MAX;
        for row in em.logp.chunks(em.vocab) {
            let best = row[..em.vocab - 1].iter().enumerate().max_by(|a, b| a.1.total_cmp(b.1)).map_or(0, |(i, _)| i as u32);
            if best != prev && best != crate::ctc::BLANK {
                out.push_str(self.pieces.get(best as usize).map_or("", String::as_str));
            }
            prev = best;
        }
        out.split_whitespace().collect::<Vec<_>>().join(" ")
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
        let mut logp = Vec::new();
        let mut vocab = 0;
        for w in 0..windows {
            ensure!(!cancel.load(std::sync::atomic::Ordering::Relaxed), "cancelled");
            let mut input = padded[w * window..w * window + window + 2 * CONTEXT].to_vec();
            normalize(&mut input, NORM_EPS);
            let len = input.len();
            let outputs = self.session.run(ort::inputs!["audio" => TensorRef::from_array_view(([1usize, len], &input[..]))?])?;
            let (shape, out) = outputs[0].try_extract_tensor::<f32>()?;
            let (frames, v) = (shape[1] as usize, shape[2] as usize);
            vocab = v + 1;
            ensure!(frames >= ctx_frames + win_frames, "model returned {frames} frames for a window");
            let mut row = vec![0f32; v];
            for f in ctx_frames..ctx_frames + win_frames {
                row.copy_from_slice(&out[f * v..(f + 1) * v]);
                let max = row.iter().cloned().fold(f32::NEG_INFINITY, f32::max);
                let lse = max + row.iter().map(|x| (x - max).exp()).sum::<f32>().ln();
                row.iter_mut().for_each(|x| *x -= lse);
                for &(lo, up) in &self.fold {
                    let (a, b) = (row[lo as usize], row[up as usize]);
                    let m = a.max(b);
                    row[lo as usize] = m + ((a - m).exp() + (b - m).exp()).ln();
                }
                logp.extend_from_slice(&row);
                logp.push(0.0);
            }
            progress((w + 1) as f32 / windows as f32);
        }
        let frames = wav.len().div_ceil(HOP).min(logp.len() / vocab);
        logp.truncate(frames * vocab);
        Ok(Emissions { logp, frames, vocab, frame_secs: HOP as f64 / SAMPLE_RATE as f64 })
    }
}

/// Frame-level log-probabilities over the model vocabulary plus a trailing `<star>` wildcard column.
pub struct Emissions {
    pub logp: Vec<f32>,
    pub frames: usize,
    /// Columns per frame, including the star.
    pub vocab: usize,
    pub frame_secs: f64,
}

impl Emissions {
    pub fn frame_at(&self, secs: f64) -> usize {
        ((secs / self.frame_secs).round().max(0.0) as usize).min(self.frames)
    }

    pub fn duration(&self) -> f64 {
        self.frames as f64 * self.frame_secs
    }

    fn star(&self) -> u32 {
        self.vocab as u32 - 1
    }
}

/// Zero-mean, unit-variance, as the model's feature extractor does.
fn normalize(x: &mut [f32], eps: f64) {
    let n = x.len() as f64;
    let mean = x.iter().map(|&v| v as f64).sum::<f64>() / n;
    let var = x.iter().map(|&v| (v as f64 - mean).powi(2)).sum::<f64>() / n;
    let inv = 1.0 / (var + eps).sqrt();
    for v in x {
        *v = ((*v as f64 - mean) * inv) as f32;
    }
}

#[derive(Debug, Clone, Copy, Serialize)]
pub struct WordTime {
    pub start: f64,
    pub end: f64,
    /// Mean log-probability of the word's frames; near 0 is confident.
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
    align_near(em, lines, &[], Pull { slack: 0.0, per_second: 0.0, max: 0.0 }, from, to, stars)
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
    for (l, line_spans) in spans.iter().enumerate() {
        for (w, span) in line_spans.iter().enumerate() {
            let Some(span) = span else { continue };
            let (a, b) = (first[span.start], last[span.end - 1] + 1);
            let score: f32 = (a..b)
                .map(|t| {
                    let k = path[t].map_or(0, |i| targets[i]) as usize;
                    slice[t * em.vocab + k]
                })
                .sum();
            out[l][w] = Some(WordTime {
                start: (f0 + a) as f64 * em.frame_secs,
                end: (f0 + b) as f64 * em.frame_secs,
                confidence: score / (b - a) as f32,
            });
        }
    }
    Ok(out)
}
