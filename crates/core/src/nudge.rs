//! Moves word starts a little, to where a person would put them.
//!
//! CTC models mark a letter when they are sure of it, which is not quite when it begins: vowels, hisses and pops are each off
//! in their own way. A small network looks at the sound and the letters around a start and says how far off it is.
//! `tools/train/nudge.py` fits it.

use rustfft::FftPlanner;
use rustfft::num_complex::Complex32;

use crate::aligner::{Emissions, SAMPLE_RATE, WordTime};
use crate::ctc::BLANK;

/// Sound is cut this fine, in samples: 10 ms.
const STEP: usize = 160;
const SIZE: usize = 512;
/// The bins each band begins at, and where the last one ends. Narrow below and wide above, like hearing.
const EDGES: [usize; BANDS + 1] = [0, 3, 6, 10, 16, 26, 42, 68, 110, 180, 256];
const BANDS: usize = 10;
/// Steps of sound and frames of letters looked at on each side of a start.
const SOUND: usize = 15;
const LETTERS: usize = 7;
/// Values between the network's layers.
const INNER: usize = 64;
/// The network answers in tenths of a second.
const UNIT: f32 = 0.1;
/// Starts don't move further than this, in seconds.
const REACH: f64 = 0.12;
/// Words last at least this long while they move, in seconds.
const LEAST: f64 = 0.02;
/// What the network takes for one word.
const INPUTS: usize = (2 * SOUND + 1) * BANDS + (2 * LETTERS + 1) * 4;

/// How loud each band of what an aligner hears is over time, in nats against its usual level.
#[derive(Debug, Clone)]
pub struct Bands {
    rows: Vec<[f32; BANDS]>,
}

impl Bands {
    /// `wav` is what the aligner takes: 16 kHz mono.
    pub fn new(wav: &[f32]) -> Self {
        let fft = FftPlanner::<f32>::new().plan_fft_forward(SIZE);
        let window: Vec<f32> = (0..SIZE).map(|i| 0.5 - 0.5 * (std::f32::consts::TAU * i as f32 / (SIZE - 1) as f32).cos()).collect();
        let mut buf = vec![Complex32::default(); SIZE];
        let mut scratch = vec![Complex32::default(); fft.get_inplace_scratch_len()];
        let mut rows: Vec<[f32; BANDS]> = (0..=wav.len() / STEP)
            .map(|step| {
                for (i, (slot, w)) in buf.iter_mut().zip(&window).enumerate() {
                    let x = (step * STEP + i).checked_sub(SIZE / 2).and_then(|at| wav.get(at)).copied().unwrap_or(0.0);
                    *slot = Complex32::new(x * w, 0.0);
                }
                fft.process_with_scratch(&mut buf, &mut scratch);
                std::array::from_fn(|b| {
                    let bins = &buf[EDGES[b]..EDGES[b + 1]];
                    (bins.iter().map(|c| c.norm_sqr()).sum::<f32>() / bins.len() as f32 + 1e-7).ln()
                })
            })
            .collect();
        for band in 0..BANDS {
            let mut levels: Vec<f32> = rows.iter().map(|r| r[band]).collect();
            let middle = levels.len() / 2;
            let usual = *levels.select_nth_unstable_by(middle, f32::total_cmp).1;
            rows.iter_mut().for_each(|r| r[band] -= usual);
        }
        Bands { rows }
    }
}

/// The usual value and spread of every input, then each layer's weights, one row per value it gives, and what it adds.
const NETWORK: &[u8] = include_bytes!("../assets/nudge.f32");

struct Network(Vec<f32>);

impl Network {
    fn load() -> Self {
        Network(NETWORK.chunks_exact(4).map(|b| f32::from_le_bytes([b[0], b[1], b[2], b[3]])).collect())
    }

    /// How far to move a start, in seconds.
    fn answer(&self, inputs: &[f32]) -> f64 {
        let (usual, rest) = self.0.split_at(INPUTS);
        let (spread, mut rest) = rest.split_at(INPUTS);
        let mut values: Vec<f32> = inputs.iter().zip(usual).zip(spread).map(|((x, usual), spread)| (x - usual) / spread).collect();
        for outputs in [INNER, INNER, 1] {
            let (weights, after) = rest.split_at(outputs * values.len());
            let (bias, after) = after.split_at(outputs);
            values = weights.chunks_exact(values.len()).zip(bias).map(|(row, bias)| bias + row.iter().zip(&values).map(|(w, x)| w * x).sum::<f32>()).collect();
            if outputs > 1 {
                values.iter_mut().for_each(|x| *x = x.max(0.0));
            }
            rest = after;
        }
        f64::from(values[0] * UNIT)
    }
}

/// Moves the starts of `times`, those of the words of `lines` straight from the aligner. Words stay in order, and none
/// starts after its last letter.
pub fn nudge(em: &Emissions, lines: &[Vec<Vec<u32>>], times: &mut [Vec<Option<WordTime>>]) {
    let Some(bands) = &em.bands else { return };
    let network = Network::load();
    let moves: Vec<f64> = all_inputs(em, bands, lines, times).map(|inputs| network.answer(&inputs).clamp(-REACH, REACH)).collect();
    let mut before: Option<&mut WordTime> = None;
    for (word, by) in times.iter_mut().flatten().flatten().zip(moves) {
        let earliest = before.as_ref().map_or(0.0, |w| w.start + LEAST);
        word.start = (word.start + by).max(earliest).min(word.end - LEAST);
        if let Some(before) = before {
            before.end = before.end.min(word.start);
        }
        before = Some(word);
    }
}

/// What the network takes for the word of `tokens` that starts at `start` and comes after one that ends in `before`.
fn inputs(em: &Emissions, bands: &Bands, tokens: &[u32], before: Option<u32>, start: f64) -> Vec<f32> {
    let mut out = Vec::with_capacity(INPUTS);
    let around = |at: usize, side: usize, len: usize| (at..=at + 2 * side).map(move |i| i.saturating_sub(side).min(len - 1));
    let step = (start * SAMPLE_RATE as f64 / STEP as f64).round() as usize;
    for i in around(step, SOUND, bands.rows.len()) {
        out.extend(bands.rows[i].iter().map(|level| level / 4.0));
    }
    let first = tokens[0];
    for f in around(em.frame_at(start), LETTERS, em.frames) {
        let chance = |token: u32| em.logp[f * em.vocab + token as usize].exp();
        out.extend([chance(first), chance(BLANK), chance(*tokens.get(1).unwrap_or(&first)), before.map_or(0.0, chance)]);
    }
    out
}

/// What the network takes for every timed word of `lines`, in order.
pub fn all_inputs<'a>(em: &'a Emissions, bands: &'a Bands, lines: &'a [Vec<Vec<u32>>], times: &'a [Vec<Option<WordTime>>]) -> impl Iterator<Item = Vec<f32>> + 'a {
    let words = lines.iter().flatten().zip(times.iter().flatten()).filter_map(|(tokens, time)| Some((tokens, time.as_ref()?)));
    words.scan(None, move |before, (tokens, time)| {
        let inputs = inputs(em, bands, tokens, *before, time.start);
        *before = tokens.last().copied();
        Some(inputs)
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::Arc;

    /// Two seconds in which "a", class 1, is heard at `at` over sound that begins at `sound`.
    fn heard(at: usize, sound: f64) -> Emissions {
        let vocab = 4;
        let logp = (0..100).flat_map(|f| if f == at { [-5.0, -0.05, -8.0, 0.0] } else { [-0.05, -8.0, -8.0, 0.0] }).collect();
        let wav: Vec<f32> = (0..32_000).map(|i| if i as f64 / 16_000.0 >= sound { 0.3 * (i as f32 * 0.3).sin() } else { 0.0 }).collect();
        Emissions { logp, adlibs: None, frames: 100, vocab, frame_secs: 0.02, loudness: None, bands: Some(Arc::new(Bands::new(&wav))) }
    }

    fn word(start: f64, end: f64) -> Option<WordTime> {
        Some(WordTime { start, end, confidence: 0.0 })
    }

    #[test]
    fn the_network_has_all_its_weights() {
        let layers = (INPUTS + 1) * INNER + (INNER + 1) * INNER + INNER + 1;
        assert_eq!(Network::load().0.len(), 2 * INPUTS + layers);
    }

    #[test]
    fn a_start_moves_towards_the_sound_it_belongs_to() {
        let start = |sound: f64| {
            let mut times = vec![vec![word(1.0, 1.1)]];
            nudge(&heard(50, sound), &[vec![vec![1]]], &mut times);
            times[0][0].unwrap().start
        };
        assert!(start(0.92) < start(1.06), "{} {}", start(0.92), start(1.06));
        assert!([0.5, 0.92, 1.0, 1.06].iter().all(|&sound| (start(sound) - 1.0).abs() <= REACH));
    }

    #[test]
    fn words_stay_in_order() {
        // One-frame words with no room between them, at both ends of the song, and one without letters.
        let mut times = vec![vec![word(0.0, 0.02), word(0.02, 0.04), None], vec![word(0.04, 0.06), word(1.98, 2.0)]];
        let lines = [vec![vec![1], vec![1, 2], vec![]], vec![vec![2], vec![1]]];
        nudge(&heard(1, 0.0), &lines, &mut times);
        let times: Vec<_> = times.into_iter().flatten().flatten().collect();
        assert!(times.iter().all(|w| w.start >= 0.0 && w.end - w.start > 0.019), "{times:?}");
        assert!(times.windows(2).all(|w| w[0].end <= w[1].start + 1e-9), "{times:?}");
    }
}
