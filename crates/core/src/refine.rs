//! Moves word starts onto the vocal onsets the spectrogram shows.
//!
//! The aligner places words on 20 ms frames, from a model that sees the whole word at once, so a
//! start often lands a little before or after the consonant that begins it. Run on the separated
//! vocals, spectral flux peaks exactly where a new sound begins; a start that has a strong onset
//! close by moves onto it.

use rustfft::FftPlanner;
use rustfft::num_complex::Complex32;

use crate::aligner::WordTime;

const FPS: f64 = 200.0;
const BANDS: usize = 64;
const MIN_HZ: f32 = 100.0;
const MAX_HZ: f32 = 8_000.0;
/// Half-width of the window the flux is normalized over.
const NORM_SECS: f64 = 0.75;

/// Onset strength over time, in robust z-scores against the surrounding second and a half.
pub struct Onsets {
    strength: Vec<f32>,
}

#[derive(Debug, Clone, Copy)]
pub struct Snap {
    /// How far a start may move, each way, in seconds.
    pub window: f64,
    /// Weakest onset worth moving to, in z-scores.
    pub min_strength: f32,
    /// How far before the onset peak the word starts.
    pub lead: f64,
}

impl Default for Snap {
    fn default() -> Self {
        Snap { window: 0.08, min_strength: 3.0, lead: 0.0 }
    }
}

impl Onsets {
    pub fn new(mono: &[f32], rate: u32) -> Onsets {
        let hop = (rate as f64 / FPS).round().max(1.0) as usize;
        let n_fft = ((rate as f32 * 0.032) as usize).next_power_of_two();
        let fft = FftPlanner::<f32>::new().plan_fft_forward(n_fft);
        let window: Vec<f32> = (0..n_fft).map(|i| 0.5 - 0.5 * (std::f32::consts::TAU * i as f32 / n_fft as f32).cos()).collect();
        let hz_per_bin = rate as f32 / n_fft as f32;
        let max_hz = MAX_HZ.min(rate as f32 / 2.0);
        let edge = |i: usize| ((MIN_HZ * (max_hz / MIN_HZ).powf(i as f32 / BANDS as f32)) / hz_per_bin) as usize;
        let bands: Vec<(usize, usize)> = (0..BANDS).map(|b| (edge(b), edge(b + 1).max(edge(b) + 1).min(n_fft / 2))).collect();
        let frames = mono.len().div_ceil(hop);
        let mut buf = vec![Complex32::default(); n_fft];
        let mut scratch = vec![Complex32::default(); fft.get_inplace_scratch_len()];
        let mut prev = vec![0f32; BANDS];
        let mut flux = Vec::with_capacity(frames);
        for f in 0..frames {
            let start = (f * hop) as isize - (n_fft / 2) as isize;
            for (i, slot) in buf.iter_mut().enumerate() {
                let s = start + i as isize;
                let x = if s >= 0 { mono.get(s as usize).copied().unwrap_or(0.0) } else { 0.0 };
                *slot = Complex32::new(x * window[i], 0.0);
            }
            fft.process_with_scratch(&mut buf, &mut scratch);
            let mut rise = 0.0;
            for (b, &(lo, hi)) in bands.iter().enumerate() {
                let power: f32 = buf[lo..hi].iter().map(|c| c.norm_sqr()).sum::<f32>() / (hi - lo) as f32;
                let level = (1.0 + 1000.0 * power).ln();
                rise += (level - prev[b]).max(0.0);
                prev[b] = level;
            }
            flux.push(rise);
        }
        Onsets { strength: normalize(&flux, (NORM_SECS * FPS) as usize) }
    }

    fn at(&self, t: f64) -> f32 {
        self.strength.get((t * FPS).round().max(0.0) as usize).copied().unwrap_or(0.0)
    }

    /// The strongest onset within `window` of `t`, preferring nearer ones, if it clears `min_strength`.
    fn nearest_peak(&self, t: f64, snap: &Snap) -> Option<f64> {
        let steps = (snap.window * FPS).round() as i64;
        let mut best: Option<(f32, f64)> = None;
        for k in -steps..=steps {
            let at = t + k as f64 / FPS;
            if at < 0.0 {
                continue;
            }
            let z = self.at(at);
            if z < snap.min_strength || z < self.at(at - 1.0 / FPS) || z < self.at(at + 1.0 / FPS) {
                continue;
            }
            let score = z * (1.0 - 0.5 * (k.unsigned_abs() as f32 / steps.max(1) as f32));
            if best.is_none_or(|(s, _)| score > s) {
                best = Some((score, at));
            }
        }
        best.map(|(_, at)| at)
    }

    /// Moves each word's start onto a nearby onset, keeping words in order and each one audible.
    pub fn snap_starts(&self, words: &mut [Option<WordTime>], snap: &Snap) {
        const MIN_LEN: f64 = 0.05;
        let timed: Vec<usize> = (0..words.len()).filter(|&i| words[i].is_some()).collect();
        for (k, &i) in timed.iter().enumerate() {
            let w = words[i].unwrap();
            let Some(peak) = self.nearest_peak(w.start, snap) else { continue };
            let floor = k.checked_sub(1).map_or(0.0, |p| words[timed[p]].unwrap().start + MIN_LEN);
            let start = (peak - snap.lead).max(floor).min(w.end - MIN_LEN);
            if (start - w.start).abs() < 1e-6 {
                continue;
            }
            if let Some(p) = k.checked_sub(1).map(|p| timed[p]) {
                let prev = words[p].as_mut().unwrap();
                // A previous word held up to this one keeps touching it; one that overlaps the new start ends there.
                if (prev.end - w.start).abs() < 1e-6 || prev.end > start {
                    prev.end = start.max(prev.start + MIN_LEN);
                }
            }
            words[i].as_mut().unwrap().start = start;
        }
    }
}

/// `(x - median) / MAD` over a sliding window, so loud and quiet passages compare alike.
fn normalize(x: &[f32], half: usize) -> Vec<f32> {
    let step = (half / 8).max(1);
    let mut out = vec![0f32; x.len()];
    let mut window = Vec::with_capacity(2 * half + 1);
    for chunk in (0..x.len()).step_by(step) {
        let (lo, hi) = (chunk.saturating_sub(half), (chunk + half + 1).min(x.len()));
        window.clear();
        window.extend_from_slice(&x[lo..hi]);
        window.sort_by(f32::total_cmp);
        let median = window[window.len() / 2];
        for v in &mut window {
            *v = (*v - median).abs();
        }
        window.sort_by(f32::total_cmp);
        let mad = window[window.len() / 2].max(1e-3);
        for i in chunk..(chunk + step).min(x.len()) {
            out[i] = (x[i] - median) / (1.4826 * mad);
        }
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Quiet noise with a loud tone burst starting at `onset` seconds.
    fn burst(onset: f64) -> Vec<f32> {
        let rate = 16_000;
        let mut seed = 1u32;
        (0..rate * 2)
            .map(|i| {
                seed = seed.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
                let noise = (seed >> 9) as f32 / (1u32 << 23) as f32 - 0.5;
                let t = i as f64 / rate as f64;
                let tone = if t >= onset { (std::f32::consts::TAU * 440.0 * t as f32).sin() } else { 0.0 };
                0.01 * noise + 0.5 * tone
            })
            .collect()
    }

    fn word(start: f64, end: f64) -> Option<WordTime> {
        Some(WordTime { start, end, confidence: 0.0 })
    }

    #[test]
    fn a_start_near_an_onset_moves_onto_it() {
        let onsets = Onsets::new(&burst(1.0), 16_000);
        let mut words = vec![word(0.5, 0.96), word(0.96, 1.4)];
        onsets.snap_starts(&mut words, &Snap::default());
        let start = words[1].unwrap().start;
        assert!((start - 1.0).abs() <= 0.02, "start moved to {start}");
        assert_eq!(words[0].unwrap().end, start, "the held previous word still reaches it");
    }

    #[test]
    fn a_start_far_from_any_onset_stays() {
        let onsets = Onsets::new(&burst(1.0), 16_000);
        let mut words = vec![word(1.5, 1.8)];
        onsets.snap_starts(&mut words, &Snap::default());
        assert_eq!(words[0].unwrap().start, 1.5);
    }
}
