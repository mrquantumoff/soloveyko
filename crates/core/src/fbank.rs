//! The Kaldi-style log-mel features w2v-BERT models listen to (`SeamlessM4TFeatureExtractor`).

use rustfft::FftPlanner;
use rustfft::num_complex::Complex32;

pub const MELS: usize = 80;
/// Mel frames joined into one model frame.
pub const STRIDE: usize = 2;
const FRAME: usize = 400;
const HOP: usize = 160;
const N_FFT: usize = 512;
const SAMPLE_RATE: f64 = 16_000.0;
const MIN_HZ: f64 = 20.0;
const PREEMPHASIS: f32 = 0.97;
const FLOOR: f32 = 1.192_092_9e-7;

pub struct Fbank {
    window: Vec<f32>,
    filters: Vec<Vec<f32>>,
    fft: std::sync::Arc<dyn rustfft::Fft<f32>>,
}

impl Default for Fbank {
    fn default() -> Self {
        let hann = |i: usize| 0.5 - 0.5 * (2.0 * std::f64::consts::PI * i as f64 / (FRAME - 1) as f64).cos();
        let mel = |hz: f64| 1127.0 * (1.0 + hz / 700.0).ln();
        let (lo, hi) = (mel(MIN_HZ), mel(SAMPLE_RATE / 2.0));
        let edge = |i: usize| lo + (hi - lo) * i as f64 / (MELS + 1) as f64;
        let filters = (0..MELS)
            .map(|m| {
                let (left, centre, right) = (edge(m), edge(m + 1), edge(m + 2));
                (0..=N_FFT / 2)
                    .map(|k| {
                        let at = mel(k as f64 * SAMPLE_RATE / N_FFT as f64);
                        ((at - left) / (centre - left)).min((right - at) / (right - centre)).max(0.0) as f32
                    })
                    .collect()
            })
            .collect();
        Fbank { window: (0..FRAME).map(|i| hann(i).powf(0.85) as f32).collect(), filters, fft: FftPlanner::new().plan_fft_forward(N_FFT) }
    }
}

/// Model frames in `samples` samples of 16 kHz audio.
pub fn frames(samples: usize) -> usize {
    if samples < FRAME { 0 } else { (1 + (samples - FRAME) / HOP) / STRIDE }
}

impl Fbank {
    /// `frames(wav.len())` rows of `MELS * STRIDE` values, each mel band at zero mean and unit variance.
    pub fn features(&self, wav: &[f32]) -> Vec<f32> {
        let rows = frames(wav.len()) * STRIDE;
        let all_rows = if wav.len() < FRAME { 0 } else { 1 + (wav.len() - FRAME) / HOP };
        let mut out = Vec::with_capacity(all_rows * MELS);
        let mut buf = vec![Complex32::default(); N_FFT];
        for r in 0..all_rows {
            let frame = &wav[r * HOP..r * HOP + FRAME];
            let mean = frame.iter().sum::<f32>() / FRAME as f32;
            // The checkpoints were trained on 16-bit sample values.
            let x = |i: usize| (frame[i] - mean) * 32_768.0;
            buf.fill(Complex32::default());
            buf[0].re = x(0) * (1.0 - PREEMPHASIS) * self.window[0];
            for i in 1..FRAME {
                buf[i].re = (x(i) - PREEMPHASIS * x(i - 1)) * self.window[i];
            }
            self.fft.process(&mut buf);
            let power: Vec<f32> = buf[..=N_FFT / 2].iter().map(|c| c.norm_sqr()).collect();
            out.extend(self.filters.iter().map(|f| f.iter().zip(&power).map(|(a, b)| a * b).sum::<f32>().max(FLOOR).ln()));
        }
        for m in 0..MELS {
            let band = || out.iter().skip(m).step_by(MELS).map(|&v| v as f64);
            let mean = band().sum::<f64>() / all_rows as f64;
            let var = band().map(|v| (v - mean).powi(2)).sum::<f64>() / (all_rows.max(2) - 1) as f64;
            let scale = 1.0 / (var + 1e-7).sqrt();
            out.iter_mut().skip(m).step_by(MELS).for_each(|v| *v = ((*v as f64 - mean) * scale) as f32);
        }
        out.truncate(rows * MELS);
        out
    }
}
