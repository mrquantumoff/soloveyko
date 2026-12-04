//! Torch-compatible STFT/ISTFT (periodic Hann, `center=True` reflect padding, unnormalized).

use std::f32::consts::PI;
use std::sync::Arc;

use rustfft::num_complex::Complex32;
use rustfft::{Fft, FftPlanner};

pub struct Stft {
    pub n_fft: usize,
    pub hop: usize,
    window: Vec<f32>,
    fwd: Arc<dyn Fft<f32>>,
    inv: Arc<dyn Fft<f32>>,
}

impl Stft {
    pub fn new(n_fft: usize, hop: usize) -> Self {
        let window = (0..n_fft).map(|i| 0.5 - 0.5 * (2.0 * PI * i as f32 / n_fft as f32).cos()).collect();
        let mut planner = FftPlanner::new();
        Stft { n_fft, hop, window, fwd: planner.plan_fft_forward(n_fft), inv: planner.plan_fft_inverse(n_fft) }
    }

    pub fn bins(&self) -> usize {
        self.n_fft / 2 + 1
    }

    /// Returns `frames x bins`.
    pub fn forward(&self, x: &[f32]) -> Vec<Vec<Complex32>> {
        let pad = self.n_fft / 2;
        let n = x.len();
        let reflect = |i: isize| -> f32 {
            let mut i = i;
            if i < 0 {
                i = -i;
            }
            if i >= n as isize {
                i = 2 * (n as isize - 1) - i;
            }
            x[i.clamp(0, n as isize - 1) as usize]
        };
        let frames = 1 + n / self.hop;
        let mut buf = vec![Complex32::default(); self.n_fft];
        (0..frames)
            .map(|f| {
                let start = (f * self.hop) as isize - pad as isize;
                for (k, b) in buf.iter_mut().enumerate() {
                    *b = Complex32::new(reflect(start + k as isize) * self.window[k], 0.0);
                }
                self.fwd.process(&mut buf);
                buf[..self.bins()].to_vec()
            })
            .collect()
    }

    /// Inverse of [`Stft::forward`], producing `len` samples.
    pub fn inverse(&self, spec: &[Vec<Complex32>], len: usize) -> Vec<f32> {
        let pad = self.n_fft / 2;
        let total = self.n_fft + self.hop * (spec.len() - 1);
        let mut out = vec![0f32; total];
        let mut norm = vec![0f32; total];
        let mut buf = vec![Complex32::default(); self.n_fft];
        let scale = 1.0 / self.n_fft as f32;
        for (f, frame) in spec.iter().enumerate() {
            buf[..frame.len()].copy_from_slice(frame);
            for k in frame.len()..self.n_fft {
                buf[k] = frame[self.n_fft - k].conj();
            }
            self.inv.process(&mut buf);
            let off = f * self.hop;
            for k in 0..self.n_fft {
                out[off + k] += buf[k].re * scale * self.window[k];
                norm[off + k] += self.window[k] * self.window[k];
            }
        }
        (0..len)
            .map(|i| {
                let j = i + pad;
                if j < total && norm[j] > 1e-11 { out[j] / norm[j] } else { 0.0 }
            })
            .collect()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn round_trips() {
        let x: Vec<f32> = (0..10_000).map(|i| ((i as f32) * 0.013).sin() + ((i * 7 % 13) as f32 - 6.0) * 0.01).collect();
        let stft = Stft::new(1024, 256);
        let spec = stft.forward(&x);
        assert_eq!(spec.len(), 1 + x.len() / 256);
        let y = stft.inverse(&spec, x.len());
        let err = x.iter().zip(&y).map(|(a, b)| (a - b).abs()).fold(0f32, f32::max);
        assert!(err < 1e-4, "max reconstruction error {err}");
    }
}
