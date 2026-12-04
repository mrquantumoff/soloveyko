//! A log-frequency spectrogram for display, quantized to one byte per cell.

use rustfft::FftPlanner;
use rustfft::num_complex::Complex32;

pub const FRAMES_PER_SECOND: u32 = 100;
pub const BINS: usize = 192;
pub const MIN_HZ: f32 = 50.0;
pub const MAX_HZ: f32 = 11_025.0;
/// Cells this far below the loudest one are black.
const RANGE_DB: f32 = 80.0;

pub struct Spectrogram {
    pub frames_per_second: u32,
    pub bins: usize,
    pub min_hz: f32,
    pub max_hz: f32,
    /// Frame-major: `data[frame * bins + bin]`, bin 0 at `min_hz`, 0 = silence, 255 = loudest.
    pub data: Vec<u8>,
}

impl Spectrogram {
    pub fn frames(&self) -> usize {
        self.data.len() / self.bins
    }
}

/// FFT bins `[lo, hi)` that each log-spaced output bin collects, from `MIN_HZ` up to `max_hz`.
fn bands(n_fft: usize, rate: u32, max_hz: f32) -> Vec<(usize, usize)> {
    let hz_per_bin = rate as f32 / n_fft as f32;
    let edge = |i: usize| MIN_HZ * (max_hz / MIN_HZ).powf(i as f32 / BINS as f32) / hz_per_bin;
    (0..BINS)
        .map(|b| {
            let lo = edge(b).floor() as usize;
            let hi = (edge(b + 1).ceil() as usize).max(lo + 1);
            (lo, hi.min(n_fft / 2 + 1))
        })
        .collect()
}

pub fn spectrogram(mono: &[f32], rate: u32) -> Spectrogram {
    let n_fft = (rate as f32 * 0.046).round().max(256.0) as usize;
    let n_fft = n_fft.next_power_of_two();
    let hop = (rate / FRAMES_PER_SECOND).max(1) as usize;
    let max_hz = MAX_HZ.min(rate as f32 / 2.0);
    let fft = FftPlanner::<f32>::new().plan_fft_forward(n_fft);
    let window: Vec<f32> = (0..n_fft).map(|i| 0.5 - 0.5 * (std::f32::consts::TAU * i as f32 / n_fft as f32).cos()).collect();
    let bands = bands(n_fft, rate, max_hz);
    let frames = mono.len().div_ceil(hop);
    let mut buf = vec![Complex32::default(); n_fft];
    let mut scratch = vec![Complex32::default(); fft.get_inplace_scratch_len()];
    let mut db = Vec::with_capacity(frames * BINS);
    for f in 0..frames {
        let start = (f * hop) as isize - (n_fft / 2) as isize;
        for (i, slot) in buf.iter_mut().enumerate() {
            let s = start + i as isize;
            let x = if s >= 0 { mono.get(s as usize).copied().unwrap_or(0.0) } else { 0.0 };
            *slot = Complex32::new(x * window[i], 0.0);
        }
        fft.process_with_scratch(&mut buf, &mut scratch);
        for &(lo, hi) in &bands {
            let power = buf[lo..hi].iter().map(|c| c.norm_sqr()).fold(0.0, f32::max);
            db.push(10.0 * (power + 1e-12).log10());
        }
    }
    let top = db.iter().copied().fold(f32::MIN, f32::max);
    let data = db.iter().map(|&d| ((d - top + RANGE_DB) / RANGE_DB * 255.0).clamp(0.0, 255.0) as u8).collect();
    Spectrogram { frames_per_second: FRAMES_PER_SECOND, bins: BINS, min_hz: MIN_HZ, max_hz, data }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_tone_lights_its_own_band() {
        let rate = 44_100;
        let tone: Vec<f32> = (0..rate).map(|i| (std::f32::consts::TAU * 1000.0 * i as f32 / rate as f32).sin()).collect();
        let s = spectrogram(&tone, rate);
        assert_eq!(s.frames(), 100);
        let frame = &s.data[50 * s.bins..51 * s.bins];
        let loudest = (0..s.bins).max_by_key(|&b| frame[b]).unwrap();
        let hz = |b: usize| MIN_HZ * (s.max_hz / MIN_HZ).powf(b as f32 / BINS as f32);
        let centre = (hz(loudest) * hz(loudest + 1)).sqrt();
        assert!((centre / 1000.0 - 1.0).abs() < 0.05, "loudest band {loudest} is centred on {centre} Hz");
        assert!(frame[10] < 50, "a far band stays dark");
    }
}
