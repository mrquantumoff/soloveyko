//! Vocal isolation, so the aligner hears the voice instead of the beat.

use anyhow::{Result, ensure};
use ort::session::Session;
use ort::value::TensorRef;
use rustfft::num_complex::Complex32;

use crate::audio::Audio;
use crate::dsp::Stft;

pub const SAMPLE_RATE: u32 = 44_100;

/// UVR MDX-Net: predicts the vocal spectrogram directly.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct MdxNet {
    pub n_fft: usize,
    pub dim_f: usize,
    pub dim_t: usize,
    pub compensate_permille: u32,
}

/// Returns 44.1 kHz stereo vocals.
pub fn separate(session: &mut Session, arch: MdxNet, mix: &Audio, progress: &mut dyn FnMut(f32)) -> Result<Audio> {
    let mix = mix.to_stereo().resampled(SAMPLE_RATE)?;
    let MdxNet { n_fft, dim_f, dim_t, compensate_permille } = arch;
    let channels = mdx(session, &mix.channels, n_fft, dim_f, dim_t, compensate_permille as f32 / 1000.0, progress)?;
    Ok(Audio { sample_rate: SAMPLE_RATE, channels })
}

fn mdx(
    session: &mut Session,
    mix: &[Vec<f32>],
    n_fft: usize,
    dim_f: usize,
    dim_t: usize,
    compensate: f32,
    progress: &mut dyn FnMut(f32),
) -> Result<Vec<Vec<f32>>> {
    let hop = 1024;
    let stft = Stft::new(n_fft, hop);
    let chunk = hop * (dim_t - 1);
    let trim = n_fft / 2;
    let hop_out = chunk - 2 * trim;
    let n = mix[0].len();
    let pad = hop_out - n % hop_out;
    let padded: Vec<Vec<f32>> = mix
        .iter()
        .map(|c| {
            let mut p = vec![0f32; trim + n + pad + trim];
            p[trim..trim + n].copy_from_slice(c);
            p
        })
        .collect();
    let mut out = vec![Vec::with_capacity(n + pad); 2];
    let steps = (n + pad) / hop_out;
    let mut input = vec![0f32; 4 * dim_f * dim_t];
    for step in 0..steps {
        let i = step * hop_out;
        let specs: Vec<_> = padded.iter().map(|c| stft.forward(&c[i..i + chunk])).collect();
        for (ch, spec) in specs.iter().enumerate() {
            ensure!(spec.len() == dim_t, "stft produced {} frames, model wants {dim_t}", spec.len());
            for t in 0..dim_t {
                for f in 0..dim_f {
                    input[((2 * ch) * dim_f + f) * dim_t + t] = spec[t][f].re;
                    input[((2 * ch + 1) * dim_f + f) * dim_t + t] = spec[t][f].im;
                }
            }
        }
        let outputs = session.run(ort::inputs![TensorRef::from_array_view(([1usize, 4, dim_f, dim_t], &input[..]))?])?;
        let (_, pred) = outputs[0].try_extract_tensor::<f32>()?;
        for (ch, o) in out.iter_mut().enumerate() {
            let spec: Vec<Vec<Complex32>> = (0..dim_t)
                .map(|t| {
                    (0..stft.bins())
                        .map(|f| {
                            if f >= dim_f {
                                return Complex32::default();
                            }
                            Complex32::new(
                                pred[((2 * ch) * dim_f + f) * dim_t + t],
                                pred[((2 * ch + 1) * dim_f + f) * dim_t + t],
                            )
                        })
                        .collect()
                })
                .collect();
            let wave = stft.inverse(&spec, chunk);
            o.extend(wave[trim..chunk - trim].iter().map(|v| v * compensate));
        }
        progress((step + 1) as f32 / steps as f32);
    }
    for o in &mut out {
        o.truncate(n);
    }
    Ok(out)
}
