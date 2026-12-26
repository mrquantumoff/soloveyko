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

/// The network families we can run, each with its own pre- and post-processing.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Arch {
    MdxNet(MdxNet),
    /// Band-split RoPE transformer exported without its STFT: takes one 8 s chunk's spectrum, returns a complex mask.
    BsRoformer,
}

/// Returns 44.1 kHz stereo vocals. An error from `progress` stops the work.
pub fn separate(session: &mut Session, arch: Arch, mix: &Audio, progress: &mut dyn FnMut(f32) -> Result<()>) -> Result<Audio> {
    let mix = mix.to_stereo().resampled(SAMPLE_RATE)?;
    let channels = match arch {
        Arch::MdxNet(MdxNet { n_fft, dim_f, dim_t, compensate_permille }) => {
            mdx(session, &mix.channels, n_fft, dim_f, dim_t, compensate_permille as f32 / 1000.0, progress)?
        }
        Arch::BsRoformer => roformer(session, &mix.channels, progress)?,
    };
    Ok(Audio { sample_rate: SAMPLE_RATE, channels })
}

const RF_N_FFT: usize = 2048;
const RF_HOP: usize = 441;
/// Samples per model run: 8 s, which the export fixes at 801 STFT frames.
const RF_CHUNK: usize = 352_800;
const RF_STEP: usize = RF_CHUNK / 2;

fn roformer(session: &mut Session, mix: &[Vec<f32>], progress: &mut dyn FnMut(f32) -> Result<()>) -> Result<Vec<Vec<f32>>> {
    let stft = Stft::new(RF_N_FFT, RF_HOP);
    overlap_add(mix, &mut |part| roformer_chunk(session, &stft, part), progress)
}

/// Runs `model` over overlapping `RF_CHUNK`-sample chunks of `mix`, cross-fading them together: the
/// edges of a chunk are the least reliable part of it.
fn overlap_add(
    mix: &[Vec<f32>],
    model: &mut dyn FnMut(&[Vec<f32>]) -> Result<Vec<Vec<f32>>>,
    progress: &mut dyn FnMut(f32) -> Result<()>,
) -> Result<Vec<Vec<f32>>> {
    let n = mix[0].len();
    let border = RF_CHUNK - RF_STEP;
    let padded = n > 2 * border;
    let input: Vec<Vec<f32>> = if padded { mix.iter().map(|c| reflect_pad(c, border)).collect() } else { mix.to_vec() };
    let len = input[0].len();
    let fade = RF_CHUNK / 10;
    let mut out = vec![vec![0f32; len]; input.len()];
    let mut weight = vec![0f32; len];
    let starts: Vec<usize> = (0..len).step_by(RF_STEP).collect();
    for (k, &i) in starts.iter().enumerate() {
        let part: Vec<Vec<f32>> = input
            .iter()
            .map(|c| {
                let piece = &c[i..(i + RF_CHUNK).min(len)];
                // Short tails are padded the way the model was run in training.
                if piece.len() > RF_CHUNK / 2 { reflect_to(piece, RF_CHUNK) } else { [piece, &vec![0.0; RF_CHUNK - piece.len()]].concat() }
            })
            .collect();
        let vocals = model(&part)?;
        let first = k == 0;
        let last = i + RF_STEP >= len;
        for j in 0..(len - i).min(RF_CHUNK) {
            let w = if !first && j < fade {
                j as f32 / (fade - 1) as f32
            } else if !last && j >= RF_CHUNK - fade {
                (RF_CHUNK - 1 - j) as f32 / (fade - 1) as f32
            } else {
                1.0
            };
            for (o, v) in out.iter_mut().zip(&vocals) {
                o[i + j] += v[j] * w;
            }
            weight[i + j] += w;
        }
        progress((k + 1) as f32 / starts.len() as f32)?;
    }
    let skip = if padded { border } else { 0 };
    Ok(out.into_iter().map(|c| (0..n).map(|j| c[skip + j] / weight[skip + j].max(1e-8)).collect()).collect())
}

/// One chunk through the network: stereo spectrum in, complex mask out, masked spectrum back to audio.
fn roformer_chunk(session: &mut Session, stft: &Stft, part: &[Vec<f32>]) -> Result<Vec<Vec<f32>>> {
    let specs: Vec<Vec<Vec<Complex32>>> = part.iter().map(|c| stft.forward(c)).collect();
    let (frames, bins) = (specs[0].len(), stft.bins());
    // Per frame: frequency-major, then channel, then real/imaginary.
    let mut input = vec![0f32; frames * bins * 4];
    for t in 0..frames {
        for f in 0..bins {
            for (s, spec) in specs.iter().enumerate() {
                let at = (t * bins + f) * 4 + s * 2;
                input[at] = spec[t][f].re;
                input[at + 1] = spec[t][f].im;
            }
        }
    }
    let outputs = session.run(ort::inputs![TensorRef::from_array_view(([1usize, frames, bins * 4], &input[..]))?])?;
    let (shape, mask) = outputs[0].try_extract_tensor::<f32>()?;
    ensure!(shape.len() == 5 && shape[2] as usize == bins * 2 && shape[3] as usize == frames, "unexpected mask shape {shape:?}");
    Ok(specs
        .iter()
        .enumerate()
        .map(|(s, spec)| {
            let masked: Vec<Vec<Complex32>> = (0..frames)
                .map(|t| {
                    (0..bins)
                        .map(|f| {
                            let at = ((f * 2 + s) * frames + t) * 2;
                            spec[t][f] * Complex32::new(mask[at], mask[at + 1])
                        })
                        .collect()
                })
                .collect();
            stft.inverse(&masked, part[s].len())
        })
        .collect())
}

/// `x` with `pad` samples mirrored onto each end (torch's `reflect`, which doesn't repeat the edge sample).
fn reflect_pad(x: &[f32], pad: usize) -> Vec<f32> {
    let n = x.len() as isize;
    (-(pad as isize)..n + pad as isize)
        .map(|i| {
            let mut i = i.abs();
            if i >= n {
                i = 2 * (n - 1) - i;
            }
            x[i.clamp(0, n - 1) as usize]
        })
        .collect()
}

/// `x` extended to `len` by mirroring its end.
fn reflect_to(x: &[f32], len: usize) -> Vec<f32> {
    let n = x.len() as isize;
    (0..len as isize).map(|i| x[(if i >= n { 2 * (n - 1) - i } else { i }).clamp(0, n - 1) as usize]).collect()
}

fn mdx(
    session: &mut Session,
    mix: &[Vec<f32>],
    n_fft: usize,
    dim_f: usize,
    dim_t: usize,
    compensate: f32,
    progress: &mut dyn FnMut(f32) -> Result<()>,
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
        progress((step + 1) as f32 / steps as f32)?;
    }
    for o in &mut out {
        o.truncate(n);
    }
    Ok(out)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn chunks_cross_fade_back_into_the_input() {
        for n in [1_000, RF_CHUNK - 7, 3 * RF_CHUNK + 12_345] {
            let mix: Vec<Vec<f32>> = (0..2).map(|c| (0..n).map(|i| ((i * (c + 3)) as f32 * 0.001).sin()).collect()).collect();
            let mut calls = 0;
            let out = overlap_add(&mix, &mut |part| { calls += 1; assert!(part.iter().all(|c| c.len() == RF_CHUNK)); Ok(part.to_vec()) }, &mut |_| Ok(())).unwrap();
            let err = mix.iter().zip(&out).flat_map(|(a, b)| a.iter().zip(b).map(|(a, b)| (a - b).abs())).fold(0f32, f32::max);
            assert_eq!(out[0].len(), n);
            assert!(err < 1e-5, "length {n}: max error {err} over {calls} chunks");
        }
    }
}
