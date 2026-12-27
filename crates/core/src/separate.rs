//! Vocal isolation, so the aligner hears the voice instead of the beat.

use anyhow::{Context, Result, ensure};
use ort::session::Session;
use ort::value::TensorRef;
use rustfft::num_complex::Complex32;
use serde::{Deserialize, Serialize};

use crate::audio::Audio;
use crate::dsp::Stft;

pub const SAMPLE_RATE: u32 = 44_100;

/// UVR MDX-Net: predicts the vocal spectrogram directly.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub struct MdxNet {
    pub n_fft: usize,
    pub dim_f: usize,
    pub dim_t: usize,
    pub compensate_permille: u32,
    /// It was trained to predict the music, so the vocals are what's left of the mix.
    #[serde(default)]
    pub predicts_music: bool,
}

/// Where each number of a stereo spectrum sits in a tensor: steps between channels, frequency bins, frames and
/// the real and imaginary part. Exports of the same network disagree on this and on little else.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub struct Layout {
    pub first: usize,
    pub channel: usize,
    pub bin: usize,
    pub frame: usize,
    pub part: usize,
}

impl Layout {
    /// Reads the layout off a tensor's shape, with the frame count. `None` if it holds no stereo spectrum with
    /// `RF_BINS` bins. With several sounds in one tensor, it points at the vocals.
    pub fn of(dims: &[usize]) -> Option<(Layout, usize)> {
        const F: usize = RF_BINS;
        let dims: Vec<usize> = dims.iter().copied().filter(|&d| d != 1).collect();
        let layout = |channel, bin, frame, part| Layout { first: 0, channel, bin, frame, part };
        Some(match dims[..] {
            [t, bins] if bins == 4 * F => (layout(2, 4, bins, 1), t),
            [bins, t] if bins == 4 * F => (layout(2 * t, 4 * t, 1, t), t),
            [bins, t, 2] if bins == 2 * F => (layout(2 * t, 4 * t, 2, 1), t),
            [4, F, t] => (layout(2 * F * t, t, 1, F * t), t),
            [bins, sounds, t] if bins == 4 * F => (Layout { first: vocals_among(sounds)? * t, ..layout(2 * sounds * t, 4 * sounds * t, 1, sounds * t) }, t),
            [2, F, t, 2] => (layout(2 * F * t, 2 * t, 2, 1), t),
            [sounds, ref rest @ ..] if rest.len() >= 2 => {
                let (one, t) = Layout::of(rest)?;
                (Layout { first: vocals_among(sounds)? * rest.iter().product::<usize>(), ..one }, t)
            }
            _ => return None,
        })
    }
}

/// Which of `sounds` separated sounds is the voice, by the order every common training set-up uses:
/// vocals and the rest, or bass, drums, other, vocals (then guitar and piano).
pub fn vocals_among(sounds: usize) -> Option<usize> {
    match sounds {
        1 | 2 => Some(0),
        4 | 6 => Some(3),
        _ => None,
    }
}

/// A network that takes a chunk's spectrum and leaves the Fourier transforms to us, as RoFormers are usually exported.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub struct Spectral {
    pub hop: usize,
    pub frames: usize,
    pub input: Layout,
    pub output: Layout,
    /// It returns what to multiply the spectrum by, not the vocals' spectrum itself.
    pub masks: bool,
}

/// The network families we can run, each with its own pre- and post-processing.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "kebab-case")]
pub enum Arch {
    MdxNet(MdxNet),
    Spectral(Spectral),
    /// Takes `chunk` stereo samples and returns the samples of `sounds` separated sounds.
    Waveform { chunk: usize, sounds: usize },
}

/// Returns 44.1 kHz stereo vocals. An error from `progress` stops the work.
pub fn separate(session: &mut Session, arch: Arch, mix: &Audio, progress: &mut dyn FnMut(f32) -> Result<()>) -> Result<Audio> {
    let mix = mix.to_stereo().resampled(SAMPLE_RATE)?;
    let channels = match arch {
        Arch::MdxNet(MdxNet { n_fft, dim_f, dim_t, compensate_permille, predicts_music }) => {
            let mut out = mdx(session, &mix.channels, n_fft, dim_f, dim_t, compensate_permille as f32 / 1000.0, progress)?;
            if predicts_music {
                for (out, mix) in out.iter_mut().zip(&mix.channels) {
                    out.iter_mut().zip(mix).for_each(|(o, m)| *o = m - *o);
                }
            }
            out
        }
        Arch::Spectral(net) => {
            let stft = Stft::new(RF_N_FFT, net.hop);
            overlap_add(&mix.channels, net.hop * (net.frames - 1), &mut |part| spectral_chunk(session, &net, &stft, part), progress)?
        }
        Arch::Waveform { chunk, sounds } => overlap_add(&mix.channels, chunk, &mut |part| waveform_chunk(session, sounds, part), progress)?,
    };
    Ok(Audio { sample_rate: SAMPLE_RATE, channels })
}

const RF_N_FFT: usize = 2048;
/// Frequency bins of the spectra RoFormers work on.
const RF_BINS: usize = RF_N_FFT / 2 + 1;

/// Runs `model` over half-overlapping `chunk`-sample chunks of `mix`, cross-fading them together: the
/// edges of a chunk are the least reliable part of it.
fn overlap_add(
    mix: &[Vec<f32>],
    chunk: usize,
    model: &mut dyn FnMut(&[Vec<f32>]) -> Result<Vec<Vec<f32>>>,
    progress: &mut dyn FnMut(f32) -> Result<()>,
) -> Result<Vec<Vec<f32>>> {
    let step = chunk / 2;
    let n = mix[0].len();
    let border = chunk - step;
    let padded = n > 2 * border;
    let input: Vec<Vec<f32>> = if padded { mix.iter().map(|c| reflect_pad(c, border)).collect() } else { mix.to_vec() };
    let len = input[0].len();
    let fade = chunk / 10;
    let mut out = vec![vec![0f32; len]; input.len()];
    let mut weight = vec![0f32; len];
    let starts: Vec<usize> = (0..len).step_by(step).collect();
    for (k, &i) in starts.iter().enumerate() {
        let part: Vec<Vec<f32>> = input
            .iter()
            .map(|c| {
                let piece = &c[i..(i + chunk).min(len)];
                // Short tails are padded the way the model was run in training.
                if piece.len() > chunk / 2 { reflect_to(piece, chunk) } else { [piece, &vec![0.0; chunk - piece.len()]].concat() }
            })
            .collect();
        let vocals = model(&part)?;
        let first = k == 0;
        let last = i + step >= len;
        for j in 0..(len - i).min(chunk) {
            let w = if !first && j < fade {
                j as f32 / (fade - 1) as f32
            } else if !last && j >= chunk - fade {
                (chunk - 1 - j) as f32 / (fade - 1) as f32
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

/// One chunk through a [`Spectral`] network: stereo spectrum in, the vocals' spectrum out, back to audio.
fn spectral_chunk(session: &mut Session, net: &Spectral, stft: &Stft, part: &[Vec<f32>]) -> Result<Vec<Vec<f32>>> {
    let bins = stft.bins();
    let specs: Vec<Vec<Vec<Complex32>>> = part.iter().map(|c| stft.forward(c)).collect();
    let at = |l: &Layout, s: usize, t: usize, f: usize| l.first + s * l.channel + t * l.frame + f * l.bin;
    let mut input = vec![0f32; net.frames * bins * 4];
    for (s, spec) in specs.iter().enumerate() {
        for (t, frame) in spec.iter().enumerate() {
            for (f, v) in frame.iter().enumerate() {
                let i = at(&net.input, s, t, f);
                input[i] = v.re;
                input[i + net.input.part] = v.im;
            }
        }
    }
    let shape = input_shape(session, input.len())?;
    let outputs = session.run(ort::inputs![TensorRef::from_array_view((shape, &input[..]))?])?;
    let (shape, out) = outputs[0].try_extract_tensor::<f32>()?;
    let last = at(&net.output, 1, net.frames - 1, bins - 1) + net.output.part;
    ensure!(last < out.len(), "the separator returned an unexpected shape, {shape:?}");
    Ok(specs
        .iter()
        .enumerate()
        .map(|(s, spec)| {
            let vocals: Vec<Vec<Complex32>> = (0..net.frames)
                .map(|t| {
                    (0..bins)
                        .map(|f| {
                            let i = at(&net.output, s, t, f);
                            let v = Complex32::new(out[i], out[i + net.output.part]);
                            if net.masks { spec[t][f] * v } else { v }
                        })
                        .collect()
                })
                .collect();
            stft.inverse(&vocals, part[s].len())
        })
        .collect())
}

fn waveform_chunk(session: &mut Session, sounds: usize, part: &[Vec<f32>]) -> Result<Vec<Vec<f32>>> {
    let n = part[0].len();
    let vocals = vocals_among(sounds).with_context(|| format!("a model of {sounds} sounds isn't supported"))?;
    let input = part.concat();
    let outputs = session.run(ort::inputs![TensorRef::from_array_view(([1, part.len(), n], &input[..]))?])?;
    let (shape, out) = outputs[0].try_extract_tensor::<f32>()?;
    ensure!(out.len() == sounds * part.len() * n, "the separator returned an unexpected shape, {shape:?}");
    Ok(out[vocals * part.len() * n..].chunks(n).take(part.len()).map(<[f32]>::to_vec).collect())
}

/// The session's input shape, with 1 for an open batch size and what remains of `len` for an open length.
fn input_shape(session: &Session, len: usize) -> Result<Vec<usize>> {
    let input = session.inputs().first().context("the model takes no input")?;
    let dims = input.dtype().tensor_shape().context("the model doesn't take a tensor")?;
    let mut shape: Vec<usize> = dims.iter().enumerate().map(|(i, &d)| if d > 0 { d as usize } else { usize::from(i == 0) }).collect();
    let known: usize = shape.iter().filter(|&&d| d > 0).product();
    if let Some(open) = shape.iter_mut().find(|d| **d == 0) {
        *open = len / known;
    }
    ensure!(shape.iter().product::<usize>() == len, "the model wants an input of {shape:?}");
    Ok(shape)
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

    const CHUNK: usize = 352_800;

    #[test]
    fn chunks_cross_fade_back_into_the_input() {
        for n in [1_000, CHUNK - 7, 3 * CHUNK + 12_345] {
            let mix: Vec<Vec<f32>> = (0..2).map(|c| (0..n).map(|i| ((i * (c + 3)) as f32 * 0.001).sin()).collect()).collect();
            let mut calls = 0;
            let mut model = |part: &[Vec<f32>]| {
                calls += 1;
                assert!(part.iter().all(|c| c.len() == CHUNK));
                Ok(part.to_vec())
            };
            let out = overlap_add(&mix, CHUNK, &mut model, &mut |_| Ok(())).unwrap();
            let err = mix.iter().zip(&out).flat_map(|(a, b)| a.iter().zip(b).map(|(a, b)| (a - b).abs())).fold(0f32, f32::max);
            assert_eq!(out[0].len(), n);
            assert!(err < 1e-5, "length {n}: max error {err} over {calls} chunks");
        }
    }

    #[test]
    fn every_known_spectrum_shape_places_each_number_once() {
        let shapes: [&[usize]; 8] = [&[1, 801, 4100], &[4100, 801], &[1, 1, 2050, 801, 2], &[1, 4, 1025, 801], &[1, 2, 1025, 801, 2], &[1, 6, 2, 1025, 801, 2], &[4100, 1, 801], &[4100, 6, 801]];
        for dims in shapes {
            let (l, frames) = Layout::of(dims).unwrap_or_else(|| panic!("{dims:?} not recognised"));
            assert_eq!(frames, 801, "{dims:?}");
            let mut places = std::collections::HashSet::new();
            for (s, t) in (0..2).flat_map(|s| (0..frames).map(move |t| (s, t))) {
                for f in (0..RF_BINS).step_by(97) {
                    let i = l.first + s * l.channel + t * l.frame + f * l.bin;
                    assert!(places.insert(i) && places.insert(i + l.part), "{dims:?}");
                }
            }
            assert!(places.iter().max().unwrap() < &dims.iter().product(), "{dims:?}");
        }
        assert_eq!(Layout::of(&[1, 4, 3072, 256]), None);
    }
}
