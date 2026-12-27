use std::fs::File;
use std::path::Path;

use anyhow::{Context, Result, bail};
use audioadapter_buffers::direct::SequentialSliceOfVecs;
use rubato::{Fft, FixedSync, Resampler, WindowFunction};
use symphonia::core::codecs::audio::AudioDecoderOptions;
use symphonia::core::errors::Error as SymphoniaError;
use symphonia::core::formats::probe::Hint;
use symphonia::core::formats::{FormatOptions, TrackType};
use symphonia::core::io::MediaSourceStream;
use symphonia::core::meta::MetadataOptions;

/// Planar audio: `channels[c][i]`.
#[derive(Clone)]
pub struct Audio {
    pub sample_rate: u32,
    pub channels: Vec<Vec<f32>>,
}

impl Audio {
    pub fn frames(&self) -> usize {
        self.channels.first().map_or(0, Vec::len)
    }

    pub fn duration(&self) -> f64 {
        self.frames() as f64 / self.sample_rate as f64
    }

    pub fn to_mono(&self) -> Vec<f32> {
        let n = self.channels.len() as f32;
        (0..self.frames())
            .map(|i| self.channels.iter().map(|c| c[i]).sum::<f32>() / n)
            .collect()
    }

    /// Returns stereo, duplicating mono or dropping extra channels.
    pub fn to_stereo(&self) -> Audio {
        let channels = match self.channels.len() {
            1 => vec![self.channels[0].clone(), self.channels[0].clone()],
            _ => self.channels[..2].to_vec(),
        };
        Audio { sample_rate: self.sample_rate, channels }
    }

    pub fn resampled(&self, rate: u32) -> Result<Audio> {
        if rate == self.sample_rate {
            return Ok(self.clone());
        }
        let frames = self.frames();
        let n_ch = self.channels.len();
        // One long transform per chunk: the default of short ones loses treble, and delay doesn't matter here.
        let mut resampler = Fft::<f32>::new_custom(
            self.sample_rate as usize,
            rate as usize,
            4096,
            1,
            n_ch,
            WindowFunction::BlackmanHarris2,
            FixedSync::Input,
        )?;
        let mut out = vec![vec![0f32; resampler.process_all_needed_output_len(frames)]; n_ch];
        let input = SequentialSliceOfVecs::new(&self.channels, n_ch, frames)?;
        let cap = out[0].len();
        let mut output = SequentialSliceOfVecs::new_mut(&mut out, n_ch, cap)?;
        let (_, written) = resampler.process_all_into_buffer(&input, &mut output, frames, None)?;
        for c in &mut out {
            c.truncate(written);
        }
        Ok(Audio { sample_rate: rate, channels: out })
    }
}

/// Decodes with Symphonia, falling back to a system `ffmpeg` for formats it lacks (e.g. Opus).
pub fn decode(path: &Path) -> Result<Audio> {
    decode_symphonia(path).or_else(|err| {
        decode_ffmpeg(path).map_err(|ff| anyhow::anyhow!("{err:#}; ffmpeg fallback failed: {ff:#}"))
    })
}

fn decode_ffmpeg(path: &Path) -> Result<Audio> {
    const RATE: u32 = 44_100;
    let out = std::process::Command::new("ffmpeg")
        .args(["-v", "error", "-nostdin", "-i"])
        .arg(path)
        .args(["-f", "f32le", "-ac", "2", "-ar", &RATE.to_string(), "-"])
        .output()
        .context("ffmpeg not found")?;
    if !out.status.success() {
        bail!("{}", String::from_utf8_lossy(&out.stderr).trim());
    }
    let mut channels = vec![Vec::new(), Vec::new()];
    for (i, b) in out.stdout.chunks_exact(4).enumerate() {
        channels[i % 2].push(f32::from_le_bytes([b[0], b[1], b[2], b[3]]));
    }
    if channels[0].is_empty() {
        bail!("ffmpeg decoded no audio");
    }
    Ok(Audio { sample_rate: RATE, channels })
}

fn decode_symphonia(path: &Path) -> Result<Audio> {
    let file = File::open(path).with_context(|| format!("opening {}", path.display()))?;
    let mss = MediaSourceStream::new(Box::new(file), Default::default());
    let mut hint = Hint::new();
    if let Some(ext) = path.extension().and_then(|e| e.to_str()) {
        hint.with_extension(ext);
    }
    let mut format = symphonia::default::get_probe()
        .probe(&hint, mss, FormatOptions::default(), MetadataOptions::default())
        .context("unsupported audio format")?;
    let track = format.default_track(TrackType::Audio).context("no audio track")?;
    let track_id = track.id;
    let params = track.codec_params.as_ref().and_then(|p| p.audio()).context("unsupported codec")?;
    // By default it drops the silence encoders add at both ends, so times match what other players play.
    let mut decoder = symphonia::default::get_codecs()
        .make_audio_decoder(params, &AudioDecoderOptions::default())
        .context("unsupported codec")?;

    let mut channels: Vec<Vec<f32>> = Vec::new();
    let mut sample_rate = 0;
    let mut part: Vec<Vec<f32>> = Vec::new();
    loop {
        let packet = match format.next_packet() {
            Ok(Some(p)) => p,
            Ok(None) | Err(SymphoniaError::ResetRequired) => break,
            // The file is cut short.
            Err(SymphoniaError::IoError(e)) if e.kind() == std::io::ErrorKind::UnexpectedEof => break,
            Err(e) => return Err(e.into()),
        };
        if packet.track_id != track_id {
            continue;
        }
        let decoded = match decoder.decode(&packet) {
            Ok(d) => d,
            Err(SymphoniaError::DecodeError(_)) => continue,
            Err(e) => return Err(e.into()),
        };
        if channels.is_empty() {
            channels = vec![Vec::new(); decoded.num_planes()];
            sample_rate = decoded.spec().rate();
        }
        decoded.copy_to_vecs_planar(&mut part);
        for (all, new) in channels.iter_mut().zip(&part) {
            all.extend_from_slice(new);
        }
    }
    if channels.is_empty() || channels[0].is_empty() {
        bail!("no audio decoded from {}", path.display());
    }
    Ok(Audio { sample_rate, channels })
}
