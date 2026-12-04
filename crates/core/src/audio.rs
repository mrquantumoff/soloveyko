use std::fs::File;
use std::path::Path;

use anyhow::{Context, Result, bail};
use audioadapter_buffers::direct::SequentialSliceOfVecs;
use rubato::{Fft, FixedSync, Resampler};
use symphonia::core::audio::SampleBuffer;
use symphonia::core::codecs::{CODEC_TYPE_NULL, DecoderOptions};
use symphonia::core::errors::Error as SymphoniaError;
use symphonia::core::formats::FormatOptions;
use symphonia::core::io::MediaSourceStream;
use symphonia::core::meta::MetadataOptions;
use symphonia::core::probe::Hint;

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
        let mut resampler =
            Fft::<f32>::new(self.sample_rate as usize, rate as usize, 4096, 1, n_ch, FixedSync::Input)?;
        let out_len = (frames as f64 * rate as f64 / self.sample_rate as f64).ceil() as usize;
        let mut out = vec![vec![0f32; out_len + 8192]; n_ch];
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
    let probed = symphonia::default::get_probe()
        .format(&hint, mss, &FormatOptions::default(), &MetadataOptions::default())
        .context("unsupported audio format")?;
    let mut format = probed.format;
    let track = format
        .tracks()
        .iter()
        .find(|t| t.codec_params.codec != CODEC_TYPE_NULL)
        .context("no audio track")?;
    let track_id = track.id;
    let mut decoder = symphonia::default::get_codecs()
        .make(&track.codec_params, &DecoderOptions::default())
        .context("unsupported codec")?;

    let mut channels: Vec<Vec<f32>> = Vec::new();
    let mut sample_rate = 0;
    let mut buf: Option<SampleBuffer<f32>> = None;
    loop {
        let packet = match format.next_packet() {
            Ok(p) => p,
            Err(SymphoniaError::IoError(e)) if e.kind() == std::io::ErrorKind::UnexpectedEof => break,
            Err(SymphoniaError::ResetRequired) => break,
            Err(e) => return Err(e.into()),
        };
        if packet.track_id() != track_id {
            continue;
        }
        let decoded = match decoder.decode(&packet) {
            Ok(d) => d,
            Err(SymphoniaError::DecodeError(_)) => continue,
            Err(e) => return Err(e.into()),
        };
        let spec = *decoded.spec();
        let n_ch = spec.channels.count();
        if channels.is_empty() {
            channels = vec![Vec::new(); n_ch];
            sample_rate = spec.rate;
        }
        let sb = buf.get_or_insert_with(|| SampleBuffer::new(decoded.capacity() as u64, spec));
        if sb.capacity() < decoded.capacity() {
            *sb = SampleBuffer::new(decoded.capacity() as u64, spec);
        }
        sb.copy_interleaved_ref(decoded);
        for (i, s) in sb.samples().iter().enumerate() {
            channels[i % n_ch].push(*s);
        }
    }
    if channels.is_empty() || channels[0].is_empty() {
        bail!("no audio decoded from {}", path.display());
    }
    Ok(Audio { sample_rate, channels })
}
