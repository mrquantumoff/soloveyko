//! The alignment engine as the window uses it: one pipeline shared by every job, and long work on
//! threads of its own, reporting back through channels.

use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex, MutexGuard, OnceLock, PoisonError};

use anyhow::{Result, anyhow};
use futures::StreamExt as _;
use futures::channel::{mpsc, oneshot};
use gpui_kit::RenderImage;
use image::{Frame, ImageBuffer, Rgba};
use soloveyko_core::audio::{self, Audio};
use soloveyko_core::lyrics::LyricsDoc;
use soloveyko_core::pipeline::{Pipeline, Request, Stage, Stems};
use soloveyko_core::singers;
use soloveyko_core::spectrogram::{self, BINS};
use soloveyko_core::sync::{LineText, LineTimes};
use soloveyko_core::system::{self, SystemInfo};
use soloveyko_core::transcribe::Language;
use soloveyko_core::words::{self, Correction};

use crate::player::{self, Pcm};

/// Runs blocking work on its own thread. A panic there comes back as an error.
pub async fn blocking<T: Send + 'static>(work: impl FnOnce() -> Result<T> + Send + 'static) -> Result<T> {
    let (done, result) = oneshot::channel();
    std::thread::spawn(move || done.send(work()));
    result.await.unwrap_or_else(|_| Err(anyhow!("it stopped unexpectedly")))
}

/// Stops a job at its next chance.
#[derive(Clone, Default)]
pub struct Cancel(Arc<AtomicBool>);

impl Cancel {
    pub fn cancel(&self) {
        self.0.store(true, Ordering::Relaxed);
    }

    pub fn is_cancelled(&self) -> bool {
        self.0.load(Ordering::Relaxed)
    }

    pub fn flag(&self) -> &AtomicBool {
        &self.0
    }
}

/// Progress that is worth showing only while it is new: a slow reader skips to the latest.
pub fn progress<P>() -> (mpsc::UnboundedSender<P>, Latest<P>) {
    let (sender, receiver) = mpsc::unbounded();
    (sender, Latest(receiver))
}

pub struct Latest<P>(mpsc::UnboundedReceiver<P>);

impl<P> Latest<P> {
    pub async fn next(&mut self) -> Option<P> {
        let mut latest = self.0.next().await?;
        while let Ok(newer) = self.0.try_recv() {
            latest = newer;
        }
        Some(latest)
    }
}

/// This machine's hardware. The first call looks it up, which can take a moment.
pub fn system_info() -> &'static SystemInfo {
    static SYSTEM: OnceLock<SystemInfo> = OnceLock::new();
    SYSTEM.get_or_init(system::detect)
}

static PIPELINE: Mutex<Option<Pipeline>> = Mutex::new(None);

struct Engine(MutexGuard<'static, Option<Pipeline>>);

impl Engine {
    fn from(mut guard: MutexGuard<'static, Option<Pipeline>>) -> Result<Engine> {
        if guard.is_none() {
            *guard = Some(Pipeline::new(system_info().clone())?);
        }
        Ok(Engine(guard))
    }

    /// Waits for any running job to finish.
    fn lock() -> Result<Engine> {
        Engine::from(PIPELINE.lock().unwrap_or_else(PoisonError::into_inner))
    }

    fn pipeline(&mut self) -> &mut Pipeline {
        self.0.as_mut().expect("the engine is started when locked")
    }
}

pub const PEAKS_PER_SECOND: u32 = 100;

/// Audio ready to play and draw.
pub struct Sound {
    pub peaks: Vec<f32>,
    pub pcm: Arc<Pcm>,
}

impl Sound {
    fn new(audio: &Audio) -> Self {
        Sound { peaks: peaks(audio), pcm: Arc::new(player::pcm(audio)) }
    }
}

/// A decoded song.
pub struct Song {
    pub path: PathBuf,
    pub duration: f64,
    pub sound: Arc<Sound>,
}

pub fn load_song(path: PathBuf) -> Result<Song> {
    let song = |audio: &Audio, path| Song { path, duration: audio.duration(), sound: Arc::new(Sound::new(audio)) };
    // Decoding through the pipeline keeps the audio for the sync that usually follows. A running sync
    // holds the pipeline, and opening a song shouldn't wait for it.
    match PIPELINE.try_lock() {
        Ok(guard) => Ok(song(Engine::from(guard)?.pipeline().decode(&path)?, path)),
        Err(_) => Ok(song(&audio::decode(&path)?, path)),
    }
}

/// Where the voices of a song come from when they are played on their own.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum VoiceSource {
    /// Separated from the song with this model.
    Separated(String),
    Stem(PathBuf),
}

/// The voices of `song`, as long as the song itself and at its sample rate.
pub fn load_voice(song: &Song, source: &VoiceSource, cancel: &Cancel, progress: &mut dyn FnMut(Stage, f32)) -> Result<(Sound, Vec<String>)> {
    let fit = |audio: &Audio| -> Result<Sound> {
        let mix = &song.sound.pcm;
        let mut audio = audio.to_stereo().resampled(mix.sample_rate)?;
        audio.channels.iter_mut().for_each(|c| c.resize(mix.frames.len(), 0.0));
        Ok(Sound::new(&audio))
    };
    match source {
        VoiceSource::Stem(path) => {
            progress(Stage::Decoding, 0.0);
            Ok((fit(&audio::decode(path)?)?, Vec::new()))
        }
        VoiceSource::Separated(separator) => {
            let mut engine = Engine::lock()?;
            let pipeline = engine.pipeline();
            let sound = fit(pipeline.vocals(&song.path, separator, cancel.flag(), progress)?)?;
            Ok((sound, pipeline.take_notices()))
        }
    }
}

/// The loudest sample in each hundredth of a second, scaled so the song's loudest is 1.
fn peaks(audio: &Audio) -> Vec<f32> {
    let bucket = (audio.sample_rate / PEAKS_PER_SECOND).max(1) as usize;
    let loudest = |start: usize| {
        let range = start..(start + bucket).min(audio.frames());
        audio.channels.iter().flat_map(|c| &c[range.clone()]).fold(0f32, |m, v| m.max(v.abs()))
    };
    let mut peaks: Vec<f32> = (0..audio.frames()).step_by(bucket).map(loudest).collect();
    let max = peaks.iter().copied().fold(1e-6, f32::max);
    peaks.iter_mut().for_each(|p| *p /= max);
    peaks
}

/// A spectrogram drawn into images `TILE` frames wide and one pixel per band tall, high notes on top.
pub struct SpectrogramImage {
    pub frames: usize,
    pub tiles: Vec<Arc<RenderImage>>,
}

impl SpectrogramImage {
    pub const TILE: usize = 2048;
    pub const FRAMES_PER_SECOND: f64 = spectrogram::FRAMES_PER_SECOND as f64;
}

pub fn load_spectrogram(pcm: &Pcm) -> SpectrogramImage {
    let mono: Vec<f32> = pcm.frames.iter().map(|[l, r]| (f32::from(*l) + f32::from(*r)) / 65536.0).collect();
    let spec = spectrogram::spectrogram(&mono, pcm.sample_rate);
    let colors = colors();
    let tile = |cells: &[u8]| {
        let width = cells.len() / BINS;
        let image = ImageBuffer::from_fn(width as u32, BINS as u32, |x, y| colors[cells[x as usize * BINS + BINS - 1 - y as usize] as usize]);
        Arc::new(RenderImage::new(vec![Frame::new(image)]))
    };
    SpectrogramImage { frames: spec.frames(), tiles: spec.data.chunks(SpectrogramImage::TILE * BINS).map(tile).collect() }
}

/// Navy through teal to white, like the spectrogram views audio editors use. In the blue-first order GPUI draws.
fn colors() -> [Rgba<u8>; 256] {
    const STOPS: [(f32, [f32; 3]); 5] = [
        (0.0, [6.0, 7.0, 28.0]),
        (0.35, [24.0, 38.0, 108.0]),
        (0.6, [28.0, 150.0, 180.0]),
        (0.82, [150.0, 236.0, 220.0]),
        (1.0, [255.0, 255.0, 255.0]),
    ];
    std::array::from_fn(|i| {
        // A gamma keeps the mix's noise floor dark so voices stand out.
        let v = (i as f32 / 255.0).powf(1.8);
        let next = STOPS.iter().position(|(at, _)| *at >= v).unwrap_or(STOPS.len() - 1).max(1);
        let ((a, from), (b, to)) = (STOPS[next - 1], STOPS[next]);
        let f = (v - a) / (b - a);
        let [r, g, b] = std::array::from_fn(|c| (from[c] + (to[c] - from[c]) * f) as u8);
        Rgba([b, g, r, 255])
    })
}

pub struct AlignJob {
    pub audio: PathBuf,
    /// The chosen one, then any others asked too.
    pub aligners: Vec<String>,
    pub separator: Option<String>,
    pub stems: Stems,
    pub lines: Vec<(String, LineText)>,
    /// Only this part of the song, in seconds.
    pub range: Option<(f64, f64)>,
}

pub struct Aligned {
    pub lines: Vec<(String, LineTimes)>,
    /// Things the user should know, such as a GPU fallback.
    pub notices: Vec<String>,
}

pub fn align(job: AlignJob, cancel: &Cancel, progress: &mut dyn FnMut(Stage, f32)) -> Result<Aligned> {
    let mut engine = Engine::lock()?;
    let pipeline = engine.pipeline();
    let request = Request { audio: job.audio, aligners: job.aligners, separator: job.separator, stems: job.stems };
    pipeline.emissions(&request, cancel.flag(), progress)?;
    let mut notices = pipeline.take_notices();
    progress(Stage::Aligning, 0.0);
    let (ids, texts): (Vec<String>, Vec<LineText>) = job.lines.into_iter().unzip();
    let times = pipeline.align(&texts, job.range, &mut |p| progress(Stage::Aligning, p))?;
    notices.extend(pipeline.unknown_script(&texts));
    Ok(Aligned { lines: ids.into_iter().zip(times).collect(), notices })
}

/// Writes the lyrics of a song, with word times. Notices come along as in [`Aligned`].
pub fn write_lyrics(
    request: &Request,
    transcriber: &str,
    language: Option<Language>,
    cancel: &Cancel,
    progress: &mut dyn FnMut(Stage, f32),
) -> Result<(LyricsDoc, Vec<String>)> {
    let mut engine = Engine::lock()?;
    let pipeline = engine.pipeline();
    let doc = words::write(pipeline, request, transcriber, language, cancel.flag(), progress)?;
    Ok((doc, pipeline.take_notices()))
}

/// Looks for mistakes in lyrics. Notices come along as in [`Aligned`].
pub fn check_lyrics(
    request: &Request,
    transcribers: &[String],
    language: Option<Language>,
    doc: &LyricsDoc,
    cancel: &Cancel,
    progress: &mut dyn FnMut(Stage, f32),
) -> Result<(Vec<Correction>, Vec<String>)> {
    let mut engine = Engine::lock()?;
    let pipeline = engine.pipeline();
    let transcribers: Vec<&str> = transcribers.iter().map(String::as_str).collect();
    let corrections = words::check(pipeline, request, &transcribers, language, doc, cancel.flag(), progress)?;
    Ok((corrections, pipeline.take_notices()))
}

/// Tells which of two singers sings each line. Notices come along as in [`Aligned`].
pub fn label_singers(request: &Request, doc: &LyricsDoc, cancel: &Cancel, progress: &mut dyn FnMut(Stage, f32)) -> Result<(Vec<(String, usize)>, Vec<String>)> {
    let mut engine = Engine::lock()?;
    let pipeline = engine.pipeline();
    let labels = singers::label(pipeline, request, doc, cancel.flag(), progress)?;
    Ok((labels, pipeline.take_notices()))
}

pub fn stage_label(stage: Stage) -> &'static str {
    match stage {
        Stage::LoadingModel => "Loading model",
        Stage::Decoding => "Decoding audio",
        Stage::Separating => "Separating vocals",
        Stage::Analyzing => "Analyzing",
        Stage::Transcribing => "Writing down the words",
        Stage::Aligning => "Aligning words",
    }
}

pub fn cache_dir() -> Option<PathBuf> {
    Some(dirs::cache_dir()?.join(crate::IDENTIFIER))
}

/// Deletes the copies of songs that versions before 0.6 kept for the webview to play.
pub fn remove_playback_copies(cache: &Path) {
    std::fs::remove_dir_all(cache.join("playback")).ok();
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn peaks_are_scaled_to_the_loudest_moment() {
        let mut quiet = vec![0.1; 1000];
        quiet[250] = -0.5;
        let audio = Audio { sample_rate: 10_000, channels: vec![vec![0.0; 1000], quiet] };
        let peaks = peaks(&audio);
        assert_eq!(peaks.len(), 10);
        assert_eq!((peaks[2], peaks[0]), (1.0, 0.2));
    }

    #[test]
    fn a_stem_is_fitted_to_its_song() {
        let song = Audio { sample_rate: 48_000, channels: vec![vec![0.5; 48_000 * 2]; 2] };
        let song = Song { path: "song.wav".into(), duration: 2.0, sound: Arc::new(Sound::new(&song)) };
        // One second of 16-bit mono at 8 kHz.
        let path = std::env::temp_dir().join(format!("soloveyko-stem-{}.wav", std::process::id()));
        let (rate, bytes) = (8_000u32, 16_000u32);
        let mut wav = [b"RIFF".as_slice(), &(36 + bytes).to_le_bytes(), b"WAVEfmt ", &16u32.to_le_bytes(), &1u16.to_le_bytes(), &1u16.to_le_bytes()].concat();
        wav.extend([&rate.to_le_bytes()[..], &(rate * 2).to_le_bytes(), &2u16.to_le_bytes(), &16u16.to_le_bytes(), b"data", &bytes.to_le_bytes()].concat());
        wav.extend(std::iter::repeat_n(8_000i16.to_le_bytes(), rate as usize).flatten());
        std::fs::write(&path, wav).unwrap();
        let stem = load_voice(&song, &VoiceSource::Stem(path.clone()), &Cancel::default(), &mut |_, _| {});
        std::fs::remove_file(path).unwrap();
        let pcm = stem.unwrap().0.pcm;
        assert_eq!((pcm.sample_rate, pcm.frames.len()), (48_000, 96_000));
        assert!(pcm.frames[24_000][1] > 7_000 && pcm.frames[90_000] == [0, 0]);
    }

    #[test]
    fn a_spectrogram_puts_high_notes_on_top() {
        let frames = (0..44_100 * 21).map(|i| [((i as f32 * 0.02).sin() * 20_000.0) as i16; 2]).collect();
        let image = load_spectrogram(&Pcm { sample_rate: 44_100, frames });
        assert_eq!((image.frames, image.tiles.len()), (2100, 2));
        let size = image.tiles[1].size(0);
        assert_eq!((size.width.0, size.height.0), (52, 192));
        let brightness = |y: usize| image.tiles[0].as_bytes(0).unwrap()[(y * 2048 + 1000) * 4 + 1];
        let loudest = (0..BINS).max_by_key(|&y| brightness(y)).unwrap();
        assert!(loudest > BINS * 2 / 3, "a 140 Hz tone at row {loudest}");
    }
}
