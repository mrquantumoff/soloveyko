//! Audio → (optional vocal separation) → frame emissions, with caching between runs.

use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, Ordering};
use std::time::SystemTime;

use anyhow::{Context, Result, bail, ensure};
use ort::environment::Environment;
use ort::session::Session;
use serde::{Deserialize, Serialize};

use crate::agree;
use crate::aligner::{self, Aligner, Alphabet, Ctc, Emissions};
use crate::audio::{self, Audio};
use crate::engine::{self, Device};
use crate::hold::{Loudness, Sound};
use crate::llama::{self, Server};
use crate::models::{self, Kind, Role};
use crate::nudge::Bands;
use crate::separate;
use crate::singers::{self, Voice};
use crate::sync::{self, LineText, LineTimes};
use crate::system::SystemInfo;
use crate::transcribe::{self, Clip, Language};
use crate::update::Run;

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize)]
#[serde(rename_all = "kebab-case")]
pub enum Stage {
    LoadingModel,
    Decoding,
    Separating,
    Analyzing,
    Aligning,
    /// Writing down what is sung.
    Transcribing,
}

/// Separate recordings of the voices, for songs whose makers have them. Both start when the song does.
#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct Stems {
    /// The lead on its own (an acapella), heard instead of vocals separated from the song.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub vocals: Option<PathBuf>,
    /// The adlibs on their own. Only backing vocals are looked for in them, and nowhere else.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub adlibs: Option<PathBuf>,
}

impl Stems {
    pub fn is_empty(&self) -> bool {
        *self == Stems::default()
    }

    /// The separator to ask for: supplied vocals need none.
    pub fn separator<'a>(&self, chosen: Option<Option<&'a str>>) -> Option<Option<&'a str>> {
        if self.vocals.is_some() { Some(None) } else { chosen }
    }

    pub fn paths(&self) -> impl Iterator<Item = &Path> {
        [&self.vocals, &self.adlibs].into_iter().flatten().map(PathBuf::as_path)
    }
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Request {
    pub audio: PathBuf,
    /// The aligner to use, then any others to ask for a second opinion (see [`agree`]).
    pub aligners: Vec<String>,
    /// Unused when the stems include the vocals.
    pub separator: Option<String>,
    pub stems: Stems,
}

/// A model as it was when it was put in its folder. One added again or updated may have changed.
#[derive(Debug, Clone, PartialEq, Eq)]
struct Version {
    id: String,
    added: Option<SystemTime>,
}

impl From<&str> for Version {
    fn from(id: &str) -> Self {
        Version { id: id.into(), added: models::get(id).and_then(models::Model::added) }
    }
}

/// What the aligner listens to.
#[derive(Debug, Clone, PartialEq, Eq)]
enum Source {
    Mix,
    /// Vocals separated from the mix with this model.
    Separated(Version),
    Stem(PathBuf),
}

/// What was listened to, and with which model.
#[derive(Debug, Clone, PartialEq, Eq)]
struct Heard {
    audio: PathBuf,
    source: Source,
    model: Version,
}

impl Request {
    fn source(&self) -> Source {
        match (&self.stems.vocals, &self.separator) {
            (Some(path), _) => Source::Stem(path.clone()),
            (None, Some(separator)) => Source::Separated(separator.as_str().into()),
            (None, None) => Source::Mix,
        }
    }

    fn voice(&self, model: &str) -> Heard {
        Heard { audio: self.audio.clone(), source: self.source(), model: model.into() }
    }

    fn adlibs(&self, model: &str) -> Option<Heard> {
        self.stems.adlibs.clone().map(|path| Heard { audio: self.audio.clone(), source: Source::Stem(path), model: model.into() })
    }
}

/// What one aligner made of the song.
struct Ear {
    heard: Heard,
    emissions: Emissions,
    /// What it made of the adlib stem, when there is one.
    adlibs: Option<(Heard, Emissions)>,
    alphabet: Arc<Alphabet>,
}

/// What a transcriber wrote down.
struct Transcript {
    heard: Heard,
    language: Option<Language>,
    clips: Vec<Clip>,
}

/// Transcripts kept, enough to compare a few transcribers without asking them again.
const TRANSCRIPTS: usize = 4;

pub struct Pipeline {
    env: Environment,
    system: SystemInfo,
    /// `SOLOVEYKO_DEVICE=cpu|gpu` puts every model on one device (for testing and troubleshooting).
    force: Option<Device>,
    mix: Option<(PathBuf, Audio)>,
    vocals: Option<((PathBuf, Version), Audio)>,
    /// The loaded aligner: which one, the device it runs on, and the model.
    aligner: Option<(Version, Device, Aligner)>,
    /// One for each aligner of the last request, in its order.
    ears: Vec<Ear>,
    transcripts: Vec<Transcript>,
    /// Things the user should know about the last run, such as a GPU fallback.
    notices: Vec<String>,
}

impl Pipeline {
    pub fn new(system: SystemInfo) -> Result<Self> {
        let force = match std::env::var("SOLOVEYKO_DEVICE").as_deref() {
            Ok("cpu") => Some(Device::Cpu),
            Ok("gpu") => Some(Device::Gpu),
            _ => None,
        };
        Ok(Pipeline { env: engine::environment()?, system, force, mix: None, vocals: None, aligner: None, ears: Vec::new(), transcripts: Vec::new(), notices: Vec::new() })
    }

    fn device_for(&self, m: &models::Model) -> Device {
        self.force.unwrap_or_else(|| self.system.device_for(m))
    }

    /// Loads `m` on its preferred device, noting when the GPU provider wasn't available.
    fn load(&mut self, m: &models::Model, device: Device) -> Result<(Session, Device)> {
        let (session, used) = engine::load(&self.env, &m.session_path()?, device)?;
        if used != device {
            self.no_gpu(m);
        }
        Ok((session, used))
    }

    fn no_gpu(&mut self, m: &models::Model) {
        self.notices.push(format!("{}: the GPU backend couldn't start, so it ran on the CPU (slower).", m.name));
    }

    /// Notes a GPU failure that will be retried on the CPU.
    fn gpu_failed(&mut self, m: &models::Model, e: &anyhow::Error) {
        eprintln!("{} failed on the GPU, retrying on the CPU: {e:#}", m.name);
        self.notices.push(format!("{} ran out of GPU memory or hit a GPU error, so it ran on the CPU (slower).", m.name));
    }

    /// Notes it for [`Pipeline::take_notices`] when no aligner asked knows the script of `lines`.
    pub(crate) fn note_unknown_script(&mut self, lines: &[LineText]) {
        let notice = self.unknown_script(lines);
        self.notices.extend(notice);
    }

    /// Notices from the last [`Pipeline::emissions`] call, oldest first.
    pub fn take_notices(&mut self) -> Vec<String> {
        std::mem::take(&mut self.notices)
    }

    fn mix(&mut self, path: &Path) -> Result<&Audio> {
        if self.mix.as_ref().is_none_or(|(p, _)| p != path) {
            self.mix = Some((path.to_path_buf(), audio::decode(path)?));
        }
        Ok(&self.mix.as_ref().unwrap().1)
    }

    pub fn decode(&mut self, path: &Path) -> Result<&Audio> {
        self.mix(path)
    }

    /// The vocals `separator` finds in the song at `path`. The last song's are kept.
    pub fn vocals(&mut self, path: &Path, separator: &str, cancel: &AtomicBool, progress: &mut dyn FnMut(Stage, f32)) -> Result<&Audio> {
        let _run = Run::start();
        let key = (path.to_path_buf(), Version::from(separator));
        if self.vocals.as_ref().is_none_or(|(k, _)| *k != key) {
            let model = models::get(separator).context("unknown separator")?;
            let Kind::Separator(arch) = model.kind else { bail!("{} is not a separator", model.name) };
            ensure_installed(model)?;
            let mix = self.mix(path)?.clone();
            progress(Stage::LoadingModel, 0.0);
            // Free the aligner's memory first so large aligners and the separator never share the GPU.
            self.aligner = None;
            let (mut session, device) = self.load(model, self.device_for(model))?;
            let mut step = |p| {
                ensure!(!cancel.load(Ordering::Relaxed), "cancelled");
                progress(Stage::Separating, p);
                Ok(())
            };
            let vocals = match separate::separate(&mut session, arch, &mix, &mut step) {
                Err(e) if device == Device::Gpu && !cancel.load(Ordering::Relaxed) => {
                    drop(session);
                    self.gpu_failed(model, &e);
                    let (mut session, _) = self.load(model, Device::Cpu)?;
                    separate::separate(&mut session, arch, &mix, &mut step)?
                }
                result => result?,
            };
            self.vocals = Some((key, vocals));
        }
        Ok(&self.vocals.as_ref().unwrap().1)
    }

    /// Emissions for the lead of `req`, recomputing only the stages whose inputs changed. An adlib stem is
    /// heard along with it, for [`Pipeline::align`].
    pub fn emissions(
        &mut self,
        req: &Request,
        cancel: &AtomicBool,
        progress: &mut dyn FnMut(Stage, f32),
    ) -> Result<&Emissions> {
        let _run = Run::start();
        ensure!(!req.aligners.is_empty(), "no aligner was chosen");
        let mut kept = std::mem::take(&mut self.ears);
        // Emissions are large, so ones this request has no use for go before new ones come.
        kept.retain(|ear| req.aligners.iter().any(|a| req.voice(a) == ear.heard));
        for aligner in &req.aligners {
            let (voice, adlibs) = (req.voice(aligner), req.adlibs(aligner));
            let mut ear = match kept.iter().position(|ear| ear.heard == voice) {
                Some(i) => kept.swap_remove(i),
                None => {
                    let (emissions, alphabet) = self.hear(&voice, cancel, progress)?;
                    Ear { heard: voice, emissions, adlibs: None, alphabet }
                }
            };
            ear.adlibs.take_if(|(heard, _)| Some(&*heard) != adlibs.as_ref());
            if let Some(adlibs) = adlibs.filter(|_| ear.adlibs.is_none()) {
                let (emissions, _) = self.hear(&adlibs, cancel, progress)?;
                ear.adlibs = Some((adlibs, emissions));
            }
            self.ears.push(ear);
        }
        Ok(&self.ears[0].emissions)
    }

    /// The song or the voice in it, as the models take it: 16 kHz mono, as long as the song.
    fn listen(&mut self, audio: &Path, source: &Source, cancel: &AtomicBool, progress: &mut dyn FnMut(Stage, f32)) -> Result<Vec<f32>> {
        const RATE: u32 = aligner::SAMPLE_RATE as u32;
        progress(Stage::Decoding, 0.0);
        let duration = self.mix(audio)?.duration();
        let sound = match source {
            Source::Mix => self.mix(audio)?.clone(),
            Source::Separated(separator) => self.vocals(audio, &separator.id, cancel, progress)?.clone(),
            Source::Stem(path) => {
                let stem = audio::decode(path).with_context(|| format!("reading {}", path.display()))?;
                self.notices.extend(length_notice(path, stem.duration(), duration));
                stem
            }
        };
        progress(Stage::Decoding, 1.0);
        let mut wav = sound.resampled(RATE)?.to_mono();
        if let Source::Stem(_) = source {
            // Exports often stop at the last word; the lyrics' times cover the whole song.
            wav.resize((duration * f64::from(RATE)).ceil() as usize, 0.0);
        }
        Ok(wav)
    }

    /// What `transcriber` hears in the voice `req` asks for. Without a language it works that out itself.
    pub fn transcribe(&mut self, req: &Request, transcriber: &str, language: Option<Language>, cancel: &AtomicBool, progress: &mut dyn FnMut(Stage, f32)) -> Result<Vec<Clip>> {
        let _run = Run::start();
        let heard = req.voice(transcriber);
        if let Some(known) = self.transcripts.iter().find(|t| t.heard == heard && t.language == language) {
            return Ok(known.clips.clone());
        }
        let model = models::get(transcriber).context("unknown transcriber")?;
        let Kind::Transcriber(dialect) = model.kind else { bail!("{} is not a transcriber", model.name) };
        if let Some(language) = language.filter(|l| !dialect.knows(*l)) {
            bail!("{} doesn't know {}. Choose another transcriber", model.name, language.name);
        }
        ensure_installed(model)?;
        let ear = model.ear_path().context("the model has no part that listens")?;
        let wav = self.listen(&heard.audio, &heard.source, cancel, progress)?;
        let spans = transcribe::clips(&wav);
        let mut clips = Vec::new();
        if !spans.is_empty() {
            progress(Stage::LoadingModel, 0.0);
            // Large models never share the GPU.
            self.aligner = None;
            let mut write = |device| -> Result<Vec<Clip>> {
                let server = Server::start(&model.entry_path(), &ear, device, cancel)?;
                let mut clips = Vec::with_capacity(spans.len());
                for (n, &(start, end)) in spans.iter().enumerate() {
                    progress(Stage::Transcribing, n as f32 / spans.len() as f32);
                    let at = |secs: f64| ((secs * aligner::SAMPLE_RATE as f64) as usize).min(wav.len());
                    let text = server.transcribe(&wav[at(start)..at(end)], dialect, language, cancel)?;
                    clips.push(Clip { start, end, text: transcribe::unstuck(&text) });
                }
                Ok(clips)
            };
            let mut device = self.device_for(model);
            if device == Device::Gpu && !llama::finds_gpu() {
                self.no_gpu(model);
                device = Device::Cpu;
            }
            clips = match write(device) {
                Err(e) if device == Device::Gpu && !cancel.load(Ordering::Relaxed) => {
                    self.gpu_failed(model, &e);
                    write(Device::Cpu)?
                }
                result => result?,
            };
            progress(Stage::Transcribing, 1.0);
        }
        if self.transcripts.len() >= TRANSCRIPTS {
            self.transcripts.remove(0);
        }
        self.transcripts.push(Transcript { heard, language, clips: clips.clone() });
        Ok(clips)
    }

    /// The voice heard at each of `times`, or None where there is hardly any. Uses no aligner.
    pub fn voices(&mut self, req: &Request, times: &[(f64, f64)], cancel: &AtomicBool, progress: &mut dyn FnMut(Stage, f32)) -> Result<Vec<Option<Voice>>> {
        let _run = Run::start();
        let model = models::get(singers::MODEL).context("unknown voice model")?;
        ensure_installed(model)?;
        let source = req.source();
        ensure!(source != Source::Mix, "telling singers apart needs their voices without the music: choose a vocal separator or add the song's own vocals");
        let wav = self.listen(&req.audio, &source, cancel, progress)?;
        progress(Stage::LoadingModel, 0.0);
        let (mut session, _) = self.load(model, Device::Cpu)?;
        let mut voices = Vec::with_capacity(times.len());
        for (n, &time) in times.iter().enumerate() {
            ensure!(!cancel.load(Ordering::Relaxed), "cancelled");
            progress(Stage::Analyzing, n as f32 / times.len() as f32);
            voices.push(singers::listen(&mut session, &wav, time)?);
        }
        progress(Stage::Analyzing, 1.0);
        Ok(voices)
    }

    fn hear(&mut self, heard: &Heard, cancel: &AtomicBool, progress: &mut dyn FnMut(Stage, f32)) -> Result<(Emissions, Arc<Alphabet>)> {
        let aligner_model = models::get(&heard.model.id).context("unknown aligner")?;
        if aligner_model.role != Role::Aligner {
            bail!("{} is not an aligner", aligner_model.name);
        }
        let wav = self.listen(&heard.audio, &heard.source, cancel, progress)?;
        let sound = if heard.source == Source::Mix { Sound::Mix } else { Sound::Voice };
        let mut both = None;
        if let (Source::Separated(_), Kind::Aligner(Ctc { knows_music: true, .. })) = (&heard.source, aligner_model.kind) {
            // Separation takes some of the voice with the music. A model that knows songs hears best with half of it back.
            let song = self.listen(&heard.audio, &Source::Mix, cancel, progress)?;
            both = Some(wav.iter().zip(&song).map(|(voice, song)| (voice + song) / 2.0).collect::<Vec<f32>>());
        }
        let (mut emissions, alphabet) = self.run_aligner(aligner_model, &heard.model, both.as_ref().unwrap_or(&wav), cancel, progress)?;
        emissions.loudness = Some(Arc::new(Loudness::new(&wav, sound)));
        emissions.bands = Some(Arc::new(Bands::new(&wav)));
        Ok((emissions, alphabet))
    }

    fn run_aligner(&mut self, aligner_model: &models::Model, version: &Version, wav: &[f32], cancel: &AtomicBool, progress: &mut dyn FnMut(Stage, f32)) -> Result<(Emissions, Arc<Alphabet>)> {
        if self.aligner.as_ref().is_none_or(|(k, _, _)| k != version) {
            ensure_installed(aligner_model)?;
            progress(Stage::LoadingModel, 0.0);
            self.aligner = None;
            let (session, device) = self.load(aligner_model, self.device_for(aligner_model))?;
            self.aligner = Some((version.clone(), device, Aligner::new(aligner_model, session)?));
        }
        let (_, device, aligner) = self.aligner.as_mut().unwrap();
        match aligner.emissions(wav, cancel, &mut |p| progress(Stage::Analyzing, p)) {
            Err(e) if *device == Device::Gpu && !cancel.load(Ordering::Relaxed) => {
                self.aligner = None;
                self.gpu_failed(aligner_model, &e);
                progress(Stage::LoadingModel, 0.0);
                let (session, device) = self.load(aligner_model, Device::Cpu)?;
                let mut aligner = Aligner::new(aligner_model, session)?;
                let em = aligner.emissions(wav, cancel, &mut |p| progress(Stage::Analyzing, p))?;
                let alphabet = aligner.alphabet();
                self.aligner = Some((version.clone(), device, aligner));
                Ok((em, alphabet))
            }
            result => Ok((result?, aligner.alphabet())),
        }
    }

    /// Word times for `lines`, settled between the aligners asked, within `range` (the whole song when `None`), from the last
    /// [`Pipeline::emissions`] call.
    pub fn align(&self, lines: &[LineText], range: Option<(f64, f64)>, progress: &mut dyn FnMut(f32)) -> Result<Vec<LineTimes>> {
        ensure!(!self.ears.is_empty(), "emissions missing after computation");
        let of = self.ears.len() as f32;
        let runs = self.ears.iter().enumerate().map(|(n, ear)| {
            let adlibs = ear.adlibs.as_ref().map(|(_, e)| e);
            sync::sync_lines(&ear.emissions, adlibs, &|w| ear.alphabet.tokenize(w), lines, range, &mut |p| progress((n as f32 + p) / of))
        });
        Ok(agree::settle(runs.collect::<Result<_>>()?))
    }

    /// What to tell the user when no aligner asked knows the script most of `lines` are in.
    pub fn unknown_script(&self, lines: &[LineText]) -> Option<String> {
        let words: Vec<&String> = lines.iter().flat_map(|l| l.words.iter().chain(&l.background)).filter(|w| w.chars().any(char::is_alphabetic)).collect();
        let reads = |ear: &Ear| words.iter().filter(|w| ear.alphabet.knows(w)).count() * 2 >= words.len();
        let ear = self.ears.first().filter(|_| !self.ears.iter().any(reads))?;
        let name = models::get(&ear.heard.model.id).map_or("The aligner", |m| m.name);
        Some(format!("{name} doesn't know the script of these lyrics and read them spelled in letters it knows, so words may be misplaced. The Omnilingual models know more scripts."))
    }

    /// The audio `req`'s emissions came from: the separated vocals, or the mix when there is no separator.
    pub fn voice(&self, req: &Request) -> Option<&Audio> {
        match &req.separator {
            Some(sep) => self.vocals.as_ref().filter(|((path, id), _)| *path == req.audio && id.id == *sep).map(|(_, a)| a),
            None => self.mix.as_ref().filter(|(path, _)| *path == req.audio).map(|(_, a)| a),
        }
    }

    /// The main aligner's emissions from the last successful [`Pipeline::emissions`] call.
    pub fn cached(&self) -> Option<&Emissions> {
        self.ears.first().map(|ear| &ear.emissions)
    }

    /// Greedy transcript of the cached emissions (a check on what the model hears).
    pub fn transcript(&self) -> Option<String> {
        self.ears.first().map(|ear| ear.alphabet.greedy_transcript(&ear.emissions))
    }

    /// Token ids for `word` as the aligner of the cached emissions spells it.
    pub fn tokenize(&self, word: &str) -> Vec<u32> {
        self.ears.first().map(|ear| ear.alphabet.tokenize(word)).unwrap_or_default()
    }
}

fn ensure_installed(m: &models::Model) -> Result<()> {
    if let Some(why) = m.missing() {
        bail!(why);
    }
    Ok(())
}

/// A stem cut to another length than the song often starts at another moment too, and then every word is late or early.
fn length_notice(stem: &Path, stem_secs: f64, song_secs: f64) -> Option<String> {
    let off = stem_secs - song_secs;
    let name = stem.file_name().unwrap_or(stem.as_os_str()).to_string_lossy();
    let than = if off > 0.0 { "longer" } else { "shorter" };
    (off.abs() > 1.0).then(|| format!("{name} is {:.0} s {than} than the song. Check that both start at the same moment.", off.abs()))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn supplied_vocals_replace_separation() {
        let mut req = Request { audio: "song.flac".into(), aligners: vec!["a".into()], separator: Some("sep".into()), stems: Stems::default() };
        assert_eq!(req.voice("a").source, Source::Separated("sep".into()));
        assert_eq!(req.adlibs("a"), None);
        let voice = req.voice("a");
        req.stems.adlibs = Some("adlibs.wav".into());
        assert_eq!(req.voice("a"), voice, "adding adlibs keeps what was heard of the lead");
        assert_eq!(req.adlibs("a").unwrap().source, Source::Stem("adlibs.wav".into()));
        req.stems.vocals = Some("acapella.wav".into());
        assert_eq!(req.voice("a").source, Source::Stem("acapella.wav".into()));
    }

    #[test]
    fn a_stem_of_another_length_is_pointed_out() {
        assert_eq!(length_notice(Path::new("/m/lead.wav"), 180.4, 180.0), None);
        let notice = length_notice(Path::new("/m/lead.wav"), 168.0, 180.0).unwrap();
        assert!(notice.starts_with("lead.wav is 12 s shorter than the song"), "{notice}");
    }
}
