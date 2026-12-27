//! Audio → (optional vocal separation) → frame emissions, with caching between runs.

use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, Ordering};
use std::time::SystemTime;

use anyhow::{Context, Result, bail, ensure};
use ort::environment::Environment;
use ort::session::Session;
use serde::{Deserialize, Serialize};

use crate::aligner::{self, Aligner, Alphabet, Emissions};
use crate::audio::{self, Audio};
use crate::engine::{self, Device};
use crate::models::{self, Kind, Role};
use crate::separate;
use crate::sync::{self, LineText, LineTimes};
use crate::system::SystemInfo;

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize)]
#[serde(rename_all = "kebab-case")]
pub enum Stage {
    LoadingModel,
    Decoding,
    Separating,
    Analyzing,
    Aligning,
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
    pub aligner: String,
    /// Unused when the stems include the vocals.
    pub separator: Option<String>,
    pub stems: Stems,
}

/// A model as it was when it was added. One added again may have changed.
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

/// What a set of emissions was computed from.
#[derive(Debug, Clone, PartialEq, Eq)]
struct Heard {
    audio: PathBuf,
    source: Source,
    aligner: Version,
}

impl Request {
    fn voice(&self) -> Heard {
        self.heard(match (&self.stems.vocals, &self.separator) {
            (Some(path), _) => Source::Stem(path.clone()),
            (None, Some(separator)) => Source::Separated(separator.as_str().into()),
            (None, None) => Source::Mix,
        })
    }

    fn adlibs(&self) -> Option<Heard> {
        self.stems.adlibs.clone().map(|path| self.heard(Source::Stem(path)))
    }

    fn heard(&self, source: Source) -> Heard {
        Heard { audio: self.audio.clone(), source, aligner: self.aligner.as_str().into() }
    }
}

pub struct Pipeline {
    env: Environment,
    system: SystemInfo,
    /// `SOLOVEYKO_DEVICE=cpu|gpu` puts every model on one device (for testing and troubleshooting).
    force: Option<Device>,
    mix: Option<(PathBuf, Audio)>,
    vocals: Option<((PathBuf, Version), Audio)>,
    /// The loaded aligner: which one, the device it runs on, and the model.
    aligner: Option<(Version, Device, Aligner)>,
    emissions: Option<(Heard, Emissions, Arc<Alphabet>)>,
    /// Emissions of the adlib stem, when the last request had one.
    adlibs: Option<(Heard, Emissions, Arc<Alphabet>)>,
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
        Ok(Pipeline { env: engine::environment()?, system, force, mix: None, vocals: None, aligner: None, emissions: None, adlibs: None, notices: Vec::new() })
    }

    fn device_for(&self, m: &models::Model) -> Device {
        self.force.unwrap_or_else(|| self.system.device_for(m))
    }

    /// Loads `m` on its preferred device, noting when the GPU provider wasn't available.
    fn load(&mut self, m: &models::Model, device: Device) -> Result<(Session, Device)> {
        let (session, used) = engine::load(&self.env, &m.session_path()?, device)?;
        if used != device {
            self.notices.push(format!("{}: the GPU backend couldn't start, so it ran on the CPU (slower).", m.name));
        }
        Ok((session, used))
    }

    /// Notes a GPU failure that will be retried on the CPU.
    fn gpu_failed(&mut self, m: &models::Model, e: &anyhow::Error) {
        eprintln!("{} failed on the GPU, retrying on the CPU: {e:#}", m.name);
        self.notices.push(format!("{} ran out of GPU memory or hit a GPU error, so it ran on the CPU (slower).", m.name));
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
        let (voice, adlibs) = (req.voice(), req.adlibs());
        self.emissions.take_if(|(heard, ..)| *heard != voice);
        self.adlibs.take_if(|(heard, ..)| Some(&*heard) != adlibs.as_ref());
        if self.emissions.is_none() {
            let (emissions, alphabet) = self.hear(&voice, cancel, progress)?;
            self.emissions = Some((voice, emissions, alphabet));
        }
        if let Some(adlibs) = adlibs.filter(|_| self.adlibs.is_none()) {
            let (emissions, alphabet) = self.hear(&adlibs, cancel, progress)?;
            self.adlibs = Some((adlibs, emissions, alphabet));
        }
        Ok(&self.emissions.as_ref().unwrap().1)
    }

    fn hear(&mut self, heard: &Heard, cancel: &AtomicBool, progress: &mut dyn FnMut(Stage, f32)) -> Result<(Emissions, Arc<Alphabet>)> {
        const RATE: u32 = aligner::SAMPLE_RATE as u32;
        let aligner_model = models::get(&heard.aligner.id).context("unknown aligner")?;
        if aligner_model.role != Role::Aligner {
            bail!("{} is not an aligner", aligner_model.name);
        }
        progress(Stage::Decoding, 0.0);
        let duration = self.mix(&heard.audio)?.duration();
        let source = match &heard.source {
            Source::Mix => self.mix(&heard.audio)?.clone(),
            Source::Separated(separator) => self.vocals(&heard.audio, &separator.id, cancel, progress)?.clone(),
            Source::Stem(path) => {
                let stem = audio::decode(path).with_context(|| format!("reading {}", path.display()))?;
                self.notices.extend(length_notice(path, stem.duration(), duration));
                stem
            }
        };
        progress(Stage::Decoding, 1.0);
        let mut wav = source.resampled(RATE)?.to_mono();
        if let Source::Stem(_) = heard.source {
            // Exports often stop at the last word; the lyrics' times cover the whole song.
            wav.resize((duration * f64::from(RATE)).ceil() as usize, 0.0);
        }

        if self.aligner.as_ref().is_none_or(|(k, _, _)| *k != heard.aligner) {
            ensure_installed(aligner_model)?;
            progress(Stage::LoadingModel, 0.0);
            self.aligner = None;
            let (session, device) = self.load(aligner_model, self.device_for(aligner_model))?;
            self.aligner = Some((heard.aligner.clone(), device, Aligner::new(aligner_model, session)?));
        }
        let (_, device, aligner) = self.aligner.as_mut().unwrap();
        match aligner.emissions(&wav, cancel, &mut |p| progress(Stage::Analyzing, p)) {
            Err(e) if *device == Device::Gpu && !cancel.load(Ordering::Relaxed) => {
                self.aligner = None;
                self.gpu_failed(aligner_model, &e);
                progress(Stage::LoadingModel, 0.0);
                let (session, device) = self.load(aligner_model, Device::Cpu)?;
                let mut aligner = Aligner::new(aligner_model, session)?;
                let em = aligner.emissions(&wav, cancel, &mut |p| progress(Stage::Analyzing, p))?;
                let alphabet = aligner.alphabet();
                self.aligner = Some((heard.aligner.clone(), device, aligner));
                Ok((em, alphabet))
            }
            result => Ok((result?, aligner.alphabet())),
        }
    }

    /// Word times for `lines` within `range` (the whole song when `None`), from the last
    /// [`Pipeline::emissions`] call.
    pub fn align(&self, lines: &[LineText], range: Option<(f64, f64)>, progress: &mut dyn FnMut(f32)) -> Result<Vec<LineTimes>> {
        let voice = self.cached().context("emissions missing after computation")?;
        let adlibs = self.adlibs.as_ref().map(|(_, e, _)| e);
        sync::sync_lines(voice, adlibs, &|w| self.tokenize(w), lines, range, progress)
    }

    /// The audio `req`'s emissions came from: the separated vocals, or the mix when there is no separator.
    pub fn voice(&self, req: &Request) -> Option<&Audio> {
        match &req.separator {
            Some(sep) => self.vocals.as_ref().filter(|((path, id), _)| *path == req.audio && id.id == *sep).map(|(_, a)| a),
            None => self.mix.as_ref().filter(|(path, _)| *path == req.audio).map(|(_, a)| a),
        }
    }

    /// Emissions from the last successful [`Pipeline::emissions`] call.
    pub fn cached(&self) -> Option<&Emissions> {
        self.emissions.as_ref().map(|(_, e, _)| e)
    }

    /// Greedy transcript of the cached emissions (a check on what the model hears).
    pub fn transcript(&self) -> Option<String> {
        self.emissions.as_ref().map(|(_, emissions, alphabet)| alphabet.greedy_transcript(emissions))
    }

    /// Token ids for `word` as the aligner of the cached emissions spells it.
    pub fn tokenize(&self, word: &str) -> Vec<u32> {
        self.emissions.as_ref().map(|(_, _, alphabet)| alphabet.tokenize(word)).unwrap_or_default()
    }
}

fn ensure_installed(m: &models::Model) -> Result<()> {
    if !m.installed() {
        bail!("{} is not downloaded yet", m.name);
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
        let mut req = Request { audio: "song.flac".into(), aligner: "a".into(), separator: Some("sep".into()), stems: Stems::default() };
        assert_eq!(req.voice().source, Source::Separated("sep".into()));
        assert_eq!(req.adlibs(), None);
        let voice = req.voice();
        req.stems.adlibs = Some("adlibs.wav".into());
        assert_eq!(req.voice(), voice, "adding adlibs keeps what was heard of the lead");
        assert_eq!(req.adlibs().unwrap().source, Source::Stem("adlibs.wav".into()));
        req.stems.vocals = Some("acapella.wav".into());
        assert_eq!(req.voice().source, Source::Stem("acapella.wav".into()));
    }

    #[test]
    fn a_stem_of_another_length_is_pointed_out() {
        assert_eq!(length_notice(Path::new("/m/lead.wav"), 180.4, 180.0), None);
        let notice = length_notice(Path::new("/m/lead.wav"), 168.0, 180.0).unwrap();
        assert!(notice.starts_with("lead.wav is 12 s shorter than the song"), "{notice}");
    }
}
