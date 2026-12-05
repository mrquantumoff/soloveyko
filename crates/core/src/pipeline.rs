//! Audio → (optional vocal separation) → frame emissions, with caching between runs.

use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, Ordering};

use anyhow::{Context, Result, bail};
use ort::environment::Environment;
use ort::session::Session;
use serde::Serialize;

use crate::aligner::{self, Aligner, Emissions};
use crate::audio::{self, Audio};
use crate::engine::{self, Device};
use crate::models::{self, Kind, Role};
use crate::separate;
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

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Request {
    pub audio: PathBuf,
    pub aligner: String,
    pub separator: Option<String>,
}

pub struct Pipeline {
    env: Environment,
    system: SystemInfo,
    /// `SOLOVEYKO_DEVICE=cpu|gpu` puts every model on one device (for testing and troubleshooting).
    force: Option<Device>,
    mix: Option<(PathBuf, Audio)>,
    vocals: Option<((PathBuf, String), Audio)>,
    /// The loaded aligner: catalog id, the device it runs on, and the model.
    aligner: Option<(String, Device, Aligner)>,
    emissions: Option<(Request, Emissions)>,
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
        Ok(Pipeline { env: engine::environment()?, system, force, mix: None, vocals: None, aligner: None, emissions: None, notices: Vec::new() })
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

    /// Emissions for `req`, recomputing only the stages whose inputs changed.
    pub fn emissions(
        &mut self,
        req: &Request,
        cancel: &AtomicBool,
        progress: &mut dyn FnMut(Stage, f32),
    ) -> Result<&Emissions> {
        if self.emissions.as_ref().is_some_and(|(r, _)| r == req) {
            return Ok(&self.emissions.as_ref().unwrap().1);
        }
        self.emissions = None;
        let aligner_model = models::get(&req.aligner).context("unknown aligner")?;
        if aligner_model.role != Role::Aligner {
            bail!("{} is not an aligner", aligner_model.name);
        }
        progress(Stage::Decoding, 0.0);
        self.mix(&req.audio)?;
        progress(Stage::Decoding, 1.0);

        let source = match &req.separator {
            None => self.mix.as_ref().unwrap().1.clone(),
            Some(sep_id) => {
                let key = (req.audio.clone(), sep_id.clone());
                if self.vocals.as_ref().is_none_or(|(k, _)| *k != key) {
                    let sep = models::get(sep_id).context("unknown separator")?;
                    let Kind::Separator(arch) = sep.kind else { bail!("{} is not a separator", sep.name) };
                    ensure_installed(sep)?;
                    progress(Stage::LoadingModel, 0.0);
                    // Free the aligner's memory first so large aligners and the separator never share the GPU.
                    self.aligner = None;
                    let (mut session, device) = self.load(sep, self.device_for(sep))?;
                    let mix = self.mix.as_ref().unwrap().1.clone();
                    let vocals = match separate::separate(&mut session, arch, &mix, &mut |p| progress(Stage::Separating, p)) {
                        Err(e) if device == Device::Gpu && !cancel.load(Ordering::Relaxed) => {
                            drop(session);
                            self.gpu_failed(sep, &e);
                            let (mut session, _) = self.load(sep, Device::Cpu)?;
                            separate::separate(&mut session, arch, &mix, &mut |p| progress(Stage::Separating, p))?
                        }
                        result => result?,
                    };
                    self.vocals = Some((key, vocals));
                }
                self.vocals.as_ref().unwrap().1.clone()
            }
        };
        let wav = source.resampled(aligner::SAMPLE_RATE as u32)?.to_mono();

        if self.aligner.as_ref().is_none_or(|(k, _, _)| *k != req.aligner) {
            ensure_installed(aligner_model)?;
            progress(Stage::LoadingModel, 0.0);
            self.aligner = None;
            let (session, device) = self.load(aligner_model, self.device_for(aligner_model))?;
            self.aligner = Some((req.aligner.clone(), device, Aligner::new(aligner_model, session)?));
        }
        let (_, device, aligner) = self.aligner.as_mut().unwrap();
        let em = match aligner.emissions(&wav, cancel, &mut |p| progress(Stage::Analyzing, p)) {
            Err(e) if *device == Device::Gpu && !cancel.load(Ordering::Relaxed) => {
                self.aligner = None;
                self.gpu_failed(aligner_model, &e);
                progress(Stage::LoadingModel, 0.0);
                let (session, device) = self.load(aligner_model, Device::Cpu)?;
                let mut aligner = Aligner::new(aligner_model, session)?;
                let em = aligner.emissions(&wav, cancel, &mut |p| progress(Stage::Analyzing, p))?;
                self.aligner = Some((req.aligner.clone(), device, aligner));
                em
            }
            result => result?,
        };
        self.emissions = Some((req.clone(), em));
        Ok(&self.emissions.as_ref().unwrap().1)
    }

    /// The audio `req`'s emissions came from: the separated vocals, or the mix when there is no separator.
    pub fn voice(&self, req: &Request) -> Option<&Audio> {
        match &req.separator {
            Some(sep) => self.vocals.as_ref().filter(|((path, id), _)| *path == req.audio && id == sep).map(|(_, a)| a),
            None => self.mix.as_ref().filter(|(path, _)| *path == req.audio).map(|(_, a)| a),
        }
    }

    /// Emissions from the last successful [`Pipeline::emissions`] call.
    pub fn cached(&self) -> Option<&Emissions> {
        self.emissions.as_ref().map(|(_, e)| e)
    }

    /// Greedy transcript of the cached emissions (a check on what the model hears).
    pub fn transcript(&self) -> Option<String> {
        Some(self.aligner.as_ref()?.2.greedy_transcript(self.cached()?))
    }

    /// Token ids for `word` under the currently loaded aligner.
    pub fn tokenize(&self, word: &str) -> Vec<u32> {
        self.aligner.as_ref().map(|(_, _, a)| a.tokenize(word)).unwrap_or_default()
    }
}

fn ensure_installed(m: &models::Model) -> Result<()> {
    if !m.installed() {
        bail!("{} is not downloaded yet", m.name);
    }
    Ok(())
}
