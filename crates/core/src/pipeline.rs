//! Audio → (optional vocal separation) → frame emissions, with caching between runs.

use std::path::{Path, PathBuf};
use std::sync::atomic::AtomicBool;

use anyhow::{Context, Result, bail};
use ort::environment::Environment;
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
    aligner: Option<(String, Aligner)>,
    emissions: Option<(Request, Emissions)>,
}

impl Pipeline {
    pub fn new(system: SystemInfo) -> Result<Self> {
        let force = match std::env::var("SOLOVEYKO_DEVICE").as_deref() {
            Ok("cpu") => Some(Device::Cpu),
            Ok("gpu") => Some(Device::Gpu),
            _ => None,
        };
        Ok(Pipeline { env: engine::environment()?, system, force, mix: None, vocals: None, aligner: None, emissions: None })
    }

    fn device_for(&self, m: &models::Model) -> Device {
        self.force.unwrap_or_else(|| self.system.device_for(m))
    }

    fn mix(&mut self, path: &Path) -> Result<&Audio> {
        if self.mix.as_ref().is_none_or(|(p, _)| p != path) {
            self.mix = Some((path.to_path_buf(), audio::decode(path)?));
        }
        Ok(&self.mix.as_ref().unwrap().1)
    }

    /// The most recently decoded audio file.
    pub fn current_audio(&self) -> Option<&Path> {
        self.mix.as_ref().map(|(p, _)| p.as_path())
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
                    let (mut session, _) = engine::load(&self.env, &sep.entry_path(), self.device_for(sep))?;
                    let mix = &self.mix.as_ref().unwrap().1;
                    let vocals = separate::separate(&mut session, arch, mix, &mut |p| progress(Stage::Separating, p))?;
                    self.vocals = Some((key, vocals));
                }
                self.vocals.as_ref().unwrap().1.clone()
            }
        };
        let wav = source.resampled(aligner::SAMPLE_RATE as u32)?.to_mono();

        if self.aligner.as_ref().is_none_or(|(k, _)| *k != req.aligner) {
            ensure_installed(aligner_model)?;
            progress(Stage::LoadingModel, 0.0);
            self.aligner = None;
            let (session, _) = engine::load(&self.env, &aligner_model.entry_path(), self.device_for(aligner_model))?;
            self.aligner = Some((req.aligner.clone(), Aligner::new(aligner_model, session)?));
        }
        let aligner = &mut self.aligner.as_mut().unwrap().1;
        let em = aligner.emissions(&wav, cancel, &mut |p| progress(Stage::Analyzing, p))?;
        self.emissions = Some((req.clone(), em));
        Ok(&self.emissions.as_ref().unwrap().1)
    }

    /// Emissions from the last successful [`Pipeline::emissions`] call.
    pub fn cached(&self) -> Option<&Emissions> {
        self.emissions.as_ref().map(|(_, e)| e)
    }

    /// Greedy transcript of the cached emissions (a check on what the model hears).
    pub fn transcript(&self) -> Option<String> {
        Some(self.aligner.as_ref()?.1.greedy_transcript(self.cached()?))
    }

    /// Token ids for `word` under the currently loaded aligner.
    pub fn tokenize(&self, word: &str) -> Vec<u32> {
        self.aligner.as_ref().map(|(_, a)| a.tokenize(word)).unwrap_or_default()
    }
}

fn ensure_installed(m: &models::Model) -> Result<()> {
    if !m.installed() {
        bail!("{} is not downloaded yet", m.name);
    }
    Ok(())
}
