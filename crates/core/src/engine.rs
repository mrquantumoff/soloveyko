//! ONNX Runtime sessions on the best available execution provider.

use std::path::Path;

use anyhow::Result;
use ort::environment::Environment;
use ort::session::Session;
use ort::session::builder::GraphOptimizationLevel;
use serde::{Deserialize, Serialize};

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum Device {
    Cpu,
    /// DirectML on Windows, CoreML on macOS, WebGPU (Vulkan) on Linux.
    Gpu,
}

pub fn environment() -> Result<Environment> {
    Ok(ort::init().with_name("soloveyko").build()?)
}

fn builder(env: &Environment) -> Result<ort::session::builder::SessionBuilder> {
    Ok(Session::builder(env)?
        .with_optimization_level(GraphOptimizationLevel::Level3)
        .map_err(|e| anyhow::anyhow!("{e}"))?
        .with_memory_pattern(false)
        .map_err(|e| anyhow::anyhow!("{e}"))?)
}

#[cfg(target_os = "linux")]
fn gpu_provider() -> ort::ep::ExecutionProviderDispatch {
    ort::ep::WebGPU::default().build().error_on_failure()
}
#[cfg(windows)]
fn gpu_provider() -> ort::ep::ExecutionProviderDispatch {
    ort::ep::DirectML::default().build().error_on_failure()
}
#[cfg(target_os = "macos")]
fn gpu_provider() -> ort::ep::ExecutionProviderDispatch {
    ort::ep::CoreML::default().build().error_on_failure()
}

/// Loads `model` on `device`, falling back to CPU if the GPU provider can't initialize.
/// Returns the device actually used.
pub fn load(env: &Environment, model: &Path, device: Device) -> Result<(Session, Device)> {
    if device == Device::Gpu {
        let attempt = builder(env)?
            .with_execution_providers([gpu_provider()])
            .map_err(|e| anyhow::anyhow!("{e}"))
            .and_then(|mut b| Ok(b.commit_from_file(model)?));
        match attempt {
            Ok(s) => return Ok((s, Device::Gpu)),
            Err(e) => eprintln!("GPU provider unavailable, using CPU: {e:#}"),
        }
    }
    Ok((builder(env)?.commit_from_file(model)?, Device::Cpu))
}
