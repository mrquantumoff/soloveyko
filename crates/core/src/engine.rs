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
    /// Whichever of [`GPU_BACKENDS`] initializes first.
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

/// The GPU backends compiled into this build, in the order they're tried.
pub const GPU_BACKENDS: &[&str] = &[
    #[cfg(feature = "cuda")]
    "CUDA",
    #[cfg(feature = "directml")]
    "DirectML",
    #[cfg(feature = "coreml")]
    "CoreML",
    #[cfg(feature = "webgpu")]
    "WebGPU (Vulkan)",
];

fn provider(name: &str) -> ort::ep::ExecutionProviderDispatch {
    match name {
        #[cfg(feature = "cuda")]
        "CUDA" => ort::ep::CUDA::default().build().error_on_failure(),
        #[cfg(feature = "directml")]
        "DirectML" => ort::ep::DirectML::default().build().error_on_failure(),
        #[cfg(feature = "coreml")]
        "CoreML" => ort::ep::CoreML::default().build().error_on_failure(),
        #[cfg(feature = "webgpu")]
        "WebGPU (Vulkan)" => ort::ep::WebGPU::default().build().error_on_failure(),
        _ => unreachable!("{name} is not compiled in"),
    }
}

/// Loads `model` on `device`, trying each compiled GPU backend in turn and falling back to the CPU
/// if none initializes. Returns the device actually used.
pub fn load(env: &Environment, model: &Path, device: Device) -> Result<(Session, Device)> {
    if device == Device::Gpu {
        for &name in GPU_BACKENDS {
            let attempt = builder(env)?
                .with_execution_providers([provider(name)])
                .map_err(|e| anyhow::anyhow!("{e}"))
                .and_then(|mut b| Ok(b.commit_from_file(model)?));
            match attempt {
                Ok(s) => return Ok((s, Device::Gpu)),
                Err(e) => eprintln!("{name} unavailable: {e:#}"),
            }
        }
    }
    Ok((builder(env)?.commit_from_file(model)?, Device::Cpu))
}
