//! Hardware detection and model recommendations.

use serde::Serialize;

use crate::engine::Device;
use crate::models::{self, Model, Role};

#[derive(Debug, Clone, Serialize)]
#[serde(rename_all = "camelCase")]
pub struct Gpu {
    pub name: String,
    pub vendor: &'static str,
    pub vram_mb: Option<u64>,
    pub unified_memory: bool,
}

#[derive(Debug, Clone, Serialize)]
#[serde(rename_all = "camelCase")]
pub struct SystemInfo {
    pub os: &'static str,
    pub ram_mb: u64,
    pub cpu_threads: usize,
    pub gpus: Vec<Gpu>,
    /// The GPU backends this build tries, in order.
    pub gpu_backend: String,
    pub recommendation: String,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize)]
#[serde(rename_all = "kebab-case")]
pub enum Fit {
    Recommended,
    Good,
    Slow,
    TooBig,
}

fn vendor_of(id: u32) -> &'static str {
    match id {
        0x10de => "nvidia",
        0x1002 | 0x1022 => "amd",
        0x8086 => "intel",
        0x106b => "apple",
        _ => "other",
    }
}

#[cfg(target_os = "linux")]
fn detect_gpus() -> Vec<Gpu> {
    let mut gpus = Vec::new();
    if let Ok(out) = std::process::Command::new("nvidia-smi")
        .args(["--query-gpu=name,memory.total", "--format=csv,noheader,nounits"])
        .output()
        && out.status.success()
    {
        for line in String::from_utf8_lossy(&out.stdout).lines() {
            if let Some((name, mem)) = line.rsplit_once(',') {
                gpus.push(Gpu { name: name.trim().into(), vendor: "nvidia", vram_mb: mem.trim().parse().ok(), unified_memory: false });
            }
        }
    }
    let Ok(cards) = std::fs::read_dir("/sys/class/drm") else { return gpus };
    for card in cards.flatten() {
        let name = card.file_name().to_string_lossy().to_string();
        if !name.starts_with("card") || name.contains('-') {
            continue;
        }
        let dev = card.path().join("device");
        let read = |f: &str| std::fs::read_to_string(dev.join(f)).map(|s| s.trim().to_string()).ok();
        let Some(vendor_id) = read("vendor").and_then(|v| u32::from_str_radix(v.trim_start_matches("0x"), 16).ok()) else { continue };
        let vendor = vendor_of(vendor_id);
        if vendor == "nvidia" && !gpus.is_empty() {
            continue;
        }
        let vram_mb = read("mem_info_vram_total").and_then(|b| b.parse::<u64>().ok()).map(|b| b / (1 << 20));
        let label = read("product_name").unwrap_or_else(|| match vendor {
            "amd" => "AMD GPU".into(),
            "intel" => "Intel GPU".into(),
            "nvidia" => "NVIDIA GPU".into(),
            _ => "GPU".into(),
        });
        // Intel iGPUs (and APUs reporting a tiny carve-out) share system RAM; treat their VRAM as unknown.
        let vram_mb = vram_mb.filter(|&mb| mb >= 1024);
        gpus.push(Gpu { name: label, vendor, vram_mb, unified_memory: false });
    }
    gpus
}

#[cfg(windows)]
fn detect_gpus() -> Vec<Gpu> {
    use windows::Win32::Graphics::Dxgi::{CreateDXGIFactory1, DXGI_ADAPTER_FLAG_SOFTWARE, IDXGIFactory1};
    let mut gpus = Vec::new();
    let Ok(factory) = (unsafe { CreateDXGIFactory1::<IDXGIFactory1>() }) else { return gpus };
    let mut i = 0;
    while let Ok(adapter) = unsafe { factory.EnumAdapters1(i) } {
        i += 1;
        let Ok(desc) = (unsafe { adapter.GetDesc1() }) else { continue };
        // Skip WARP and Microsoft's Basic Render/Display adapters (vendor 0x1414), which VMs don't flag as software.
        if desc.Flags & DXGI_ADAPTER_FLAG_SOFTWARE.0 as u32 != 0 || desc.VendorId == 0x1414 {
            continue;
        }
        let end = desc.Description.iter().position(|&c| c == 0).unwrap_or(desc.Description.len());
        let name = String::from_utf16_lossy(&desc.Description[..end]);
        let vram = desc.DedicatedVideoMemory as u64 / (1 << 20);
        gpus.push(Gpu { name, vendor: vendor_of(desc.VendorId), vram_mb: (vram >= 1024).then_some(vram), unified_memory: false });
    }
    gpus
}

#[cfg(target_os = "macos")]
fn detect_gpus() -> Vec<Gpu> {
    if cfg!(target_arch = "aarch64") {
        // Metal lets the GPU use roughly 70% of unified memory.
        let ram = total_ram_mb();
        vec![Gpu { name: "Apple Silicon GPU".into(), vendor: "apple", vram_mb: Some(ram * 7 / 10), unified_memory: true }]
    } else {
        Vec::new()
    }
}

fn total_ram_mb() -> u64 {
    let Ok(mut sys) = sysinfo::System::new() else { return 8 * 1024 };
    sys.refresh_memory();
    sys.total_memory() / (1 << 20)
}

pub fn detect() -> SystemInfo {
    let mut info = SystemInfo {
        os: if cfg!(windows) { "windows" } else if cfg!(target_os = "macos") { "macos" } else { "linux" },
        ram_mb: total_ram_mb(),
        cpu_threads: std::thread::available_parallelism().map_or(4, |n| n.get()),
        gpus: detect_gpus(),
        gpu_backend: if crate::engine::GPU_BACKENDS.is_empty() { "none (CPU-only build)".into() } else { crate::engine::GPU_BACKENDS.join(", then ") },
        recommendation: String::new(),
    };
    info.recommendation = recommendation_text(&info);
    info
}

/// VRAM left for the desktop, browser and compositor on a dedicated GPU. Without it a model that
/// "fits" on paper fails mid-run (Omnilingual 7B on a 16 GB card with a busy desktop does).
const DESKTOP_RESERVE_MB: u64 = 2_048;

/// Below this many CPU threads, Omnilingual 1B takes minutes per song on the CPU.
const FAST_CPU_THREADS: usize = 12;

impl SystemInfo {
    /// Memory the best GPU can give a model, or 0 without a usable GPU (or a build without GPU backends).
    pub fn usable_vram_mb(&self) -> u64 {
        if crate::engine::GPU_BACKENDS.is_empty() {
            return 0;
        }
        self.gpus
            .iter()
            .filter_map(|g| Some(if g.unified_memory { g.vram_mb? } else { g.vram_mb?.saturating_sub(DESKTOP_RESERVE_MB) }))
            .max()
            .unwrap_or(0)
    }

    pub fn device_for(&self, m: &Model) -> Device {
        if m.vram_mb > 0 && m.vram_mb as u64 <= self.usable_vram_mb() { Device::Gpu } else { Device::Cpu }
    }

    fn cpu_speed_factor(&self) -> f64 {
        8.0 / self.cpu_threads.clamp(2, 32) as f64
    }

    /// Estimated seconds to process a typical 3.5-minute song on the CPU.
    fn cpu_secs_per_song(&self, m: &Model) -> f64 {
        m.cpu_secs_per_min as f64 * self.cpu_speed_factor() * 3.5
    }

    pub fn fit(&self, m: &Model) -> (Fit, String) {
        let vram = self.usable_vram_mb();
        let gb = |mb: u64| format!("{:.1} GB", mb as f64 / 1024.0);
        let on_gpu = self.device_for(m) == Device::Gpu;
        if self.recommended(m.role) == Some(m.id) {
            let why = if on_gpu {
                format!("Best fit for {} of usable GPU memory", gb(vram))
            } else {
                format!("Best choice for this CPU, about {:.0} s per song", self.cpu_secs_per_song(m))
            };
            return (Fit::Recommended, why);
        }
        if on_gpu {
            return (Fit::Good, format!("Runs on your GPU (needs ~{}, {} usable)", gb(m.vram_mb as u64), gb(vram)));
        }
        if m.ram_mb as u64 > self.ram_mb * 8 / 10 {
            return (Fit::TooBig, format!("Needs ~{} of memory; you have {} RAM{}", gb(m.ram_mb as u64), gb(self.ram_mb),
                if vram > 0 { format!(" and {} usable VRAM", gb(vram)) } else { String::new() }));
        }
        let secs = self.cpu_secs_per_song(m);
        let gpu_note = format!("needs ~{} free VRAM for GPU", gb(m.vram_mb as u64 + DESKTOP_RESERVE_MB));
        if secs <= 90.0 {
            (Fit::Good, format!("Runs on CPU, about {secs:.0} s per song ({gpu_note})"))
        } else {
            (Fit::Slow, format!("CPU fallback, roughly {:.0} min per song ({gpu_note})", secs / 60.0))
        }
    }

    /// The default model for a role on this machine.
    ///
    /// On 18 hard-to-understand rap songs, Omnilingual 1B and 3B put 88% of words within 50 ms of each
    /// other and tie on line timing, while 1B runs twice as fast, transcribes sung vocals better and its
    /// confidence scores flag far fewer words for review. 7B scored lowest. So 1B is the default wherever
    /// it runs comfortably, and 300M covers small GPUs and slow CPUs.
    pub fn recommended(&self, role: Role) -> Option<&'static str> {
        match role {
            Role::Aligner => {
                let one_b = crate::models::get("omni-1b")?;
                let fast_cpu = self.cpu_threads >= FAST_CPU_THREADS && one_b.ram_mb as u64 <= self.ram_mb / 2;
                Some(if self.device_for(one_b) == Device::Gpu || fast_cpu { "omni-1b" } else { "omni-300m" })
            }
            Role::Separator => Some("mdx-voc-ft"),
            Role::Transcriber => Some("cohere-transcribe"),
            Role::Voice => Some(crate::singers::MODEL),
        }
    }
}

fn recommendation_text(info: &SystemInfo) -> String {
    let Some(aligner) = info.recommended(Role::Aligner).and_then(crate::models::get) else { return String::new() };
    let gpu = info.gpus.iter().max_by_key(|g| g.vram_mb.unwrap_or(0));
    let vram_gb = info.usable_vram_mb() as f64 / 1024.0;
    match gpu {
        Some(g) if info.device_for(aligner) == Device::Gpu => format!(
            "{}: {} runs on the GPU via {} with MDX-Net vocal separation. {}",
            g.name,
            aligner.name,
            info.gpu_backend,
            if vram_gb >= 8.0 {
                format!("Omnilingual 3B also fits in your {vram_gb:.0} GB of usable memory; it times words the same as 1B in our tests and is slower.")
            } else {
                "It knows the most languages and places words well for its speed.".into()
            }
        ),
        Some(g) => format!("{} has too little free memory for the larger models, so {} runs on the CPU with MDX-Net.", g.name, aligner.name),
        None => format!("No GPU detected; {} with MDX-Net runs on the CPU ({} threads).", aligner.name, info.cpu_threads),
    }
}

/// Every model with its fit on this machine.
pub fn fits(info: &SystemInfo) -> Vec<(&'static Model, Fit, String)> {
    models::all().into_iter().map(|m| {
        let (fit, why) = info.fit(m);
        (m, fit, why)
    }).collect()
}
