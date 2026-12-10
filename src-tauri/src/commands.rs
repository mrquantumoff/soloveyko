//! Tauri commands; shapes mirror `src/api.ts`.

use std::io::Write;
use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, Ordering};
use std::time::Instant;

use serde::{Deserialize, Serialize};
use soloveyko_cli::integrations::{self, AutoEnableMcpResult, McpClientId, McpIntegrationsStatus};
use soloveyko_core::aligner::WordTime;
use soloveyko_core::sync::{self, LineText};
use soloveyko_core::audio::Audio;
use soloveyko_core::models::{self, Role};
use soloveyko_core::pipeline::{Request, Stage};
use soloveyko_core::system::{self, Fit, SystemInfo};
use tauri::{AppHandle, Emitter, Manager, State};

use crate::AppState;

pub(crate) type CmdResult<T> = Result<T, String>;

pub(crate) fn err(e: impl std::fmt::Display) -> String {
    e.to_string()
}

pub(crate) async fn blocking<T: Send + 'static>(f: impl FnOnce() -> anyhow::Result<T> + Send + 'static) -> CmdResult<T> {
    tauri::async_runtime::spawn_blocking(f).await.map_err(err)?.map_err(|e| format!("{e:#}"))
}

#[tauri::command]
pub fn system_info(state: State<AppState>) -> SystemInfo {
    state.system.clone()
}

#[derive(Serialize)]
#[serde(rename_all = "camelCase")]
pub struct ModelEntry {
    id: &'static str,
    name: &'static str,
    role: Role,
    description: &'static str,
    download_bytes: u64,
    vram_mb: u32,
    ram_mb: u32,
    license: &'static str,
    languages: &'static str,
    installed: bool,
    fit: Fit,
    fit_reason: String,
}

#[tauri::command]
pub fn list_models(state: State<AppState>) -> Vec<ModelEntry> {
    system::fits(&state.system)
        .into_iter()
        .map(|(m, fit, fit_reason)| ModelEntry {
            id: m.id,
            name: m.name,
            role: m.role,
            description: m.description,
            download_bytes: m.download_bytes(),
            vram_mb: m.vram_mb,
            ram_mb: m.ram_mb,
            license: m.license,
            languages: m.languages,
            installed: m.installed(),
            fit,
            fit_reason,
        })
        .collect()
}

#[derive(Clone, Serialize)]
struct DownloadProgress<'a> {
    id: &'a str,
    downloaded: u64,
    total: u64,
}

#[derive(Clone, Serialize)]
struct DownloadDone {
    id: String,
    error: Option<String>,
}

#[tauri::command]
pub async fn download_model(app: AppHandle, state: State<'_, AppState>, id: String) -> CmdResult<()> {
    let model = models::get(&id).ok_or("unknown model")?;
    let cancel = Arc::new(AtomicBool::new(false));
    state.downloads.lock().unwrap().insert(id.clone(), cancel.clone());
    let app2 = app.clone();
    let result = blocking(move || {
        let mut last = Instant::now();
        model.download(&cancel, &mut |downloaded, total| {
            if last.elapsed().as_millis() >= 150 || downloaded == total {
                last = Instant::now();
                app2.emit("model-download-progress", DownloadProgress { id: model.id, downloaded, total }).ok();
            }
        })
    })
    .await;
    state.downloads.lock().unwrap().remove(&id);
    app.emit("model-download-done", DownloadDone { id, error: result.as_ref().err().cloned() }).ok();
    result
}

#[tauri::command]
pub fn cancel_download(state: State<AppState>, id: String) {
    if let Some(flag) = state.downloads.lock().unwrap().get(&id) {
        flag.store(true, Ordering::Relaxed);
    }
}

#[tauri::command]
pub fn delete_model(id: String) -> CmdResult<()> {
    models::get(&id).ok_or("unknown model")?.delete().map_err(err)
}

#[derive(Serialize)]
#[serde(rename_all = "camelCase")]
pub struct AudioInfo {
    path: String,
    duration: f64,
    playback_path: String,
    peaks: Vec<f32>,
    peaks_per_second: u32,
}

const PEAKS_PER_SECOND: u32 = 100;

fn peaks(audio: &Audio) -> Vec<f32> {
    let bucket = (audio.sample_rate / PEAKS_PER_SECOND).max(1) as usize;
    let n = audio.frames().div_ceil(bucket);
    let mut out: Vec<f32> = (0..n)
        .map(|b| {
            let range = b * bucket..((b + 1) * bucket).min(audio.frames());
            audio.channels.iter().flat_map(|c| c[range.clone()].iter()).fold(0f32, |m, v| m.max(v.abs()))
        })
        .collect();
    let max = out.iter().cloned().fold(1e-6, f32::max);
    out.iter_mut().for_each(|v| *v /= max);
    out
}

/// 16-bit PCM WAV: the one format every webview (including WebKitGTK) plays and seeks reliably.
fn write_wav(path: &Path, audio: &Audio) -> anyhow::Result<()> {
    let a = audio.to_stereo();
    let n = a.frames();
    let data_len = (n * 4) as u32;
    let mut f = std::io::BufWriter::new(std::fs::File::create(path)?);
    f.write_all(b"RIFF")?;
    f.write_all(&(36 + data_len).to_le_bytes())?;
    f.write_all(b"WAVEfmt ")?;
    f.write_all(&16u32.to_le_bytes())?;
    f.write_all(&1u16.to_le_bytes())?;
    f.write_all(&2u16.to_le_bytes())?;
    f.write_all(&a.sample_rate.to_le_bytes())?;
    f.write_all(&(a.sample_rate * 4).to_le_bytes())?;
    f.write_all(&4u16.to_le_bytes())?;
    f.write_all(&16u16.to_le_bytes())?;
    f.write_all(b"data")?;
    f.write_all(&data_len.to_le_bytes())?;
    for i in 0..n {
        for c in &a.channels {
            f.write_all(&((c[i].clamp(-1.0, 1.0) * 32767.0) as i16).to_le_bytes())?;
        }
    }
    f.flush()?;
    Ok(())
}

fn playback_cache_path(app: &AppHandle, source: &Path) -> anyhow::Result<PathBuf> {
    cache_path(app, source, "wav")
}

/// A per-source file in the playback cache, keyed by the source's path, size and mtime.
pub(crate) fn cache_path(app: &AppHandle, source: &Path, extension: &str) -> anyhow::Result<PathBuf> {
    use std::hash::{Hash, Hasher};
    let meta = std::fs::metadata(source)?;
    let mut h = std::collections::hash_map::DefaultHasher::new();
    source.hash(&mut h);
    meta.len().hash(&mut h);
    meta.modified().ok().hash(&mut h);
    let dir = app.path().app_cache_dir()?.join("playback");
    std::fs::create_dir_all(&dir)?;
    Ok(dir.join(format!("{:016x}.{extension}", h.finish())))
}

#[tauri::command]
pub async fn load_audio(app: AppHandle, path: String) -> CmdResult<AudioInfo> {
    let source = PathBuf::from(&path);
    let wav_path = playback_cache_path(&app, &source).map_err(err)?;
    let app2 = app.clone();
    blocking(move || {
        let state = app2.state::<AppState>();
        let mut pipeline = state.pipeline.lock().unwrap();
        let audio = pipeline.decode(&source)?;
        if !wav_path.exists() {
            let tmp = wav_path.with_extension("tmp");
            write_wav(&tmp, audio)?;
            std::fs::rename(&tmp, &wav_path)?;
        }
        Ok(AudioInfo {
            path,
            duration: audio.duration(),
            playback_path: wav_path.to_string_lossy().into_owned(),
            peaks: peaks(audio),
            peaks_per_second: PEAKS_PER_SECOND,
        })
    })
    .await
}

#[derive(Serialize)]
#[serde(rename_all = "camelCase")]
pub struct SpectrogramInfo {
    /// Raw cells, frame-major, one byte each; pass through `convertFileSrc`.
    data_path: String,
    frames_per_second: u32,
    bins: usize,
    min_hz: f32,
    max_hz: f32,
}

#[tauri::command]
pub async fn load_spectrogram(app: AppHandle, path: String) -> CmdResult<SpectrogramInfo> {
    let source = PathBuf::from(&path);
    let data_path = cache_path(&app, &source, "spec").map_err(err)?;
    let app2 = app.clone();
    blocking(move || {
        use soloveyko_core::spectrogram::{self, BINS, FRAMES_PER_SECOND, MIN_HZ};
        let state = app2.state::<AppState>();
        let mut pipeline = state.pipeline.lock().unwrap();
        let audio = pipeline.decode(&source)?;
        let max_hz = spectrogram::MAX_HZ.min(audio.sample_rate as f32 / 2.0);
        if !data_path.exists() {
            let spec = spectrogram::spectrogram(&audio.to_mono(), audio.sample_rate);
            let tmp = data_path.with_extension("tmp");
            std::fs::write(&tmp, &spec.data)?;
            std::fs::rename(&tmp, &data_path)?;
        }
        Ok(SpectrogramInfo { data_path: data_path.to_string_lossy().into_owned(), frames_per_second: FRAMES_PER_SECOND, bins: BINS, min_hz: MIN_HZ, max_hz })
    })
    .await
}

#[derive(Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct AlignLine {
    id: String,
    words: Vec<String>,
    background: Vec<String>,
    #[serde(default)]
    background_first: bool,
}

#[derive(Deserialize, Clone, Copy)]
pub struct Range {
    from: f64,
    to: f64,
}

#[derive(Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct AlignRequest {
    audio: PathBuf,
    lines: Vec<AlignLine>,
    aligner_id: String,
    separator_id: Option<String>,
    range: Option<Range>,
}

#[derive(Serialize)]
pub struct AlignedLine {
    id: String,
    words: Vec<Option<WordTime>>,
    background: Vec<Option<WordTime>>,
}

#[derive(Clone, Serialize)]
struct AlignNotice {
    message: String,
}

#[derive(Clone, Serialize)]
struct AlignProgress {
    stage: Stage,
    progress: f32,
}

#[tauri::command]
pub async fn align(app: AppHandle, state: State<'_, AppState>, request: AlignRequest) -> CmdResult<Vec<AlignedLine>> {
    state.align_cancel.store(false, Ordering::Relaxed);
    let cancel = state.align_cancel.clone();
    let app2 = app.clone();
    blocking(move || {
        let state = app2.state::<AppState>();
        let mut pipeline = state.pipeline.lock().unwrap();
        let req = Request {
            audio: request.audio,
            aligner: request.aligner_id,
            separator: request.separator_id,
        };
        let emit = |stage, progress| {
            app2.emit("align-progress", AlignProgress { stage, progress }).ok();
        };
        let result = pipeline.emissions(&req, &cancel, &mut |s, p| emit(s, p)).map(|_| ());
        for message in pipeline.take_notices() {
            app2.emit("align-notice", AlignNotice { message }).ok();
        }
        result?;
        emit(Stage::Aligning, 0.0);
        let em = pipeline.cached().expect("emissions just computed");
        let texts: Vec<LineText> =
            request.lines.iter().map(|l| LineText { words: l.words.clone(), background: l.background.clone(), background_first: l.background_first, ..Default::default() }).collect();
        let range = request.range.map(|r| (r.from, r.to));
        let times = sync::sync_lines(em, &|w| pipeline.tokenize(w), &texts, range, &mut |p| emit(Stage::Aligning, p))?;
        Ok(request
            .lines
            .into_iter()
            .zip(times)
            .map(|(line, t)| AlignedLine { id: line.id, words: t.words, background: t.background })
            .collect())
    })
    .await
}

#[tauri::command]
pub fn cancel_align(state: State<AppState>) {
    state.align_cancel.store(true, Ordering::Relaxed);
}

#[tauri::command]
pub fn take_launch_paths(state: State<AppState>) -> Vec<String> {
    std::mem::take(&mut *state.launch_paths.lock().unwrap())
}

#[tauri::command]
pub fn mcp_integrations() -> CmdResult<McpIntegrationsStatus> {
    integrations::status().map_err(|e| format!("{e:#}"))
}

#[tauri::command]
pub fn set_mcp_integration(client: McpClientId, enabled: bool) -> CmdResult<McpIntegrationsStatus> {
    integrations::set_enabled(client, enabled).map_err(|e| format!("{e:#}"))
}

#[tauri::command]
pub fn auto_enable_mcp() -> CmdResult<AutoEnableMcpResult> {
    integrations::auto_enable_detected().map_err(|e| format!("{e:#}"))
}
