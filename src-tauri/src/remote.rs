//! Songs from links (see `soloveyko_core::remote`). Each download gets its own folder under the app cache and
//! stays there only while the app uses it: `release_audio` deletes it once the editor or a batch moves on, and
//! anything left over is swept at startup and on exit.

use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};
use std::time::{SystemTime, UNIX_EPOCH};

use serde::Serialize;
use soloveyko_core::remote::{self, Link, Track, Video};
use tauri::{AppHandle, Emitter, Manager, State};

use crate::AppState;
use crate::commands::{CmdResult, blocking, cache_path, err};

/// Files `commands` derives from an audio file and caches by its path.
const DERIVED: &[&str] = &["wav", "spec"];
const LOCK: &str = ".lock";

/// This window's downloads folder. Several app windows can run at once, so each keeps its downloads in its
/// own folder and holds a lock on it until it exits; cleanup only touches folders nobody holds.
pub struct Downloads {
    dir: PathBuf,
    _lock: std::fs::File,
}

impl Downloads {
    /// Deletes what crashed windows left behind, then claims a folder for this one.
    pub fn open(app: &AppHandle) -> anyhow::Result<Downloads> {
        let root = app.path().app_cache_dir()?.join("downloads");
        for entry in std::fs::read_dir(&root).into_iter().flatten().flatten() {
            let held = std::fs::File::open(entry.path().join(LOCK)).is_ok_and(|f| f.try_lock().is_err());
            if !held {
                remove_instance(app, &entry.path());
            }
        }
        let stamp = SystemTime::now().duration_since(UNIX_EPOCH).unwrap_or_default().as_millis();
        let dir = root.join(format!("{}-{stamp}", std::process::id()));
        std::fs::create_dir_all(&dir)?;
        let lock = std::fs::File::create(dir.join(LOCK))?;
        lock.lock()?;
        Ok(Downloads { dir, _lock: lock })
    }

    /// A fresh folder per download, so the pipeline's per-path caches never mistake one song for another.
    fn new_folder(&self) -> PathBuf {
        static COUNTER: AtomicU64 = AtomicU64::new(0);
        self.dir.join(COUNTER.fetch_add(1, Ordering::Relaxed).to_string())
    }

    /// Deletes everything this window downloaded, at exit.
    pub fn clear(&self, app: &AppHandle) {
        remove_instance(app, &self.dir);
    }
}

fn remove_instance(app: &AppHandle, dir: &Path) {
    for entry in std::fs::read_dir(dir).into_iter().flatten().flatten().filter(|e| e.path().is_dir()) {
        if let Err(e) = remove_download(app, &entry.path()) {
            eprintln!("couldn't delete the download {}: {e:#}", entry.path().display());
        }
    }
    std::fs::remove_dir_all(dir).ok();
}

#[derive(Clone, Serialize)]
#[serde(rename_all = "kebab-case")]
enum FetchStage {
    Finding,
    Downloading,
}

#[derive(Clone, Serialize)]
struct FetchProgress {
    stage: FetchStage,
    progress: f32,
}

#[derive(Serialize)]
#[serde(rename_all = "camelCase")]
pub struct RemoteAudio {
    /// The downloaded file; pass to `load_audio` and `align`, then to `release_audio`.
    path: String,
    track: Track,
    /// The YouTube upload picked for a Spotify link; null for other links.
    matched: Option<Video>,
}

fn parse(source: &str) -> CmdResult<Link> {
    remote::parse_link(source).map_err(err)
}

#[tauri::command]
pub async fn resolve_link(state: State<'_, AppState>, source: String) -> CmdResult<Track> {
    let link = parse(&source)?;
    state.fetch_cancel.store(false, Ordering::Relaxed);
    let cancel = state.fetch_cancel.clone();
    blocking(move || remote::resolve(&link, &cancel)).await
}

#[tauri::command]
pub async fn search_youtube(state: State<'_, AppState>, query: String) -> CmdResult<Vec<Video>> {
    state.fetch_cancel.store(false, Ordering::Relaxed);
    let cancel = state.fetch_cancel.clone();
    blocking(move || remote::search(&query, &cancel)).await
}

/// Downloads the song behind a link. Progress arrives as `fetch-progress` events.
#[tauri::command]
pub async fn fetch_audio(app: AppHandle, state: State<'_, AppState>, source: String) -> CmdResult<RemoteAudio> {
    let link = parse(&source)?;
    state.fetch_cancel.store(false, Ordering::Relaxed);
    let cancel = state.fetch_cancel.clone();
    let dir = app.state::<Downloads>().new_folder();
    let emit = move |stage, progress| {
        app.emit("fetch-progress", FetchProgress { stage, progress }).ok();
    };
    blocking(move || {
        emit(FetchStage::Finding, 0.0);
        let track = remote::resolve(&link, &cancel)?;
        let (url, matched) = match link {
            Link::Spotify(_) => {
                let m = remote::find_match(&track, &cancel)?;
                (m.url.clone(), Some(m))
            }
            Link::Url(url) => (url, None),
        };
        emit(FetchStage::Downloading, 0.0);
        let path = remote::download(&url, &dir, &track.name, &cancel, &mut |p| emit(FetchStage::Downloading, p));
        if path.is_err() {
            std::fs::remove_dir_all(&dir).ok();
        }
        Ok(RemoteAudio { path: path?.to_string_lossy().into_owned(), track, matched })
    })
    .await
}

#[tauri::command]
pub fn cancel_fetch(state: State<AppState>) {
    state.fetch_cancel.store(true, Ordering::Relaxed);
}

/// Deletes a downloaded song and the playback copy and spectrogram made from it. Paths outside this window's
/// downloads (the user's own files) are left alone, so the UI can release whatever audio it moves away from.
#[tauri::command]
pub fn release_audio(app: AppHandle, downloads: State<Downloads>, path: String) -> CmdResult<()> {
    let path = Path::new(&path);
    let Some(folder) = path.parent().filter(|f| f.parent() == Some(downloads.dir.as_path())) else { return Ok(()) };
    remove_download(&app, folder).map_err(err)
}

fn remove_download(app: &AppHandle, folder: &Path) -> anyhow::Result<()> {
    for entry in std::fs::read_dir(folder)?.flatten() {
        for ext in DERIVED {
            if let Ok(derived) = cache_path(app, &entry.path(), ext) {
                std::fs::remove_file(derived).ok();
            }
        }
    }
    match std::fs::remove_dir_all(folder) {
        Err(e) if e.kind() != std::io::ErrorKind::NotFound => Err(e.into()),
        _ => Ok(()),
    }
}
