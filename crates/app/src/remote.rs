//! Songs from links (see `soloveyko_core::remote`). Each download gets its own folder under the app cache
//! and stays there only while the app uses it: [`release`] deletes it once the editor or a batch moves on,
//! and anything left over is swept at startup and on exit.

use std::fs::File;
use std::path::{Path, PathBuf};
use std::sync::OnceLock;
use std::sync::atomic::{AtomicU64, Ordering};
use std::time::{SystemTime, UNIX_EPOCH};

use anyhow::{Context as _, Result};
use soloveyko_core::remote::{self, Link, Track, Video};

use crate::backend::{Cancel, cache_dir};

const LOCK: &str = ".lock";

/// This window's downloads folder. Several app windows can run at once, so each keeps its downloads in its
/// own folder and holds a lock on it until it exits; cleanup only touches folders nobody holds.
struct Downloads {
    dir: PathBuf,
    next: AtomicU64,
    _lock: File,
}

static DOWNLOADS: OnceLock<Downloads> = OnceLock::new();

/// Deletes what crashed windows left behind, then claims a folder for this one.
pub fn open_downloads() -> Result<()> {
    let root = cache_dir().context("no cache folder")?.join("downloads");
    DOWNLOADS.set(Downloads::open(&root)?).ok();
    Ok(())
}

/// Deletes everything this window downloaded, at exit.
pub fn clear_downloads() {
    if let Some(downloads) = DOWNLOADS.get() {
        std::fs::remove_dir_all(&downloads.dir).ok();
    }
}

/// Deletes a downloaded song. Paths outside this window's downloads (the user's own files) are left alone,
/// so the UI can release whatever audio it moves away from.
pub fn release(path: &Path) {
    if let Some(downloads) = DOWNLOADS.get() {
        downloads.release(path);
    }
}

impl Downloads {
    fn open(root: &Path) -> Result<Downloads> {
        for entry in std::fs::read_dir(root).into_iter().flatten().flatten() {
            let held = File::open(entry.path().join(LOCK)).is_ok_and(|f| f.try_lock().is_err());
            if !held {
                std::fs::remove_dir_all(entry.path()).ok();
            }
        }
        let stamp = SystemTime::now().duration_since(UNIX_EPOCH).unwrap_or_default().as_millis();
        let dir = root.join(format!("{}-{stamp}", std::process::id()));
        std::fs::create_dir_all(&dir)?;
        let lock = File::create(dir.join(LOCK))?;
        lock.lock()?;
        Ok(Downloads { dir, next: AtomicU64::new(0), _lock: lock })
    }

    /// A fresh folder per download, so the pipeline's per-path caches never mistake one song for another.
    fn new_folder(&self) -> PathBuf {
        self.dir.join(self.next.fetch_add(1, Ordering::Relaxed).to_string())
    }

    fn release(&self, path: &Path) {
        if let Some(folder) = path.parent().filter(|f| f.parent() == Some(&self.dir)) {
            std::fs::remove_dir_all(folder).ok();
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum FetchStage {
    Finding,
    Downloading,
}

impl FetchStage {
    pub fn label(self) -> &'static str {
        match self {
            FetchStage::Finding => "Finding the song",
            FetchStage::Downloading => "Downloading",
        }
    }
}

/// A downloaded song. Pass its path to [`release`] when done with it.
#[derive(Debug, Clone)]
pub struct RemoteAudio {
    pub path: PathBuf,
    pub track: Track,
    /// The YouTube upload picked for a Spotify link; none for other links.
    pub matched: Option<Video>,
}

pub fn resolve(source: &str, cancel: &Cancel) -> Result<Track> {
    remote::resolve(&remote::parse_link(source)?, cancel.flag())
}

pub fn fetch(source: &str, cancel: &Cancel, progress: &mut dyn FnMut(FetchStage, f32)) -> Result<RemoteAudio> {
    let downloads = DOWNLOADS.get().context("the downloads folder couldn't be created")?;
    let link = remote::parse_link(source)?;
    progress(FetchStage::Finding, 0.0);
    let track = remote::resolve(&link, cancel.flag())?;
    let (url, matched) = match link {
        Link::Spotify(_) => {
            let video = remote::find_match(&track, cancel.flag())?;
            (video.url.clone(), Some(video))
        }
        Link::Url(url) => (url, None),
    };
    progress(FetchStage::Downloading, 0.0);
    let dir = downloads.new_folder();
    match remote::download(&url, &dir, &track.name, cancel.flag(), &mut |p| progress(FetchStage::Downloading, p)) {
        Ok(path) => Ok(RemoteAudio { path, track, matched }),
        Err(e) => {
            std::fs::remove_dir_all(&dir).ok();
            Err(e)
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn only_folders_nobody_holds_are_swept_and_only_downloads_are_released() {
        let root = std::env::temp_dir().join(format!("soloveyko-downloads-{}", std::process::id()));
        let crashed = root.join("1-1");
        std::fs::create_dir_all(crashed.join("0")).unwrap();
        let running = Downloads::open(&root).unwrap();
        assert!(!crashed.exists());
        std::thread::sleep(std::time::Duration::from_millis(2));
        let other = Downloads::open(&root).unwrap();
        assert!(running.dir.exists());

        let song = running.new_folder().join("song.opus");
        std::fs::create_dir_all(song.parent().unwrap()).unwrap();
        std::fs::write(&song, "").unwrap();
        let own = root.join("mine.mp3");
        std::fs::write(&own, "").unwrap();
        other.release(&song);
        running.release(&own);
        assert!(song.exists() && own.exists());
        running.release(&song);
        assert!(!song.parent().unwrap().exists());
        std::fs::remove_dir_all(&root).unwrap();
    }
}
