//! The desktop's own dialogs for picking files.

use std::path::PathBuf;

use rfd::AsyncFileDialog;
use soloveyko_core::batch::{AUDIO_EXTENSIONS, LYRICS_EXTENSIONS};

#[derive(Clone, Copy)]
pub enum Kind {
    Audio,
    Lyrics,
    Ttml,
    Model,
}

fn dialog(kind: Kind) -> AsyncFileDialog {
    let (name, extensions) = match kind {
        Kind::Audio => ("Audio", AUDIO_EXTENSIONS),
        Kind::Lyrics => ("Lyrics", LYRICS_EXTENSIONS),
        Kind::Ttml => ("TTML", &["ttml", "xml"][..]),
        Kind::Model => ("Models", &["onnx", "safetensors", "gguf"][..]),
    };
    AsyncFileDialog::new().add_filter(name, extensions)
}

pub async fn pick(kind: Kind) -> Option<PathBuf> {
    Some(dialog(kind).pick_file().await?.path().into())
}

/// Where to save a TTML file.
pub async fn pick_save(name: &str) -> Option<PathBuf> {
    let mut path: PathBuf = dialog(Kind::Ttml).set_file_name(name).save_file().await?.path().into();
    if path.extension().is_none() {
        path.set_extension("ttml");
    }
    Some(path)
}

/// Audio and lyrics files for a batch.
pub async fn pick_songs() -> Vec<PathBuf> {
    let extensions = [AUDIO_EXTENSIONS, LYRICS_EXTENSIONS].concat();
    let picked = AsyncFileDialog::new().add_filter("Audio and lyrics", &extensions).pick_files().await;
    picked.unwrap_or_default().iter().map(|f| f.path().into()).collect()
}

pub async fn pick_folder() -> Option<PathBuf> {
    Some(AsyncFileDialog::new().pick_folder().await?.path().into())
}
