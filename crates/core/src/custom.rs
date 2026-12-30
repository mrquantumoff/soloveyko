//! Models the user added. Each is a folder in the models directory with a `model.json` that says where its
//! files come from and how to run it.

use std::fs;
use std::path::Path;
use std::sync::Mutex;

use anyhow::{Result, ensure};
use serde::{Deserialize, Serialize};

use crate::models::{CATALOG, Kind, Model, RemoteFile, models_dir};

pub const MANIFEST: &str = "model.json";

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct Manifest {
    pub id: String,
    pub name: String,
    pub description: String,
    /// The page or file it was added from.
    pub source: String,
    pub kind: Kind,
    pub files: Vec<File>,
    pub entry: String,
    pub license: String,
    pub languages: String,
    pub vram_mb: u32,
    pub ram_mb: u32,
    pub cpu_secs_per_min: u32,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct File {
    pub name: String,
    pub url: String,
    pub size: u64,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub sha256: Option<String>,
}

/// File names from a manifest or a server end up as paths, so they must stay inside the model's folder.
pub fn safe_name(name: &str) -> bool {
    !name.is_empty() && !name.starts_with('.') && !name.contains(['/', '\\', ':', '\0'])
}

impl Manifest {
    fn read(dir: &Path) -> Result<Self> {
        let manifest: Manifest = serde_json::from_slice(&fs::read(dir.join(MANIFEST))?)?;
        ensure!(dir.file_name().is_some_and(|n| n == manifest.id.as_str()), "the folder isn't named after the model");
        ensure!(manifest.files.iter().all(|f| safe_name(&f.name)) && safe_name(&manifest.entry), "a file name leaves the model's folder");
        ensure!(CATALOG.iter().all(|m| m.id != manifest.id), "'{}' is a built-in model", manifest.id);
        Ok(manifest)
    }

    /// Lists the model from now on. Its files are not downloaded yet, except ones it had before that didn't change.
    pub fn save(&self) -> Result<&'static Model> {
        let dir = models_dir().join(&self.id);
        fs::create_dir_all(&dir)?;
        if let Ok(old) = Manifest::read(&dir) {
            old.clear(&dir, &self.files)?;
        }
        let tmp = dir.join(format!("{MANIFEST}.tmp"));
        fs::write(&tmp, serde_json::to_string_pretty(self)?)?;
        fs::rename(&tmp, dir.join(MANIFEST))?;
        Ok(intern(Manifest::read(&dir)?))
    }

    /// Deletes what was downloaded for this version of the model and isn't the same in `new`.
    fn clear(&self, dir: &Path, new: &[File]) -> Result<()> {
        // Without a checksum there is no telling.
        let same = |old: &File| old.sha256.is_some() && new.iter().any(|f| (&f.name, f.size, &f.sha256) == (&old.name, old.size, &old.sha256));
        let mut stale: Vec<String> = self.files.iter().filter(|f| !same(f)).flat_map(|f| ["", ".part", ".part.chunks"].map(|end| format!("{}{end}", f.name))).collect();
        if !stale.is_empty() {
            stale.push(Path::new(&self.entry).with_extension("inline.onnx").to_string_lossy().into_owned());
        }
        for name in stale {
            match fs::remove_file(dir.join(name)) {
                Err(e) if e.kind() != std::io::ErrorKind::NotFound => return Err(e.into()),
                _ => {}
            }
        }
        Ok(())
    }

    fn leak(&self) -> &'static Model {
        let text = |s: &str| -> &'static str { s.to_string().leak() };
        let files: Vec<RemoteFile> = self
            .files
            .iter()
            .map(|f| RemoteFile { name: text(&f.name), url: text(&f.url), size: f.size, sha256: f.sha256.as_deref().map(text) })
            .collect();
        Box::leak(Box::new(Model {
            id: text(&self.id),
            name: text(&self.name),
            role: self.kind.role(),
            kind: self.kind,
            description: text(&self.description),
            files: files.leak(),
            vram_mb: self.vram_mb,
            ram_mb: self.ram_mb,
            cpu_secs_per_min: self.cpu_secs_per_min,
            license: text(&self.license),
            languages: text(&self.languages),
            entry: text(&self.entry),
            source: Some(text(&self.source)),
        }))
    }
}

/// Whether a model from `source` can have this id: it is free, or that model has it already.
pub fn available(id: &str, source: &str) -> bool {
    let dir = models_dir().join(id);
    CATALOG.iter().all(|m| m.id != id) && (!dir.exists() || Manifest::read(&dir).is_ok_and(|m| m.source == source))
}

/// Every version of every added model this process has seen. They are never freed, so the rest of the app
/// can hold any model as `&'static Model`; a person adds a handful at most.
static SEEN: Mutex<Vec<(Manifest, &'static Model)>> = Mutex::new(Vec::new());

fn intern(manifest: Manifest) -> &'static Model {
    let mut seen = SEEN.lock().unwrap();
    if let Some((_, model)) = seen.iter().find(|(m, _)| *m == manifest) {
        return model;
    }
    let model = manifest.leak();
    seen.push((manifest, model));
    model
}

/// The models added so far, by name. Read from disk each time, since another window or an agent may add some.
pub fn models() -> Vec<&'static Model> {
    let Ok(dirs) = fs::read_dir(models_dir()) else { return Vec::new() };
    let mut found: Vec<_> = dirs
        .flatten()
        // One added before its id became a built-in model's is that model now, and lends it its files.
        .filter(|d| d.path().join(MANIFEST).exists() && CATALOG.iter().all(|m| d.file_name() != m.id))
        .filter_map(|d| match Manifest::read(&d.path()) {
            Ok(m) => Some(intern(m)),
            Err(e) => {
                eprintln!("ignoring the model in {}: {e:#}", d.path().display());
                None
            }
        })
        .collect();
    found.sort_by_key(|m| m.name);
    found
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn adding_a_model_again_drops_only_the_files_that_changed() {
        let dir = std::env::temp_dir().join(format!("soloveyko-custom-{}", std::process::id()));
        fs::create_dir_all(&dir).unwrap();
        let file = |name: &str, sha: Option<&str>| File { name: name.into(), url: "https://example.com".into(), size: 1, sha256: sha.map(Into::into) };
        let old = Manifest {
            id: "m".into(),
            name: "M".into(),
            description: String::new(),
            source: "s".into(),
            kind: Kind::Aligner(crate::aligner::Ctc { input: crate::aligner::Input::Fbank, blank: 0, holds: false, late: 0, knows_music: false }),
            files: vec![file("model.onnx", Some("a")), file("vocab.json", Some("b")), file("weights", None)],
            entry: "model.onnx".into(),
            license: String::new(),
            languages: String::new(),
            vram_mb: 0,
            ram_mb: 0,
            cpu_secs_per_min: 0,
        };
        for name in ["model.onnx", "model.inline.onnx", "vocab.json", "vocab.json.part", "weights"] {
            fs::write(dir.join(name), "x").unwrap();
        }
        old.clear(&dir, &[file("model.onnx", Some("a")), file("vocab.json", Some("c")), file("weights", None)]).unwrap();
        let left: Vec<_> = fs::read_dir(&dir).unwrap().flatten().map(|d| d.file_name()).collect();
        assert_eq!(left, ["model.onnx"]);
        fs::remove_dir_all(&dir).unwrap();
    }
}
