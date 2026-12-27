//! Models the user added. Each is a folder in the models directory with a `model.json` that says where its
//! files come from and how to run it.

use std::fs;
use std::path::Path;
use std::sync::Mutex;

use anyhow::{Result, ensure};
use serde::{Deserialize, Serialize};

use crate::models::{CATALOG, Kind, Model, RemoteFile, Role, models_dir};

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

    /// Lists the model from now on. Its files are not downloaded yet.
    pub fn save(&self) -> Result<&'static Model> {
        let dir = models_dir().join(&self.id);
        fs::create_dir_all(&dir)?;
        let tmp = dir.join(format!("{MANIFEST}.tmp"));
        fs::write(&tmp, serde_json::to_string_pretty(self)?)?;
        fs::rename(&tmp, dir.join(MANIFEST))?;
        Ok(intern(Manifest::read(&dir)?))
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
            role: match self.kind {
                Kind::Aligner(_) => Role::Aligner,
                Kind::Separator(_) => Role::Separator,
            },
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
        .filter(|d| d.path().join(MANIFEST).exists())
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
