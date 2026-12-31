//! Turns a link to a model (or a folder on disk) into a [`Manifest`]: which files it needs, what kind of
//! network it is and how to run it. Everything is read from headers and small files, so a model that can't
//! work is turned down before anything big is downloaded.

use std::collections::HashMap;
use std::io::{Cursor, Read, Seek, SeekFrom};
use std::path::{Path, PathBuf};
use std::sync::LazyLock;

use anyhow::{Context, Result, bail, ensure};
use md5::{Digest, Md5};
use regex::Regex;
use serde::Deserialize;
use sha2::Sha256;

use crate::aligner::{self, Ctc, Input};
use crate::custom::{self, File, Manifest, safe_name};
use crate::models::{self, CATALOG, Kind, Model};
use crate::native::{self, Config, Net};
use crate::onnx_header::{self, Header, Port};
use crate::separate::{Arch, Layout, MdxNet, Spectral, vocals_among};
use crate::transcribe::Dialect;
use crate::{fbank, gguf, safetensors, vocab};

/// Looks at the model `source` points to and lists it among the user's models, ready to download.
///
/// `source` is a Hugging Face model (`owner/name` or a link to it, one of its folders or files), a ModelScope
/// link, a direct link to an `.onnx` file, or a file or folder on this computer. Aligners and separators are ONNX
/// files or safetensors checkpoints, transcribers GGUF files.
pub fn add(source: &str) -> Result<&'static Model> {
    inspect(source)?.save()
}

pub fn inspect(source: &str) -> Result<Manifest> {
    let repo = Place::parse(source)?.open()?;
    let found = repo.examine()?;
    let known = |m: &&Model| m.files.iter().any(|f| f.sha256.is_some() && found.files.iter().any(|g| g.name == found.entry && g.sha256.as_deref() == f.sha256));
    if let Some(m) = CATALOG.iter().find(known) {
        bail!("it is already in the list as {}", m.name);
    }
    let mut id = slug(&match &repo.wanted {
        Some(w) if w.contains('.') && stem(w) != repo.title => format!("{} {}", repo.title, stem(w)),
        _ => repo.title.clone(),
    });
    // The same model added again keeps its place; another one of the same name gets its own.
    let free = |id: &str| custom::available(id, &repo.page);
    if !free(&id) {
        let base = id;
        id = (2..).map(|n| format!("{base}-{n}")).find(|id| free(id)).unwrap();
    }
    Ok(repo.manifest(id, found))
}

/// What the page the model `id` was added from has now. None for a file from a plain web address or from this
/// computer, which can't tell its version. `entry` is the address of the installed one's main file.
pub(crate) fn newest(id: &str, page: &str, entry: Option<&str>) -> Result<Option<Manifest>> {
    let place = Place::parse(page)?;
    if !matches!(place, Place::HuggingFace { .. } | Place::ModelScope { .. }) {
        return Ok(None);
    }
    let mut repo = place.open()?;
    // A page may offer several, and more may have come since. Another one is no newer version of this one.
    let single = entry.filter(|url| [".onnx", ".gguf"].iter().any(|e| url.ends_with(e)));
    if let Some(same) = single.and_then(|url| repo.files.iter().find(|f| path_on_page(&f.url) == path_on_page(url))) {
        repo.wanted = Some(same.path.clone());
    }
    let found = repo.examine()?;
    Ok(Some(repo.manifest(id.into(), found)))
}

#[derive(Debug, Clone, PartialEq)]
enum Place {
    HuggingFace { repo: String, revision: String, path: Option<String> },
    ModelScope { repo: String, revision: String, path: Option<String> },
    Web(String),
    Disk(PathBuf),
}

impl Place {
    fn parse(source: &str) -> Result<Place> {
        let source = source.trim();
        ensure!(!source.is_empty(), "paste a link to a model");
        ensure!(!source.starts_with("http://"), "only https links are safe to download models from");
        let Some(address) = source.strip_prefix("https://") else {
            let path = Path::new(source);
            if path.is_absolute() || path.exists() {
                return Ok(Place::Disk(std::path::absolute(path)?));
            }
            // Links are often pasted without their scheme.
            if source.starts_with("huggingface.co/") || source.starts_with("hf.co/") || source.starts_with("modelscope.cn/") {
                return Place::parse(&format!("https://{source}"));
            }
            let parts: Vec<&str> = source.split('/').collect();
            ensure!(parts.len() == 2 && parts.iter().all(|p| safe_name(p) && !p.contains(' ')), "'{source}' is neither a link, a Hugging Face model (owner/name) nor a file on this computer");
            return Ok(Place::HuggingFace { repo: source.into(), revision: "main".into(), path: None });
        };
        let address = address.split(['?', '#']).next().unwrap_or_default();
        let (host, path) = address.split_once('/').unwrap_or((address, ""));
        let parts: Vec<String> = path.split('/').filter(|p| !p.is_empty()).map(decode).collect();
        let rest = |from: usize| (parts.len() > from).then(|| parts[from..].join("/"));
        match host.trim_start_matches("www.") {
            "huggingface.co" | "hf.co" => {
                ensure!(parts.len() >= 2 && !["datasets", "spaces", "collections", "papers"].contains(&parts[0].as_str()), "that link isn't to a Hugging Face model");
                let inside = parts.get(2).is_some_and(|p| ["tree", "blob", "resolve", "raw"].contains(&p.as_str()));
                let revision = parts.get(3).filter(|_| inside).cloned().unwrap_or_else(|| "main".into());
                Ok(Place::HuggingFace { repo: parts[..2].join("/"), revision, path: rest(4).filter(|_| inside) })
            }
            "modelscope.cn" | "modelscope.ai" => {
                ensure!(parts.len() >= 3 && parts[0] == "models", "that link isn't to a ModelScope model");
                // models/owner/name/resolve/<revision>/<path> or models/owner/name/file/view/<revision>/<path>
                let at = match parts.get(3).map(String::as_str) {
                    Some("resolve") => Some(4),
                    Some("file") => Some(5),
                    _ => None,
                };
                let revision = at.and_then(|at| parts.get(at)).cloned().unwrap_or_else(|| "master".into());
                Ok(Place::ModelScope { repo: parts[1..3].join("/"), revision, path: at.and_then(|at| rest(at + 1)) })
            }
            _ if path.ends_with(".onnx") => Ok(Place::Web(if host == "github.com" { source.replacen("/blob/", "/raw/", 1) } else { source.into() })),
            _ => bail!("that site isn't supported. Use a Hugging Face or ModelScope link, or a direct link to an .onnx file"),
        }
    }

    fn open(self) -> Result<Repo> {
        match self {
            Place::HuggingFace { repo, revision, path } => hugging_face(&repo, &revision, path),
            Place::ModelScope { repo, revision, path } => model_scope(&repo, &revision, path),
            Place::Web(url) => {
                let size = Remote::size(&url)?;
                let name = decode(url.split(['?', '#']).next().unwrap_or_default().rsplit('/').next().unwrap_or_default());
                Ok(Repo {
                    title: stem(&name).into(),
                    page: url.clone(),
                    license: "not stated".into(),
                    languages: "not stated".into(),
                    files: vec![Listed { path: name.clone(), size, sha256: None, url }],
                    wanted: Some(name),
                })
            }
            Place::Disk(path) => disk(&path),
        }
    }
}

#[derive(Debug, Clone)]
struct Listed {
    path: String,
    size: u64,
    sha256: Option<String>,
    url: String,
}

struct Repo {
    title: String,
    page: String,
    license: String,
    languages: String,
    files: Vec<Listed>,
    /// The folder or file in it the link pointed to.
    wanted: Option<String>,
}

fn hugging_face(repo: &str, revision: &str, path: Option<String>) -> Result<Repo> {
    #[derive(Deserialize)]
    struct Info {
        sha: String,
        #[serde(default, rename = "cardData")]
        card: Option<serde_json::Value>,
        siblings: Vec<Entry>,
    }
    #[derive(Deserialize)]
    struct Entry {
        rfilename: String,
        #[serde(default)]
        size: u64,
        lfs: Option<Lfs>,
    }
    #[derive(Deserialize)]
    struct Lfs {
        sha256: String,
    }
    let info = |revision: &str| -> Result<Info> { json(&format!("https://huggingface.co/api/models/{repo}/revision/{}?blobs=true", encode_revision(revision))) };
    let mut info_now = info(revision).with_context(|| format!("Hugging Face has no public model '{repo}'. If it is private or asks you to accept terms, set HF_TOKEN"))?;
    let runs = |i: &Info| i.siblings.iter().any(|f| [".onnx", ".safetensors", ".gguf"].iter().any(|e| f.rfilename.ends_with(e)));
    if !runs(&info_now)
        && let Some(converted) = converted(repo).and_then(|revision| info(&revision).ok()).filter(runs)
    {
        info_now = converted;
    }
    let info = info_now;
    let card = info.card.unwrap_or_default();
    let text = |key: &str| card[key].as_str().map(str::to_string);
    let languages = match &card["language"] {
        serde_json::Value::String(l) => l.clone(),
        serde_json::Value::Array(all) => {
            let all: Vec<&str> = all.iter().filter_map(|l| l.as_str()).collect();
            if all.len() > 8 { format!("{} and {} more", all[..6].join(", "), all.len() - 6) } else { all.join(", ") }
        }
        _ => "not stated".into(),
    };
    Ok(Repo {
        title: repo.rsplit('/').next().unwrap_or(repo).into(),
        page: format!("https://huggingface.co/{repo}{}", path.as_ref().map(|p| format!("/blob/{}/{p}", encode_revision(revision))).or_else(|| (revision != "main").then(|| format!("/tree/{}", encode_revision(revision)))).unwrap_or_default()),
        license: text("license_name").or_else(|| text("license")).unwrap_or_else(|| "not stated".into()),
        languages,
        // Pinned to the commit seen now, so the files can't change under a download.
        files: info
            .siblings
            .into_iter()
            .map(|e| Listed { url: format!("https://huggingface.co/{repo}/resolve/{}/{}", info.sha, encode(&e.rfilename)), path: e.rfilename, size: e.size, sha256: e.lfs.map(|l| l.sha256) })
            .collect(),
        wanted: path,
    })
}

/// Many older models only come as PyTorch files, but Hugging Face's own bot has converted them to safetensors
/// in a pull request that the owner never merged. This is that request's revision.
fn converted(repo: &str) -> Option<String> {
    const BOT: &str = "SFconvertbot";
    #[derive(Deserialize)]
    struct Page {
        discussions: Vec<Discussion>,
    }
    #[derive(Deserialize)]
    #[serde(rename_all = "camelCase")]
    struct Discussion {
        num: u32,
        is_pull_request: bool,
        author: Author,
    }
    #[derive(Deserialize)]
    struct Author {
        name: String,
    }
    let page: Page = json(&format!("https://huggingface.co/api/models/{repo}/discussions?author={BOT}")).ok()?;
    let request = page.discussions.iter().find(|d| d.is_pull_request && d.author.name == BOT)?;
    Some(format!("refs/pr/{}", request.num))
}

fn model_scope(repo: &str, revision: &str, path: Option<String>) -> Result<Repo> {
    #[derive(Deserialize)]
    #[serde(rename_all = "PascalCase")]
    struct Reply {
        data: Data,
    }
    #[derive(Deserialize)]
    #[serde(rename_all = "PascalCase")]
    struct Data {
        files: Vec<Entry>,
    }
    #[derive(Deserialize)]
    #[serde(rename_all = "PascalCase")]
    struct Entry {
        path: String,
        r#type: String,
        size: u64,
        sha256: String,
    }
    let list = format!("https://modelscope.cn/api/v1/models/{repo}/repo/files?Revision={}&Recursive=true", encode(revision));
    let reply: Reply = json(&list).with_context(|| format!("ModelScope has no public model '{repo}'"))?;
    Ok(Repo {
        title: repo.rsplit('/').next().unwrap_or(repo).into(),
        page: format!("https://modelscope.cn/models/{repo}{}", path.as_ref().map(|p| format!("/file/view/{}/{p}", encode_revision(revision))).or_else(|| (revision != "master").then(|| format!("/resolve/{}", encode_revision(revision)))).unwrap_or_default()),
        license: "see its page".into(),
        languages: "see its page".into(),
        files: reply
            .data
            .files
            .into_iter()
            .filter(|e| e.r#type == "blob")
            .map(|e| Listed {
                url: format!("https://modelscope.cn/models/{repo}/resolve/{}/{}", encode_revision(revision), encode(&e.path)),
                path: e.path,
                size: e.size,
                sha256: Some(e.sha256).filter(|s| s.len() == 64),
            })
            .collect(),
        wanted: path,
    })
}

fn disk(path: &Path) -> Result<Repo> {
    let (dir, wanted) = if path.is_dir() { (path, None) } else { (path.parent().context("no folder")?, path.file_name().map(|n| n.to_string_lossy().into_owned())) };
    let own = models::models_dir().canonicalize();
    ensure!(!own.is_ok_and(|own| dir.canonicalize().is_ok_and(|d| d.starts_with(own))), "that folder is the app's own, and removing the model would delete it. Move it somewhere else first");
    let mut files = Vec::new();
    for entry in std::fs::read_dir(dir).with_context(|| format!("can't open {}", path.display()))? {
        let entry = entry?;
        // A link that leads nowhere says nothing about the files the model needs.
        if let Ok(meta) = std::fs::metadata(entry.path())
            && meta.is_file()
        {
            files.push(Listed { path: entry.file_name().to_string_lossy().into_owned(), size: meta.len(), sha256: None, url: format!("{DISK}{}", entry.path().display()) });
        }
    }
    let title = wanted.as_deref().map(stem).filter(|s| *s != "model").map(str::to_string);
    Ok(Repo {
        title: title.or_else(|| Some(dir.file_name()?.to_string_lossy().into_owned())).unwrap_or_else(|| "model".into()),
        page: path.display().to_string(),
        license: "not stated".into(),
        languages: "not stated".into(),
        files,
        wanted,
    })
}

struct Found {
    kind: Kind,
    /// What its maker calls this version.
    version: Option<String>,
    files: Vec<File>,
    entry: String,
    what: &'static str,
    /// Size of the weights as 32-bit floats.
    weights: u64,
}

impl Repo {
    fn manifest(&self, id: String, found: Found) -> Manifest {
        let needs = Needs::guess(found.kind, found.weights);
        Manifest {
            id,
            name: found.version.map_or(self.title.clone(), |v| format!("{} {v}", self.title)),
            description: format!("Added from {}. {}", self.page.trim_start_matches("https://"), found.what),
            source: self.page.clone(),
            kind: found.kind,
            files: found.files,
            entry: found.entry,
            license: self.license.clone(),
            languages: match found.kind {
                Kind::Aligner(_) | Kind::Transcriber(_) => self.languages.clone(),
                Kind::Separator(_) | Kind::Voice => "any".into(),
            },
            vram_mb: needs.vram_mb,
            ram_mb: needs.ram_mb,
            cpu_secs_per_min: needs.cpu_secs_per_min,
            app: None,
        }
    }

    fn examine(&self) -> Result<Found> {
        let wanted_file = self.wanted.as_ref().and_then(|w| self.files.iter().find(|f| f.path == *w));
        if let Some(file) = wanted_file {
            return match file.path.rsplit('.').next() {
                Some("onnx") => self.onnx(file),
                Some("safetensors") => self.checkpoint(folder(&file.path), Some(file)),
                Some("gguf") => self.transcriber(folder(&file.path), Some(file)),
                _ => bail!("{} isn't a model file. Link to an .onnx, .safetensors or .gguf file, or to the whole model", file.path),
            };
        }
        let dir = self.wanted.as_deref().unwrap_or("");
        let inside = |f: &&Listed| dir.is_empty() || f.path.strip_prefix(dir).is_some_and(|rest| rest.starts_with('/'));
        let has_checkpoint = self.files.iter().any(|f| folder(&f.path) == dir && f.path.ends_with(".safetensors")) && self.near(dir, "config.json").is_some();
        let onnx: Vec<&Listed> = self.files.iter().filter(inside).filter(|f| f.path.ends_with(".onnx")).collect();
        if has_checkpoint {
            match self.checkpoint(dir, None) {
                Err(_) if !onnx.is_empty() => {}
                result => return result,
            }
        }
        // Whole numbers save memory but lose accuracy and rarely run on a GPU.
        let rank = |f: &Listed| {
            let name = f.path.to_ascii_lowercase();
            let has = |marks: &[&str]| marks.iter().any(|m| name.contains(m));
            if has(&["int8", "int4", "quant", "q4", "q8", "bnb"]) { 2 } else { usize::from(has(&["fp16", "bf16"])) }
        };
        let Some(best) = onnx.iter().map(|f| rank(f)).min() else {
            if self.files.iter().any(|f| folder(&f.path) == dir && f.path.ends_with(".gguf")) {
                return self.transcriber(dir, None);
            }
            if self.files.iter().filter(inside).any(|f| [".bin", ".pt", ".pth", ".ckpt", ".nemo"].iter().any(|e| f.path.ends_with(e))) {
                bail!("this model only comes as PyTorch files (.bin, .pt, .ckpt), which can't be run. Look for an ONNX or safetensors version of it");
            }
            bail!("there is no .onnx, .safetensors or .gguf model here");
        };
        let best: Vec<&Listed> = onnx.into_iter().filter(|f| rank(f) == best).collect();
        if best.len() > 1 {
            let names: Vec<&str> = best.iter().take(8).map(|f| f.path.as_str()).collect();
            bail!("there are {} models here. Link to the file you want: {}{}", best.len(), names.join(", "), if best.len() > 8 { "…" } else { "" });
        }
        self.onnx(best[0])
    }

    /// The file called `name` in `dir` or the nearest folder above it.
    fn near(&self, dir: &str, name: &str) -> Option<&Listed> {
        let mut dir = dir;
        loop {
            let path = if dir.is_empty() { name.to_string() } else { format!("{dir}/{name}") };
            if let Some(f) = self.files.iter().find(|f| f.path == path) {
                return Some(f);
            }
            if dir.is_empty() {
                return None;
            }
            dir = folder(dir);
        }
    }

    /// The model's vocabulary, checked to be one lyrics can be spelled with.
    fn vocabulary(&self, dir: &str) -> Result<(File, Vec<String>)> {
        let listed = vocab::FILES.iter().find_map(|f| self.near(dir, f)).context("the model comes without a list of its characters (vocab.json, tokenizer.model or tokens.txt)")?;
        if let Some(f) = self.near(dir, "tokenizer_config.json")
            && String::from_utf8_lossy(&f.fetch()?).contains("Phoneme")
        {
            bail!("the model writes phonemes, not letters, so lyrics can't be matched to it");
        }
        let (file, bytes) = listed.small_file()?;
        let pieces = vocab::parse(&file.name, &bytes)?;
        vocab::check(&pieces)?;
        Ok((file, pieces))
    }

    /// Whether the model wants its audio at zero mean and unit variance. Nearly all do.
    fn normalizes(&self, dir: &str) -> Result<bool> {
        #[derive(Deserialize)]
        struct Preprocessor {
            #[serde(default = "yes")]
            do_normalize: bool,
        }
        fn yes() -> bool {
            true
        }
        let Some(f) = self.near(dir, "preprocessor_config.json") else { return Ok(true) };
        Ok(serde_json::from_slice::<Preprocessor>(&f.fetch()?).map_or(true, |p| p.do_normalize))
    }

    /// A Hugging Face checkpoint, whose network we write ourselves.
    fn checkpoint(&self, dir: &str, only: Option<&Listed>) -> Result<Found> {
        let (config_file, config) = self.near(dir, "config.json").context("the model comes without a config.json")?.small_file()?;
        let config = Config::parse(std::str::from_utf8(&config)?)?;
        let net = config.net()?;
        let mut weights: Vec<&Listed> = match only.or_else(|| self.files.iter().find(|f| folder(&f.path) == dir && file_name(&f.path) == "model.safetensors")) {
            Some(f) => vec![f],
            // Big ones are split into model-00001-of-00004.safetensors and so on.
            None => self.files.iter().filter(|f| folder(&f.path) == dir && file_name(&f.path).starts_with("model-") && f.path.ends_with(".safetensors")).collect(),
        };
        let entry = file_name(&weights.first().context("the model's weights are missing")?.path).to_string();
        if net == Net::Wav2Vec2Bert {
            weights.extend(self.files.iter().find(|f| folder(&f.path) == dir && file_name(&f.path) == native::ADLIBS_FILE));
        }
        let mut tensors = HashMap::new();
        for w in &weights {
            tensors.extend(safetensors::read(file_name(&w.path), &mut w.open()?)?);
        }
        let floats = tensors.values().map(|t| t.shape.iter().fold(4u64, |n, &d| n.saturating_mul(d as u64))).fold(0, u64::saturating_add);
        native::check(&config, tensors)?;
        let (vocab_file, pieces) = self.vocabulary(dir)?;
        ensure!(pieces.len() <= config.vocab_size, "the model scores {} characters but lists {}", config.vocab_size, pieces.len());
        let blank = config.pad_token_id.unwrap_or(0);
        ensure!((blank as usize) < config.vocab_size, "the model doesn't score its own blank character");
        let input = if net == Net::Wav2Vec2Bert { Input::Fbank } else { Input::Waveform { normalize: self.normalizes(dir)? } };
        let mut files: Vec<File> = weights.iter().map(|w| w.file()).collect::<Result<_>>()?;
        files.extend([config_file, vocab_file]);
        let kind = Kind::Aligner(Ctc { input, blank, holds: false, late: config.late()?, knows_music: false });
        let version = config.version().map(str::to_string);
        Ok(Found { kind, version, files, entry, what: "A speech recognition model that writes single characters.", weights: floats })
    }

    /// A model for llama.cpp that hears: one file that writes, and another ("mmproj") that listens.
    fn transcriber(&self, dir: &str, wanted: Option<&Listed>) -> Result<Found> {
        let (ears, writers): (Vec<&Listed>, Vec<&Listed>) =
            self.files.iter().filter(|f| folder(&f.path) == dir && f.path.ends_with(".gguf")).partition(|f| file_name(&f.path).to_ascii_lowercase().contains("mmproj"));
        // The same weights come in several sizes. 8 bits lose nothing that can be heard; below 4, words go missing.
        let best = |files: &[&Listed]| -> Option<usize> {
            const SIZES: [&str; 7] = ["q8_0", "q6_k", "q5_k_m", "q4_k_m", "q4_0", "-f16", "-bf16"];
            let rank = |f: &Listed| SIZES.iter().position(|s| f.path.to_ascii_lowercase().contains(s)).unwrap_or(SIZES.len());
            (0..files.len()).min_by_key(|&i| rank(files[i]))
        };
        let writer = match wanted {
            Some(f) if ears.iter().any(|e| e.path == f.path) => bail!("{} is only the part that listens. Link to the model itself", f.path),
            Some(f) => f,
            None => writers[best(&writers).context("there is no .gguf model here that writes")?],
        };
        ensure!(!file_name(&writer.path).contains("-of-0"), "the model is split over several files. Link to a smaller version in one file");
        let ear = ears[best(&ears).context("this model can only read text. One that hears comes with a file named mmproj")?];
        let about = gguf::read(&mut ear.open()?).with_context(|| format!("reading {}", ear.path))?;
        ensure!(about.get("clip.has_audio_encoder") == Some(&gguf::Value::Bool(true)), "this model sees pictures but can't hear");
        let text = |key: &str| match about.get(key) {
            Some(gguf::Value::Text(t)) => t.as_str(),
            _ => "",
        };
        let hears = [text("clip.projector_type"), text("clip.audio.projector_type")];
        let dialect = if hears.contains(&"cohere_asr_v2") {
            Dialect::CohereTranscribe
        } else if hears.contains(&"qwen3a") && text("general.name").to_ascii_lowercase().contains("asr") {
            Dialect::Qwen3Asr
        } else {
            Dialect::Other
        };
        let files = vec![writer.file()?, ear.file()?];
        ensure!(files[0].name != files[1].name, "both of the model's files have the same name");
        let weights = files.iter().map(|f| f.size).sum();
        Ok(Found { kind: Kind::Transcriber(dialect), version: None, entry: files[0].name.clone(), files, what: "Writes down what is sung.", weights })
    }

    fn onnx(&self, model: &Listed) -> Result<Found> {
        let dir = folder(&model.path);
        // Weights outside the model are listed among the ones inside it, so then it has to be read through. A
        // model that small may well keep them outside.
        const SMALL: u64 = 16 << 20;
        let whole = self.files.iter().any(|f| f.path != model.path && f.path.starts_with(&model.path));
        let header = if model.size <= SMALL {
            onnx_header::read(&mut Cursor::new(model.fetch()?))
        } else {
            let mut file = model.open()?;
            let ends = if whole { None } else { onnx_header::read_ends(&mut file)? };
            ends.map_or_else(|| onnx_header::read(&mut file), Ok)
        }
        .with_context(|| format!("reading {}", model.path))?;
        ensure!(header.inputs[0].floats && header.outputs[0].floats, "the model works on 16-bit or whole numbers. Look for a version that takes 32-bit floats");
        let mut files = vec![model.file()?];
        for name in &header.weight_files {
            ensure!(safe_name(name), "the model keeps its weights outside its folder");
            let path = if dir.is_empty() { name.clone() } else { format!("{dir}/{name}") };
            files.push(self.files.iter().find(|f| f.path == path).with_context(|| format!("the model's weights ({name}) are missing"))?.file()?);
        }
        let bytes: u64 = files.iter().map(|f| f.size).sum();
        let weights = if model.path.contains("fp16") { bytes * 2 } else { bytes };
        let entry = file_name(&model.path).to_string();
        let spectrum = header.inputs[0].dims.iter().copied().collect::<Option<Vec<_>>>().is_some_and(|d| Layout::of(&d).is_some());
        let (kind, what) = match header.inputs[0].dims.len() {
            2 if !spectrum => (self.onnx_aligner(dir, &header, &mut files)?, "A speech recognition model that writes single characters."),
            3 if !spectrum && header.inputs[0].dims[2] == Some(fbank::MELS * fbank::STRIDE) => (self.onnx_aligner(dir, &header, &mut files)?, "A speech recognition model that writes single characters."),
            _ => (Kind::Separator(self.onnx_separator(model, dir, &header)?), "Separates the vocals from the song."),
        };
        Ok(Found { kind, version: None, files, entry, what, weights })
    }

    fn onnx_aligner(&self, dir: &str, header: &Header, files: &mut Vec<File>) -> Result<Kind> {
        let audio = &header.inputs[0];
        let extra = header.inputs[1..].iter().find(|p| !p.name.contains("mask"));
        ensure!(extra.is_none() && header.inputs.len() <= 2, "the model wants more than audio ({}), so it can't be used as an aligner", names(&header.inputs));
        let fbank = audio.dims.len() == 3;
        let steps = if fbank { fbank::frames(aligner::INPUT) } else { aligner::INPUT };
        ensure!(audio.dims[1].is_none_or(|d| d == steps), "the model only takes audio of one fixed length");
        let scores = &header.outputs[0].dims;
        ensure!(scores.len() == 3, "the model doesn't return a score for every character in every frame, as aligners must");
        ensure!(scores[1].is_none_or(|n| aligner::FRAMES.contains(&n)), "the model doesn't write a character every 20 ms, as aligners must");
        let (file, pieces) = self.vocabulary(dir)?;
        ensure!(scores[2].is_none_or(|v| v >= pieces.len()), "the model scores {} characters but lists {}", scores[2].unwrap_or(0), pieces.len());
        files.push(file);
        #[derive(Deserialize)]
        struct ConfigFields {
            pad_token_id: Option<u32>,
            #[serde(default)]
            ctc_frames_late: usize,
        }
        let config = self.near(dir, "config.json").map(|f| f.fetch()).transpose()?;
        let parsed = config.and_then(|c| serde_json::from_slice::<ConfigFields>(&c).ok());
        let pad = parsed.as_ref().and_then(|c| c.pad_token_id);
        let late = parsed.map_or(0, |c| c.ctc_frames_late);
        ensure!(late <= 25, "the model can't be {late} frames late");
        let named = || ["<blank>", "<blk>", "<pad>", "[PAD]"].iter().find_map(|b| pieces.iter().position(|p| p == b)).map(|i| i as u32);
        // fairseq's lists start this way, and its models use the first entry as the blank.
        let fairseq = (pieces.first().is_some_and(|p| p == "<s>") && pieces.get(1).is_some_and(|p| p == "<pad>")).then_some(0);
        let blank = pad.or(fairseq).or_else(named).unwrap_or(0);
        ensure!((blank as usize) < scores[2].unwrap_or(pieces.len()), "the model doesn't score its own blank character");
        let input = if fbank { Input::Fbank } else { Input::Waveform { normalize: self.normalizes(dir)? } };
        Ok(Kind::Aligner(Ctc { input, blank, holds: false, late, knows_music: false }))
    }

    fn onnx_separator(&self, model: &Listed, dir: &str, header: &Header) -> Result<Arch> {
        let unknown = || {
            let shapes = |ports: &[Port]| ports.iter().map(|p| format!("{} {}", p.name, p.shape())).collect::<Vec<_>>().join(", ");
            format!("this is neither an aligner nor a vocal separator the app knows how to run (it takes {} and returns {})", shapes(&header.inputs), shapes(&header.outputs))
        };
        ensure!(header.inputs.len() == 1, unknown());
        let (input, output) = (&header.inputs[0].dims, &header.outputs[0]);
        // An open batch size is one song; other open sizes are only known for the length.
        let fixed = |dims: &[Option<usize>], length: usize| -> Vec<usize> {
            dims.iter().enumerate().map(|(i, d)| d.unwrap_or(if i == 0 { 1 } else { length })).collect()
        };
        if let [_, Some(2), length] = input[..] {
            let chunk = length.unwrap_or(DEFAULT_CHUNK);
            let sounds = match output.dims[..] {
                [_, Some(2), _] => 1,
                [_, Some(sounds), Some(2), _] => sounds,
                _ => bail!(unknown()),
            };
            ensure!(vocals_among(sounds).is_some(), "the model separates {sounds} sounds, and which one is the voice isn't known");
            ensure!((44_100..=60 * 44_100).contains(&chunk), "the model takes {chunk} samples at a time, which can't be right");
            return Ok(Arch::Waveform { chunk, sounds });
        }
        if let Some((layout, frames)) = Layout::of(&fixed(input, DEFAULT_FRAMES)) {
            let (out, out_frames) = Layout::of(&fixed(&output.dims, frames)).with_context(unknown)?;
            ensure!(frames == out_frames && LENGTHS.contains(&frames), unknown());
            // Exports call their output a mask, or name it after the spectrum it already is.
            let name = output.name.to_ascii_lowercase();
            let masks = !name.contains("masked") && (name.contains("mask") || !(name.contains("stft") || name.contains("spec")));
            return Ok(Arch::Spectral(Spectral { hop: self.hop(dir)?, frames, input: layout, output: out, masks }));
        }
        if let [_, Some(4), Some(dim_f), dim_t] = input[..] {
            return Ok(Arch::MdxNet(mdx(model, dim_f, dim_t)?));
        }
        bail!(unknown())
    }

    /// Samples between the frames of a RoFormer's spectra. The network's shape doesn't tell, but its settings
    /// or description nearly always do.
    fn hop(&self, dir: &str) -> Result<usize> {
        // The first is the network's own. Settings may list another hop, for its training's features.
        static HOP: LazyLock<[Regex; 2]> = LazyLock::new(|| {
            [r"(?i)stft_hop_length\W{1,6}([1-9]\d{2,3})\b", r"(?i)(?:\b|_)hop(?:[_ -]?(?:length|size))?[\W_]{1,6}([1-9]\d{2,3})\b"].map(|r| Regex::new(r).unwrap())
        });
        let mut described: Vec<&Listed> = ["config.json", "config.yaml", "README.md"].iter().filter_map(|f| self.near(dir, f)).collect();
        described.extend(self.files.iter().filter(|f| folder(&f.path) == dir && (f.path.ends_with(".yaml") || f.path.ends_with(".yml"))));
        for f in described {
            let text = f.fetch()?;
            let text = String::from_utf8_lossy(&text);
            if let Some(hop) = HOP.iter().find_map(|r| r.captures(&text)).and_then(|c| c[1].parse().ok()) {
                return Ok(hop);
            }
        }
        Ok(441)
    }
}

/// The chunk most RoFormers were trained on: 8 s at 44.1 kHz, as samples and as frames.
const DEFAULT_CHUNK: usize = 352_800;
const DEFAULT_FRAMES: usize = 801;
/// Frames a separator may plausibly take at a time.
const LENGTHS: std::ops::RangeInclusive<usize> = 16..=10_000;

/// MDX-Net models don't say how their spectra were made. Ultimate Vocal Remover keeps a list by checksum.
fn mdx(model: &Listed, dim_f: usize, dim_t: Option<usize>) -> Result<MdxNet> {
    #[derive(Deserialize)]
    struct Settings {
        compensate: Option<f32>,
        mdx_dim_t_set: Option<u32>,
        mdx_n_fft_scale_set: Option<usize>,
        primary_stem: Option<String>,
    }
    const LIST: &str = "https://raw.githubusercontent.com/TRvlvr/application_data/main/mdx_model_data/model_data_new.json";
    /// The checksum covers this much of the file's end.
    const TAIL: u64 = 10_000 * 1024;
    let mut file = model.open()?;
    file.seek(SeekFrom::Start(model.size.saturating_sub(TAIL)))?;
    let mut hash = Md5::new();
    std::io::copy(&mut file, &mut HashWriter(&mut hash))?;
    let key = hex(&hash.finalize());
    let mut list: HashMap<String, Settings> = json(LIST).context("reading Ultimate Vocal Remover's list of models")?;
    let known = list.remove(&key).context("this looks like an MDX-Net model, but it isn't in Ultimate Vocal Remover's list, so its settings are unknown")?;
    let predicts_music = match known.primary_stem.as_deref() {
        Some("Vocals") => false,
        Some("Instrumental") => true,
        other => bail!("the model separates '{}', not vocals", other.unwrap_or("something unknown")),
    };
    let dim_t = dim_t.or(known.mdx_dim_t_set.and_then(|e| 1usize.checked_shl(e))).context("the model's length is unknown")?;
    let n_fft = known.mdx_n_fft_scale_set.context("the model's settings are incomplete")?;
    ensure!(dim_f <= n_fft / 2 + 1 && LENGTHS.contains(&dim_t) && (dim_t - 1) * 1024 > n_fft, "the model's settings don't fit its size");
    Ok(MdxNet { n_fft, dim_f, dim_t, compensate_permille: (known.compensate.unwrap_or(1.0) * 1000.0).round() as u32, predicts_music })
}

struct HashWriter<'a>(&'a mut Md5);

impl std::io::Write for HashWriter<'_> {
    fn write(&mut self, buf: &[u8]) -> std::io::Result<usize> {
        self.0.update(buf);
        Ok(buf.len())
    }

    fn flush(&mut self) -> std::io::Result<()> {
        Ok(())
    }
}

/// What a model will probably take to run, from what similar built-in ones were measured to.
struct Needs {
    vram_mb: u32,
    ram_mb: u32,
    cpu_secs_per_min: u32,
}

impl Needs {
    fn guess(kind: Kind, weights: u64) -> Needs {
        let mb = (weights >> 20) as u32;
        match kind {
            Kind::Aligner(_) => Needs { vram_mb: mb + 1_400, ram_mb: mb * 3 / 2 + 1_400, cpu_secs_per_min: 4 + mb / 150 },
            Kind::Separator(Arch::MdxNet(_)) => Needs { vram_mb: 2_600, ram_mb: 2_500, cpu_secs_per_min: 25 },
            Kind::Transcriber(_) => Needs { vram_mb: mb + 1_300, ram_mb: mb + 1_300, cpu_secs_per_min: 4 + mb / 130 },
            Kind::Separator(_) => Needs { vram_mb: 8_000, ram_mb: 9_000, cpu_secs_per_min: 600 },
            Kind::Voice => Needs { vram_mb: 0, ram_mb: 250, cpu_secs_per_min: 2 },
        }
    }
}

impl Listed {
    fn open(&self) -> Result<Box<dyn Source>> {
        Ok(match self.url.strip_prefix(DISK) {
            Some(path) => Box::new(std::io::BufReader::new(std::fs::File::open(path)?)),
            None => Box::new(Remote { agent: models::agent(), url: self.url.clone(), size: self.size, pos: 0, buf: Vec::new(), buf_at: 0 }),
        })
    }

    /// The whole file, for settings and vocabularies.
    fn fetch(&self) -> Result<Vec<u8>> {
        ensure!(self.size <= 64 << 20, "{} is unexpectedly large", self.path);
        match self.url.strip_prefix(DISK) {
            Some(path) => Ok(std::fs::read(path)?),
            None => Ok(models::request(&models::agent(), &self.url).call().with_context(|| format!("downloading {}", self.path))?.body_mut().with_config().limit(64 << 20).read_to_vec()?),
        }
    }

    fn small_file(&self) -> Result<(File, Vec<u8>)> {
        let bytes = self.fetch()?;
        let file = File { size: bytes.len() as u64, sha256: Some(hex(&Sha256::digest(&bytes))), ..self.file()? };
        Ok((file, bytes))
    }

    /// Everything a model needs goes in one folder.
    fn file(&self) -> Result<File> {
        let name = file_name(&self.path);
        ensure!(safe_name(name) && name != custom::MANIFEST, "'{name}' can't be used as a file name");
        Ok(File { name: name.into(), url: self.url.clone(), size: self.size, sha256: self.sha256.clone() })
    }
}

/// Marks a file that is copied from this computer rather than downloaded.
pub const DISK: &str = "file://";

trait Source: Read + Seek {}
impl<T: Read + Seek> Source for T {}

/// A file on a server, fetched piece by piece as it is read.
struct Remote {
    agent: ureq::Agent,
    url: String,
    size: u64,
    pos: u64,
    buf: Vec<u8>,
    buf_at: u64,
}

impl Remote {
    const PIECE: u64 = 256 << 10;

    fn size(url: &str) -> Result<u64> {
        let reply = models::request(&models::agent(), url).header("Range", "bytes=0-0").call().with_context(|| format!("opening {url}"))?;
        let range = reply.headers().get("content-range").and_then(|r| r.to_str().ok()).and_then(|r| r.rsplit('/').next()?.parse().ok());
        range.context("the server doesn't support resumable downloads")
    }

    fn fill(&mut self) -> Result<()> {
        let end = (self.pos + Self::PIECE).min(self.size);
        let range = format!("bytes={}-{}", self.pos, end - 1);
        let mut reply = models::request(&self.agent, &self.url).header("Range", &range).call()?;
        ensure!(reply.status() == 206 || (self.pos == 0 && end == self.size), "the server doesn't support resumable downloads");
        self.buf = reply.body_mut().with_config().limit(Self::PIECE * 2).read_to_vec()?;
        self.buf_at = self.pos;
        ensure!(self.buf.len() as u64 == end - self.pos, "the server sent {} bytes instead of {}", self.buf.len(), end - self.pos);
        // Skip the redirect to the storage server from now on.
        self.url = ureq::ResponseExt::get_uri(&reply).to_string();
        Ok(())
    }
}

impl Read for Remote {
    fn read(&mut self, out: &mut [u8]) -> std::io::Result<usize> {
        if self.pos >= self.size || out.is_empty() {
            return Ok(0);
        }
        if !(self.buf_at..self.buf_at + self.buf.len() as u64).contains(&self.pos) {
            self.fill().map_err(std::io::Error::other)?;
        }
        let from = &self.buf[(self.pos - self.buf_at) as usize..];
        let n = from.len().min(out.len());
        out[..n].copy_from_slice(&from[..n]);
        self.pos += n as u64;
        Ok(n)
    }
}

impl Seek for Remote {
    fn seek(&mut self, to: SeekFrom) -> std::io::Result<u64> {
        let to = match to {
            SeekFrom::Start(p) => Some(p),
            SeekFrom::End(d) => self.size.checked_add_signed(d),
            SeekFrom::Current(d) => self.pos.checked_add_signed(d),
        };
        self.pos = to.ok_or_else(|| std::io::Error::other("seek out of range"))?;
        Ok(self.pos)
    }
}

fn json<T: serde::de::DeserializeOwned>(url: &str) -> Result<T> {
    let body = models::request(&models::agent(), url).call()?.body_mut().with_config().limit(64 << 20).read_to_vec()?;
    Ok(serde_json::from_slice(&body)?)
}

pub(crate) fn hex(bytes: &[u8]) -> String {
    bytes.iter().map(|b| format!("{b:02x}")).collect()
}

fn names(ports: &[Port]) -> String {
    ports.iter().map(|p| p.name.as_str()).collect::<Vec<_>>().join(", ")
}

fn folder(path: &str) -> &str {
    path.rsplit_once('/').map_or("", |(dir, _)| dir)
}

fn file_name(path: &str) -> &str {
    path.rsplit('/').next().unwrap_or(path)
}

fn stem(path: &str) -> &str {
    let name = file_name(path);
    name.rsplit_once('.').map_or(name, |(stem, _)| stem)
}

/// Where a file is on its page, whatever the version: what comes after `/resolve/<version>/`.
fn path_on_page(url: &str) -> Option<&str> {
    Some(url.split_once("/resolve/")?.1.split_once('/')?.1)
}

/// A version as one part of a link, since branches and pull requests can have slashes in their names.
fn encode_revision(revision: &str) -> String {
    encode(revision).replace('/', "%2F")
}

fn slug(name: &str) -> String {
    let words: Vec<String> = name.to_lowercase().split(|c: char| !c.is_ascii_alphanumeric()).filter(|w| !w.is_empty()).map(str::to_string).collect();
    if words.is_empty() { "model".into() } else { words.join("-") }
}

fn encode(path: &str) -> String {
    let keep = |b: u8| b.is_ascii_alphanumeric() || b"-._~/".contains(&b);
    path.bytes().map(|b| if keep(b) { (b as char).to_string() } else { format!("%{b:02X}") }).collect()
}

fn decode(part: &str) -> String {
    let b = part.as_bytes();
    let mut out = Vec::with_capacity(b.len());
    let mut i = 0;
    while i < b.len() {
        let code = (b[i] == b'%').then(|| part.get(i + 1..i + 3)).flatten().and_then(|h| u8::from_str_radix(h, 16).ok());
        out.push(code.unwrap_or(b[i]));
        i += if code.is_some() { 3 } else { 1 };
    }
    String::from_utf8_lossy(&out).into_owned()
}

#[cfg(test)]
mod tests {
    use super::*;

    fn hf(repo: &str, revision: &str, path: Option<&str>) -> Place {
        Place::HuggingFace { repo: repo.into(), revision: revision.into(), path: path.map(Into::into) }
    }

    #[test]
    fn understands_the_links_people_paste() {
        let parse = |s: &str| Place::parse(s).unwrap();
        assert_eq!(parse(" owner/some-model.v2 "), hf("owner/some-model.v2", "main", None));
        assert_eq!(parse("https://huggingface.co/owner/name"), hf("owner/name", "main", None));
        assert_eq!(parse("huggingface.co/owner/name/tree/main"), hf("owner/name", "main", None));
        assert_eq!(parse("https://hf.co/owner/name/blob/v1/onnx/my%20model.onnx?download=true"), hf("owner/name", "v1", Some("onnx/my model.onnx")));
        assert_eq!(parse("https://huggingface.co/owner/name/discussions/3"), hf("owner/name", "main", None));
        assert_eq!(
            parse("https://modelscope.cn/models/owner/name/resolve/master/a/b.onnx"),
            Place::ModelScope { repo: "owner/name".into(), revision: "master".into(), path: Some("a/b.onnx".into()) }
        );
        assert_eq!(parse("https://modelscope.cn/models/owner/name/files"), Place::ModelScope { repo: "owner/name".into(), revision: "master".into(), path: None });
        assert_eq!(parse("https://github.com/o/r/blob/main/m.onnx"), Place::Web("https://github.com/o/r/raw/main/m.onnx".into()));
        for bad in ["", "whisper", "http://example.com/m.onnx", "https://example.com/model", "https://huggingface.co/datasets/a/b", "../../etc/x/y", "a/.b"] {
            assert!(Place::parse(bad).is_err(), "{bad}");
        }
    }

    #[test]
    fn files_are_found_next_to_the_model_or_above_it() {
        let files = ["vocab.json", "onnx/model.onnx", "onnx/config.json", "config.json"];
        let files = files.map(|p| Listed { path: p.into(), size: 1, sha256: None, url: String::new() }).to_vec();
        let repo = Repo { title: String::new(), page: String::new(), license: String::new(), languages: String::new(), files, wanted: None };
        assert_eq!(repo.near("onnx", "vocab.json").unwrap().path, "vocab.json");
        assert_eq!(repo.near("onnx", "config.json").unwrap().path, "onnx/config.json");
        assert!(repo.near("onnx", "tokens.txt").is_none());
    }

    #[test]
    fn names_become_folder_names() {
        assert_eq!(slug("BS-Roformer SW (vocals).fp16"), "bs-roformer-sw-vocals-fp16");
        assert_eq!(slug("../"), "model");
    }

    /// A folder with an ONNX model of these shapes, and `files` next to it.
    fn model(name: &str, input: &[usize], output: &[usize], files: &[(&str, &str)]) -> PathBuf {
        let dir = std::env::temp_dir().join(format!("soloveyko-hub-{}", std::process::id())).join(name);
        std::fs::create_dir_all(&dir).unwrap();
        let mut g = crate::onnx_graph::Graph::new(HashMap::new());
        let y = g.op("Identity", &["x"], &[]);
        std::fs::write(dir.join("model.onnx"), g.finish(("x", input), &[(("masks", output), &y)])).unwrap();
        for (name, text) in files {
            std::fs::write(dir.join(name), text).unwrap();
        }
        dir
    }

    #[test]
    fn finds_the_hop_a_network_was_trained_with() {
        for (text, hop) in [
            ("audio:\n  hop_length: 512\nmodel:\n  stft_hop_length: 441", 441),
            ("stft_hop_length: 512", 512),
            ("mel_hop_size = 320", 320),
            ("a hip hop model from 2024", 441),
        ] {
            let dir = model("hop/net", &[4100, 1151], &[4100, 1, 1151], &[("config.yaml", text)]);
            let Kind::Separator(Arch::Spectral(net)) = inspect(dir.to_str().unwrap()).unwrap().kind else { panic!("not a separator") };
            assert_eq!(net.hop, hop, "{text}");
            std::fs::remove_dir_all(dir.parent().unwrap()).unwrap();
        }
    }

    #[test]
    fn works_out_what_a_model_on_disk_does() {
        let letters: Vec<String> = ["<s>", "<pad>"].map(String::from).into_iter().chain(('a'..='z').map(String::from)).collect();
        let vocab: HashMap<&str, usize> = letters.iter().enumerate().map(|(i, l)| (l.as_str(), i)).collect();
        let vocab = serde_json::to_string(&vocab).unwrap();
        let dir = model("kinds/speech", &[1, aligner::INPUT], &[1, 949, letters.len()], &[("vocab.json", &vocab)]);
        let found = inspect(dir.to_str().unwrap()).unwrap();
        assert_eq!((found.id.as_str(), found.entry.as_str(), found.files.len()), ("speech", "model.onnx", 2));
        assert_eq!(found.kind, Kind::Aligner(Ctc { input: Input::Waveform { normalize: true }, blank: 0, holds: false, late: 0, knows_music: false }));

        let dir = model("kinds/voice", &[4100, 1151], &[4100, 1, 1151], &[("README.md", "- STFT: n_fft 2048, hop 512")]);
        let Kind::Separator(Arch::Spectral(net)) = inspect(dir.join("model.onnx").to_str().unwrap()).unwrap().kind else { panic!("not a separator") };
        assert_eq!((net.hop, net.frames, net.masks), (512, 1151, true));

        let dir = model("kinds/short", &[1, 16_000], &[1, 49, letters.len()], &[("vocab.json", &vocab)]);
        assert!(inspect(dir.to_str().unwrap()).unwrap_err().to_string().contains("fixed length"));
        let dir = model("kinds/nameless", &[1, aligner::INPUT], &[1, 949, 30], &[]);
        assert!(inspect(dir.to_str().unwrap()).unwrap_err().to_string().contains("list of its characters"));
        let dir = model("kinds/coarse", &[1, aligner::INPUT], &[1, 475, letters.len()], &[("vocab.json", &vocab)]);
        assert!(inspect(dir.to_str().unwrap()).unwrap_err().to_string().contains("20 ms"));
        // The settings may name a blank the list of characters leaves out, and how late the model marks letters.
        let dir = model("kinds/silent", &[1, aligner::INPUT], &[1, 949, 32], &[("vocab.json", &vocab), ("config.json", r#"{"pad_token_id": 31, "ctc_frames_late": 2}"#)]);
        assert!(matches!(inspect(dir.to_str().unwrap()).unwrap().kind, Kind::Aligner(Ctc { blank: 31, late: 2, .. })));
        let dir = model("kinds/too-late", &[1, aligner::INPUT], &[1, 949, 32], &[("vocab.json", &vocab), ("config.json", r#"{"ctc_frames_late": 900}"#)]);
        assert!(inspect(dir.to_str().unwrap()).is_err());
        std::fs::remove_dir_all(dir.parent().unwrap()).unwrap();
    }

    #[test]
    fn a_second_ending_for_adlibs_comes_along() {
        let dir = std::env::temp_dir().join(format!("soloveyko-hub-adlibs-{}", std::process::id()));
        let letters: HashMap<String, usize> = std::iter::once("<pad>".to_string()).chain(('a'..='z').map(String::from)).zip(0..).collect();
        let ending = native::tests::tiny_model(&dir, letters.len());
        std::fs::write(dir.join("vocab.json"), serde_json::to_string(&letters).unwrap()).unwrap();
        let files = || inspect(dir.to_str().unwrap()).map(|m| (m.entry, m.files.into_iter().map(|f| f.name).collect::<Vec<_>>()));
        assert_eq!(files().unwrap().1, ["model.safetensors", "config.json", "vocab.json"]);
        native::tests::checkpoint(&dir.join(native::ADLIBS_FILE), &ending, 1);
        assert_eq!(files().unwrap(), ("model.safetensors".into(), ["model.safetensors", native::ADLIBS_FILE, "config.json", "vocab.json"].map(String::from).to_vec()));
        // Half of one would only fail once a song is synced.
        native::tests::checkpoint(&dir.join(native::ADLIBS_FILE), &ending[..ending.len() - 2], 1);
        assert!(files().is_err());
        std::fs::remove_dir_all(&dir).unwrap();
    }

    #[test]
    fn the_same_file_is_found_again_in_another_version() {
        assert_eq!(path_on_page("https://huggingface.co/owner/name/resolve/abc/onnx/model.onnx"), Some("onnx/model.onnx"));
        assert_eq!(path_on_page("https://modelscope.cn/models/owner/name/resolve/refs%2Fpr%2F1/m.gguf"), Some("m.gguf"));
        let revision = encode_revision("refs/pr/1");
        let place = Place::parse(&format!("https://huggingface.co/owner/name/tree/{revision}")).unwrap();
        assert_eq!(place, Place::HuggingFace { repo: "owner/name".into(), revision: "refs/pr/1".into(), path: None });
    }
}
