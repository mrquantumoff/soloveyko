use std::collections::{BTreeSet, HashMap, HashSet};
use std::fs;
use std::path::{Path, PathBuf};
use std::sync::OnceLock;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};

use anyhow::{Context, Result, bail};
use icu_normalizer::DecomposingNormalizer;
use regex::Regex;
use serde::{Deserialize, Serialize};

use crate::lyrics::lrc::to_lrc;
use crate::lyrics::model::{LyricsDoc, LyricsFormat, SongInfo};
use crate::lyrics::ops::{self, ApplyAlignedReport};
use crate::lyrics::ttml::serialize_ttml;
use crate::lyrics::{self};
use crate::models::{self, Role};
use crate::pipeline::{Pipeline, Request, Stage, Stems};
use crate::system::SystemInfo;

pub const AUDIO_EXTENSIONS: &[&str] = &["mp3", "flac", "m4a", "ogg", "opus", "wav"];
pub const LYRICS_EXTENSIONS: &[&str] = &["txt", "lrc", "ttml", "xml"];
pub const DEFAULT_MAX_DEPTH: usize = 4;

const FUZZY_MIN: f64 = 0.5;
/// When one stem has several lyrics files, plain lyrics win over an earlier run's TTML.
const LYRICS_PRIORITY: &[&str] = &["txt", "lrc", "ttml", "xml"];

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum FileKind {
    Audio,
    Lyrics,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct BatchPair {
    pub audio: PathBuf,
    pub lyrics: Option<PathBuf>,
    pub guessed: bool,
    #[serde(flatten)]
    pub stems: Stems,
}

fn ext_of(path: &Path) -> String {
    path.extension()
        .and_then(|e| e.to_str())
        .map(str::to_ascii_lowercase)
        .unwrap_or_default()
}

pub fn base_name(path: &Path) -> String {
    path.file_name()
        .map(|n| n.to_string_lossy().into_owned())
        .unwrap_or_else(|| path.to_string_lossy().into_owned())
}

fn stem_of(path: &Path) -> String {
    let base = base_name(path);
    match base.rsplit_once('.') {
        Some((stem, _)) => stem.to_string(),
        None => base,
    }
}

pub fn kind_of(path: &Path) -> Option<FileKind> {
    let ext = ext_of(path);
    if AUDIO_EXTENSIONS.contains(&ext.as_str()) {
        Some(FileKind::Audio)
    } else if LYRICS_EXTENSIONS.contains(&ext.as_str()) {
        Some(FileKind::Lyrics)
    } else {
        None
    }
}

/// Name tokens that survive decoration: video ids, "(Official Video)", track numbers, accents and punctuation.
pub fn name_tokens(path: &Path) -> Vec<String> {
    static RE_MARK: OnceLock<Regex> = OnceLock::new();
    static RE_BRACKETS: OnceLock<Regex> = OnceLock::new();
    static RE_NOISE: OnceLock<Regex> = OnceLock::new();
    static RE_TRACK: OnceLock<Regex> = OnceLock::new();
    static RE_TOKEN: OnceLock<Regex> = OnceLock::new();

    let stem = stem_of(path);
    let nfkd = DecomposingNormalizer::new_nfkd().normalize(&stem);
    let no_marks = RE_MARK.get_or_init(|| Regex::new(r"\p{M}").unwrap()).replace_all(&nfkd, "");
    let lower = no_marks.to_lowercase().replace('ı', "i");
    let no_brackets = RE_BRACKETS.get_or_init(|| Regex::new(r"\[[^\]]*\]").unwrap()).replace_all(&lower, " ");
    let no_noise = RE_NOISE
        .get_or_init(|| {
            Regex::new(r"(?i)\((?:[^)]*\b(?:official|video|audio|lyrics?|visuali[sz]er|hd|hq|remaster(?:ed)?|explicit|clean)\b[^)]*)\)").unwrap()
        })
        .replace_all(&no_brackets, " ");
    let no_track = RE_TRACK
        .get_or_init(|| Regex::new(r"^\s*\d{1,3}(?:[\s._)-]+)").unwrap())
        .replace(&no_noise, "");

    RE_TOKEN
        .get_or_init(|| Regex::new(r"[\p{L}\p{N}]+").unwrap())
        .find_iter(&no_track)
        .map(|m| m.as_str().to_string())
        .collect()
}

fn similarity(a: &[String], b: &[String]) -> f64 {
    if a.is_empty() || b.is_empty() {
        return 0.0;
    }
    let set_a: HashSet<&str> = a.iter().map(String::as_str).collect();
    let set_b: HashSet<&str> = b.iter().map(String::as_str).collect();
    let shared = set_a.iter().filter(|t| set_b.contains(**t)).count();
    shared as f64 / (set_a.len() + set_b.len() - shared) as f64
}

fn priority(path: &Path) -> usize {
    let ext = ext_of(path);
    LYRICS_PRIORITY.iter().position(|&e| e == ext).unwrap_or(LYRICS_PRIORITY.len())
}

/// Pairs each audio file with at most one lyrics file, one to one: identical stems first, then identical
/// cleaned-up names, then the most similar names above a threshold (flagged as guesses).
pub fn match_files(audio: &[PathBuf], lyrics: &[PathBuf]) -> Vec<BatchPair> {
    let mut free: Vec<PathBuf> = lyrics.to_vec();
    free.sort_by_key(|p| priority(p));
    let mut result: HashMap<PathBuf, BatchPair> = HashMap::new();

    let take = |a: &PathBuf, l: &PathBuf, guessed: bool, free: &mut Vec<PathBuf>, result: &mut HashMap<PathBuf, BatchPair>| {
        result.insert(a.clone(), BatchPair { audio: a.clone(), lyrics: Some(l.clone()), guessed, stems: Stems::default() });
        if let Some(pos) = free.iter().position(|x| x == l) {
            free.remove(pos);
        }
    };

    for use_tokens in [false, true] {
        let key_of = |p: &Path| {
            if use_tokens { name_tokens(p).join(" ") } else { stem_of(p) }
        };
        for a in audio {
            if result.contains_key(a) {
                continue;
            }
            let k = key_of(a);
            if k.is_empty() {
                continue;
            }
            if let Some(l) = free.iter().find(|f| key_of(f) == k).cloned() {
                take(a, &l, false, &mut free, &mut result);
            }
        }
    }

    let mut candidates: Vec<(PathBuf, PathBuf, f64)> = Vec::new();
    for a in audio {
        if result.contains_key(a) {
            continue;
        }
        let ta = name_tokens(a);
        for l in &free {
            let score = similarity(&ta, &name_tokens(l));
            if score >= FUZZY_MIN {
                candidates.push((a.clone(), l.clone(), score));
            }
        }
    }
    candidates.sort_by(|x, y| y.2.total_cmp(&x.2).then_with(|| priority(&x.1).cmp(&priority(&y.1))));
    for (a, l, _) in candidates {
        if !result.contains_key(&a) && free.contains(&l) {
            take(&a, &l, true, &mut free, &mut result);
        }
    }

    audio
        .iter()
        .map(|a| {
            result
                .get(a)
                .cloned()
                .unwrap_or_else(|| BatchPair { audio: a.clone(), lyrics: None, guessed: false, stems: Stems::default() })
        })
        .collect()
}

#[derive(Clone, Copy)]
enum StemKind {
    Vocals,
    Adlibs,
}

/// The song a file named like "Song (Acapella).wav" or "Song - adlibs.flac" is a stem of, as name tokens.
fn stem_name(path: &Path) -> Option<(Vec<String>, StemKind)> {
    static RE: OnceLock<Regex> = OnceLock::new();
    let re = RE.get_or_init(|| {
        let vocals = r"(?:lead |main )?(?:acapp?ella|a capp?ella|vocals?)(?: only)?";
        let adlibs = r"ad[- ]?libs?|(?:backing|background) vocals?";
        Regex::new(&format!(r"(?i)^(?<song>.+?)[\s._(\[-]+(?:(?<adlibs>{adlibs})|(?<vocals>{vocals}))[)\]]?$")).unwrap()
    });
    let name = stem_of(path);
    let found = re.captures(&name)?;
    let kind = if found.name("adlibs").is_some() { StemKind::Adlibs } else { StemKind::Vocals };
    let song = name_tokens(Path::new(&format!("{}.audio", &found["song"])));
    (!song.is_empty()).then_some((song, kind))
}

/// Tells the songs in `audio` from the acapellas and adlib tracks that go with them, by name. A file with
/// lyrics of its own is always a song.
pub fn match_stems(audio: &[PathBuf], lyrics: &[PathBuf]) -> Vec<(PathBuf, Stems)> {
    let mut songs: Vec<(PathBuf, Stems)> = Vec::new();
    let mut stems = Vec::new();
    for path in audio {
        match stem_name(path).filter(|_| !lyrics.iter().any(|l| stem_of(l) == stem_of(path))) {
            Some((song, kind)) => stems.push((path, song, kind)),
            None => songs.push((path.clone(), Stems::default())),
        }
    }
    let names: Vec<_> = songs.iter().map(|(path, _)| name_tokens(path)).collect();
    for (path, name, kind) in stems {
        let named = || (0..names.len()).filter(|&i| names[i] == name);
        let beside = named().find(|&i| songs[i].0.parent() == path.parent());
        let slot = beside.or_else(|| named().next()).map(|i| match kind {
            StemKind::Vocals => &mut songs[i].1.vocals,
            StemKind::Adlibs => &mut songs[i].1.adlibs,
        });
        match slot {
            Some(slot @ None) => *slot = Some(path.clone()),
            _ => songs.push((path.clone(), Stems::default())),
        }
    }
    songs.sort_by_key(|(path, _)| audio.iter().position(|a| a == path));
    songs
}

/// Where a song's TTML goes: next to the audio, or into `out_dir`.
pub fn output_path(audio: &Path, out_dir: Option<&Path>) -> PathBuf {
    let dir = match out_dir {
        Some(d) => d,
        None => audio
            .parent()
            .filter(|p| !p.as_os_str().is_empty())
            .unwrap_or_else(|| Path::new(".")),
    };
    dir.join(format!("{}.ttml", stem_of(audio)))
}

#[derive(Debug, Clone, Default)]
pub struct ExpandedPaths {
    pub files: Vec<PathBuf>,
    pub failed: Vec<PathBuf>,
}

/// Replaces folders with the files inside them, up to `max_depth` levels deep, skipping hidden dotfiles.
pub fn expand_paths(paths: &[PathBuf], max_depth: usize) -> ExpandedPaths {
    let mut out = ExpandedPaths::default();
    fn walk(path: &Path, depth: usize, max_depth: usize, out: &mut ExpandedPaths) {
        let Ok(meta) = fs::metadata(path) else {
            out.failed.push(path.to_path_buf());
            return;
        };
        if !meta.is_dir() {
            out.files.push(path.to_path_buf());
            return;
        }
        if depth > max_depth {
            return;
        }
        let Ok(rd) = fs::read_dir(path) else {
            out.failed.push(path.to_path_buf());
            return;
        };
        let mut children: Vec<(String, PathBuf)> = rd
            .flatten()
            .filter_map(|e| {
                let name = e.file_name().to_string_lossy().into_owned();
                (!name.starts_with('.')).then(|| (name, e.path()))
            })
            .collect();
        children.sort_by(|a, b| a.0.cmp(&b.0));
        for (_, child) in children {
            walk(&child, depth + 1, max_depth, out);
        }
    }
    for p in paths {
        walk(p, 0, max_depth, &mut out);
    }
    out
}

#[derive(Debug, Clone, Serialize)]
#[serde(rename_all = "camelCase")]
pub struct DiscoveryResult {
    pub pairs: Vec<BatchPair>,
    pub unpaired_lyrics: Vec<PathBuf>,
    pub unmatched_audio: Vec<PathBuf>,
    pub failed_paths: Vec<PathBuf>,
}

pub fn discover_pairs(paths: &[PathBuf], max_depth: usize) -> DiscoveryResult {
    let expanded = expand_paths(paths, max_depth);
    let mut audio_set = BTreeSet::new();
    let mut lyrics_set = BTreeSet::new();
    for f in expanded.files {
        match kind_of(&f) {
            Some(FileKind::Audio) => {
                audio_set.insert(f);
            }
            Some(FileKind::Lyrics) => {
                lyrics_set.insert(f);
            }
            None => {}
        }
    }
    let mut audio: Vec<PathBuf> = audio_set.into_iter().collect();
    let mut lyrics: Vec<PathBuf> = lyrics_set.into_iter().collect();
    audio.sort_by(|a, b| base_name(a).cmp(&base_name(b)).then_with(|| a.cmp(b)));
    lyrics.sort_by(|a, b| base_name(a).cmp(&base_name(b)).then_with(|| a.cmp(b)));

    let (audio, stems): (Vec<_>, Vec<_>) = match_stems(&audio, &lyrics).into_iter().unzip();
    let mut pairs = match_files(&audio, &lyrics);
    pairs.iter_mut().zip(stems).for_each(|(pair, stems)| pair.stems = stems);
    let paired_lyrics: HashSet<&Path> = pairs.iter().filter_map(|p| p.lyrics.as_deref()).collect();
    let unpaired_lyrics = lyrics.into_iter().filter(|l| !paired_lyrics.contains(l.as_path())).collect();
    let unmatched_audio = pairs.iter().filter(|p| p.lyrics.is_none()).map(|p| p.audio.clone()).collect();

    DiscoveryResult {
        pairs,
        unpaired_lyrics,
        unmatched_audio,
        failed_paths: expanded.failed,
    }
}

/// Looks in the same directory as `audio` for a matching lyrics file.
pub fn find_adjacent_lyrics(audio: &Path) -> Option<PathBuf> {
    let dir = audio.parent().filter(|p| !p.as_os_str().is_empty()).unwrap_or_else(|| Path::new("."));
    let rd = fs::read_dir(dir).ok()?;
    let mut lyrics: Vec<PathBuf> = rd
        .flatten()
        .map(|e| e.path())
        .filter(|p| p.is_file() && kind_of(p) == Some(FileKind::Lyrics))
        .collect();
    lyrics.sort_by(|a, b| base_name(a).cmp(&base_name(b)).then_with(|| a.cmp(b)));
    match_files(&[audio.to_path_buf()], &lyrics).into_iter().next().and_then(|p| p.lyrics)
}

pub fn atomic_write_text(path: &Path, content: &str) -> Result<()> {
    static SEQ: AtomicU64 = AtomicU64::new(0);
    if let Some(parent) = path.parent().filter(|p| !p.as_os_str().is_empty()) {
        fs::create_dir_all(parent).with_context(|| format!("creating {}", parent.display()))?;
    }
    let name = path.file_name().map(|n| n.to_string_lossy().into_owned()).unwrap_or_else(|| "output".to_string());
    let n = SEQ.fetch_add(1, Ordering::Relaxed);
    let tmp = path.with_file_name(format!(".{name}.{}.{n}.tmp", std::process::id()));
    if let Err(e) = fs::write(&tmp, content.as_bytes()).with_context(|| format!("writing {}", tmp.display())) {
        let _ = fs::remove_file(&tmp);
        return Err(e);
    }
    if let Err(e) = fs::rename(&tmp, path).with_context(|| format!("renaming {} -> {}", tmp.display(), path.display())) {
        let _ = fs::remove_file(&tmp);
        return Err(e);
    }
    Ok(())
}

/// Resolves aligner and separator IDs from caller overrides or machine recommendations, verifying installation.
///
/// `separator` uses `None` for "default recommended separator", `Some(None)` for "no vocal separation",
/// and `Some(Some(id))` for an explicit separator model ID.
pub fn resolve_models(
    system: &SystemInfo,
    aligner: Option<&str>,
    separator: Option<Option<&str>>,
) -> Result<(Vec<String>, Option<String>)> {
    resolve_models_with(system, aligner, separator, true)
}

/// Resolves aligner and separator IDs from caller overrides or machine recommendations. `aligner` may name
/// several, separated by commas.
///
/// When `require_installed` is `false` (e.g. dry runs), model IDs and roles are still validated
/// without failing if weights have not been downloaded yet.
pub fn resolve_models_with(
    system: &SystemInfo,
    aligner: Option<&str>,
    separator: Option<Option<&str>>,
    require_installed: bool,
) -> Result<(Vec<String>, Option<String>)> {
    let chosen = match aligner {
        Some(ids) => ids,
        None => {
            let installed: Vec<_> = models::all().into_iter().filter(|m| m.role == Role::Aligner && m.installed()).map(|m| m.id).collect();
            system.default_aligner(&installed).context("no aligner recommended for this machine")?
        }
    };
    let mut aligners: Vec<String> = Vec::new();
    for id in chosen.split(',').map(str::trim).filter(|id| !id.is_empty()) {
        let model = models::get(id).with_context(|| format!("unknown aligner model '{id}'"))?;
        if model.role != Role::Aligner {
            bail!("'{}' is a {}, not an aligner", model.id, model.role.name());
        }
        if require_installed && !model.installed() {
            bail!("Aligner '{}' ({}) is not downloaded yet. Run `soloveyko models download {}` first.", model.name, model.id, model.id);
        }
        if !aligners.iter().any(|a| a == model.id) {
            aligners.push(model.id.to_string());
        }
    }
    if aligners.is_empty() {
        bail!("no aligner was named");
    }

    let separator_id = match separator {
        Some(None) => None,
        Some(Some(id)) => {
            let sep = models::get(id).with_context(|| format!("unknown separator model '{id}'"))?;
            if sep.role != Role::Separator {
                bail!("'{}' is a {}, not a separator", sep.id, sep.role.name());
            }
            if require_installed && !sep.installed() {
                bail!(
                    "Separator '{}' ({}) is not downloaded yet. Run `soloveyko models download {}` or choose no separation.",
                    sep.name,
                    sep.id,
                    sep.id
                );
            }
            Some(sep.id.to_string())
        }
        None => {
            let id = system.recommended(Role::Separator);
            if let Some(id) = id {
                let sep = models::get(id).context("recommended separator missing")?;
                if require_installed && !sep.installed() {
                    bail!(
                        "Recommended separator '{}' ({}) is not downloaded yet. Run `soloveyko models download {}` or pass `--separator none`.",
                        sep.name,
                        sep.id,
                        sep.id
                    );
                }
                Some(sep.id.to_string())
            } else {
                None
            }
        }
    };

    Ok((aligners, separator_id))
}

#[derive(Debug, Clone, Default, Deserialize, Serialize)]
#[serde(rename_all = "camelCase")]
pub struct SongInfoPatch {
    pub title: Option<String>,
    pub artists: Option<Vec<String>>,
    pub album: Option<String>,
    pub isrc: Option<String>,
    pub songwriters: Option<Vec<String>>,
}

impl SongInfoPatch {
    pub fn is_empty(&self) -> bool {
        self.title.is_none()
            && self.artists.is_none()
            && self.album.is_none()
            && self.isrc.is_none()
            && self.songwriters.is_none()
    }

    pub fn apply(&self, doc: &mut LyricsDoc) {
        if let Some(t) = &self.title {
            doc.info.title = t.clone();
        }
        if let Some(a) = &self.artists {
            doc.info.artists = a.clone();
        }
        if let Some(al) = &self.album {
            doc.info.album = al.clone();
        }
        if let Some(i) = &self.isrc {
            doc.info.isrc = i.clone();
        }
        if let Some(sw) = &self.songwriters {
            doc.songwriters = sw.clone();
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Serialize, Deserialize)]
#[serde(rename_all = "kebab-case")]
pub enum SyncOutputFormat {
    #[default]
    Ttml,
    Lrc,
    EnhancedLrc,
    Json,
}

#[derive(Debug, Clone)]
pub enum SyncSource {
    File(PathBuf),
    Inline { text: String, file_name: Option<String> },
}

#[derive(Debug, Clone)]
pub struct SyncOptions {
    pub format: SyncOutputFormat,
    pub language: String,
    /// The aligner to use, then any others to ask for a second opinion.
    pub aligners: Vec<String>,
    pub separator_id: Option<String>,
    pub stems: Stems,
    pub overwrite: bool,
    pub dry_run: bool,
    pub include_transcript: bool,
    pub include_words: bool,
    pub info_patch: Option<SongInfoPatch>,
}

#[derive(Debug, Clone)]
pub struct RealignOptions {
    pub line_ids: Vec<String>,
    pub language: String,
    /// The aligner to use, then any others to ask for a second opinion.
    pub aligners: Vec<String>,
    pub separator_id: Option<String>,
    pub stems: Stems,
    pub explicit_range: Option<(f64, f64)>,
    pub dry_run: bool,
}

#[derive(Debug, Clone, Serialize)]
#[serde(rename_all = "camelCase")]
pub struct SyncResult {
    pub audio: PathBuf,
    pub lyrics_source: Option<PathBuf>,
    pub input_format: LyricsFormat,
    pub output: Option<PathBuf>,
    pub format: SyncOutputFormat,
    pub skipped: bool,
    pub skip_reason: Option<String>,
    pub dry_run: bool,
    pub duration: Option<f64>,
    pub notices: Vec<String>,
    pub report: ApplyAlignedReport,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub transcript: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub rendered: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub doc: Option<LyricsDoc>,
}

pub fn render_doc(doc: &LyricsDoc, format: SyncOutputFormat) -> Result<String> {
    match format {
        SyncOutputFormat::Ttml => Ok(serialize_ttml(doc)),
        SyncOutputFormat::Lrc => Ok(to_lrc(doc, false)),
        SyncOutputFormat::EnhancedLrc => Ok(to_lrc(doc, true)),
        SyncOutputFormat::Json => Ok(serde_json::to_string_pretty(doc)?),
    }
}

pub fn sync_song(
    pipeline: &mut Pipeline,
    audio: &Path,
    lyrics_source: &SyncSource,
    output: Option<&Path>,
    opts: &SyncOptions,
    cancel: &AtomicBool,
    progress: &mut dyn FnMut(Stage, f32),
) -> Result<SyncResult> {
    let format = opts.format;
    for path in std::iter::once(audio).chain(opts.stems.paths()) {
        if !path.exists() {
            bail!("audio file does not exist: {}", path.display());
        }
    }
    let (raw_text, source_path, file_name) = match lyrics_source {
        SyncSource::File(p) => {
            let txt = fs::read_to_string(p).with_context(|| format!("reading lyrics {}", p.display()))?;
            (txt, Some(p.clone()), Some(base_name(p)))
        }
        SyncSource::Inline { text, file_name } => (text.clone(), None, file_name.clone()),
    };
    let (mut doc, input_format) = lyrics::parse_lyrics(&raw_text, &opts.language, file_name.as_deref())?;
    if let Some(patch) = &opts.info_patch {
        patch.apply(&mut doc);
    }

    let line_inputs = ops::align_lines_input(&doc, None);
    let total_words: usize = line_inputs.iter().map(|(_, l)| l.words.len() + l.background.len()).sum();
    if total_words == 0 {
        bail!("The lyrics file has no words");
    }

    if !opts.overwrite
        && !opts.dry_run
        && let Some(out) = output
        && out.exists()
    {
        return Ok(SyncResult {
            audio: audio.to_path_buf(),
            lyrics_source: source_path,
            input_format,
            output: Some(out.to_path_buf()),
            format,
            skipped: true,
            skip_reason: Some(format!("{} already exists", base_name(out))),
            dry_run: false,
            duration: None,
            notices: Vec::new(),
            report: ApplyAlignedReport {
                timed_words: 0,
                total_words,
                untimed_words: total_words,
                overlaps: 0,
                low_confidence: Vec::new(),
            },
            transcript: None,
            rendered: None,
            doc: None,
        });
    }

    if opts.dry_run {
        return Ok(SyncResult {
            audio: audio.to_path_buf(),
            lyrics_source: source_path,
            input_format,
            output: output.map(Path::to_path_buf),
            format,
            skipped: false,
            skip_reason: None,
            dry_run: true,
            duration: None,
            notices: Vec::new(),
            report: ApplyAlignedReport {
                timed_words: 0,
                total_words,
                untimed_words: total_words,
                overlaps: 0,
                low_confidence: Vec::new(),
            },
            transcript: None,
            rendered: None,
            doc: opts.include_words.then_some(doc),
        });
    }

    let req = Request {
        audio: audio.to_path_buf(),
        aligners: opts.aligners.clone(),
        separator: opts.separator_id.clone(),
        stems: opts.stems.clone(),
    };
    let em_res = pipeline.emissions(&req, cancel, progress).map(|_| ());
    let mut notices = pipeline.take_notices();
    em_res?;
    progress(Stage::Aligning, 0.0);
    let em = pipeline.cached().context("emissions missing after computation")?;
    let duration = em.duration();
    let texts: Vec<_> = line_inputs.iter().map(|(_, t)| t.clone()).collect();
    let times = pipeline.align(&texts, None, &mut |p| progress(Stage::Aligning, p))?;
    notices.extend(pipeline.unknown_script(&texts));
    let paired: Vec<(String, _)> = line_inputs.into_iter().map(|(id, _)| id).zip(times).collect();
    let report = ops::apply_aligned(&mut doc, &paired);
    if report.timed_words == 0 {
        bail!("No words could be aligned");
    }

    let transcript = if opts.include_transcript { pipeline.transcript() } else { None };
    let rendered = render_doc(&doc, format)?;
    if let Some(out) = output {
        atomic_write_text(out, &rendered)?;
    }

    Ok(SyncResult {
        audio: audio.to_path_buf(),
        lyrics_source: source_path,
        input_format,
        output: output.map(Path::to_path_buf),
        format,
        skipped: false,
        skip_reason: None,
        dry_run: false,
        duration: Some(duration),
        notices,
        report,
        transcript,
        rendered: Some(rendered),
        doc: opts.include_words.then_some(doc),
    })
}

#[derive(Debug, Clone, Serialize)]
#[serde(rename_all = "camelCase")]
pub struct RealignResult {
    pub audio: PathBuf,
    pub lyrics_source: PathBuf,
    pub output: Option<PathBuf>,
    pub range: (f64, f64),
    pub lines_realigned: usize,
    pub dry_run: bool,
    pub notices: Vec<String>,
    pub report: ApplyAlignedReport,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub rendered: Option<String>,
}

pub fn realign_song(
    pipeline: &mut Pipeline,
    audio: &Path,
    lyrics_path: &Path,
    output: Option<&Path>,
    opts: &RealignOptions,
    cancel: &AtomicBool,
    progress: &mut dyn FnMut(Stage, f32),
) -> Result<RealignResult> {
    if opts.line_ids.is_empty() {
        bail!("no line IDs specified for re-alignment");
    }
    let raw = fs::read_to_string(lyrics_path).with_context(|| format!("reading {}", lyrics_path.display()))?;
    let (mut doc, _) = lyrics::parse_lyrics(&raw, &opts.language, Some(&base_name(lyrics_path)))?;
    for id in &opts.line_ids {
        if ops::find_line(&doc, id).is_none() {
            bail!("line ID '{id}' not found in {}", lyrics_path.display());
        }
    }
    let line_inputs = ops::align_lines_input(&doc, Some(&opts.line_ids));
    if line_inputs.is_empty() {
        bail!("selected lines contain no words");
    }

    if opts.dry_run {
        let duration = match opts.explicit_range {
            Some((_, to)) => to,
            None => pipeline.decode(audio)?.duration(),
        };
        let range = opts.explicit_range.unwrap_or_else(|| ops::realign_range(&doc, &opts.line_ids, duration));
        let report = ops::apply_aligned(&mut doc, &[]);
        return Ok(RealignResult {
            audio: audio.to_path_buf(),
            lyrics_source: lyrics_path.to_path_buf(),
            output: output.map(Path::to_path_buf),
            range,
            lines_realigned: line_inputs.len(),
            dry_run: true,
            notices: Vec::new(),
            report,
            rendered: None,
        });
    }

    let req = Request {
        audio: audio.to_path_buf(),
        aligners: opts.aligners.clone(),
        separator: opts.separator_id.clone(),
        stems: opts.stems.clone(),
    };
    let em_res = pipeline.emissions(&req, cancel, progress).map(|_| ());
    let mut notices = pipeline.take_notices();
    em_res?;
    progress(Stage::Aligning, 0.0);
    let em = pipeline.cached().context("emissions missing after computation")?;
    let range = opts.explicit_range.unwrap_or_else(|| ops::realign_range(&doc, &opts.line_ids, em.duration()));
    let texts: Vec<_> = line_inputs.iter().map(|(_, t)| t.clone()).collect();
    let times = pipeline.align(&texts, Some(range), &mut |p| progress(Stage::Aligning, p))?;
    notices.extend(pipeline.unknown_script(&texts));
    let paired: Vec<(String, _)> = line_inputs.into_iter().map(|(id, _)| id).zip(times).collect();
    let lines_realigned = paired.len();
    let report = ops::apply_aligned(&mut doc, &paired);
    let rendered = serialize_ttml(&doc);
    if let Some(out) = output {
        atomic_write_text(out, &rendered)?;
    }

    Ok(RealignResult {
        audio: audio.to_path_buf(),
        lyrics_source: lyrics_path.to_path_buf(),
        output: output.map(Path::to_path_buf),
        range,
        lines_realigned,
        dry_run: false,
        notices,
        report,
        rendered: Some(rendered),
    })
}

#[derive(Debug, Clone)]
pub struct BatchJob {
    pub audio: PathBuf,
    pub lyrics: Option<PathBuf>,
    pub guessed: bool,
    pub output: PathBuf,
    pub language: Option<String>,
    pub info_patch: Option<SongInfoPatch>,
    pub stems: Stems,
}

#[derive(Debug, Clone)]
pub struct BatchOptions {
    pub default_language: String,
    /// The aligner to use, then any others to ask for a second opinion.
    pub aligners: Vec<String>,
    pub separator_id: Option<String>,
    pub overwrite: bool,
    pub skip_guessed: bool,
    pub fail_fast: bool,
    pub dry_run: bool,
    pub include_transcript: bool,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "kebab-case")]
pub enum BatchSongStatus {
    Synced,
    Skipped,
    Failed,
    Unmatched,
    DryRun,
    Cancelled,
}

#[derive(Debug, Clone, Serialize)]
#[serde(rename_all = "camelCase")]
pub struct BatchSongResult {
    pub audio: PathBuf,
    pub lyrics: Option<PathBuf>,
    pub output: PathBuf,
    pub guessed: bool,
    pub status: BatchSongStatus,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub reason: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub error: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub duration: Option<f64>,
    #[serde(skip_serializing_if = "Vec::is_empty")]
    pub notices: Vec<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub report: Option<ApplyAlignedReport>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub transcript: Option<String>,
}

#[derive(Debug, Clone, Serialize)]
#[serde(tag = "event", rename_all = "kebab-case")]
pub enum BatchEvent {
    Started {
        total: usize,
    },
    SongStarted {
        index: usize,
        total: usize,
        audio: PathBuf,
        lyrics: Option<PathBuf>,
        output: PathBuf,
    },
    SongStage {
        index: usize,
        audio: PathBuf,
        stage: Stage,
        progress: f32,
    },
    SongFinished {
        index: usize,
        result: BatchSongResult,
    },
    Finished {
        report: BatchReport,
    },
}

#[derive(Debug, Clone, Serialize)]
#[serde(rename_all = "camelCase")]
pub struct BatchReport {
    pub total: usize,
    pub synced: usize,
    pub skipped: usize,
    pub failed: usize,
    pub unmatched: usize,
    pub dry_run: usize,
    pub cancelled: usize,
    pub songs: Vec<BatchSongResult>,
}

pub fn batch_sync(
    pipeline: &mut Pipeline,
    jobs: &[BatchJob],
    opts: &BatchOptions,
    cancel: &AtomicBool,
    on_event: &mut dyn FnMut(BatchEvent),
) -> BatchReport {
    let total = jobs.len();
    on_event(BatchEvent::Started { total });

    let mut report = BatchReport {
        total,
        synced: 0,
        skipped: 0,
        failed: 0,
        unmatched: 0,
        dry_run: 0,
        cancelled: 0,
        songs: Vec::with_capacity(total),
    };

    for (index, job) in jobs.iter().enumerate() {
        if cancel.load(Ordering::Relaxed) {
            let res = BatchSongResult {
                audio: job.audio.clone(),
                lyrics: job.lyrics.clone(),
                output: job.output.clone(),
                guessed: job.guessed,
                status: BatchSongStatus::Cancelled,
                reason: Some("cancelled".into()),
                error: None,
                duration: None,
                notices: Vec::new(),
                report: None,
                transcript: None,
            };
            report.cancelled += 1;
            on_event(BatchEvent::SongFinished { index, result: res.clone() });
            report.songs.push(res);
            continue;
        }

        on_event(BatchEvent::SongStarted {
            index,
            total,
            audio: job.audio.clone(),
            lyrics: job.lyrics.clone(),
            output: job.output.clone(),
        });

        let Some(lyrics_path) = job.lyrics.as_ref() else {
            let res = BatchSongResult {
                audio: job.audio.clone(),
                lyrics: None,
                output: job.output.clone(),
                guessed: job.guessed,
                status: BatchSongStatus::Unmatched,
                reason: Some("no lyrics paired".into()),
                error: None,
                duration: None,
                notices: Vec::new(),
                report: None,
                transcript: None,
            };
            report.unmatched += 1;
            on_event(BatchEvent::SongFinished { index, result: res.clone() });
            report.songs.push(res);
            continue;
        };

        if opts.skip_guessed && job.guessed {
            let res = BatchSongResult {
                audio: job.audio.clone(),
                lyrics: Some(lyrics_path.clone()),
                output: job.output.clone(),
                guessed: true,
                status: BatchSongStatus::Skipped,
                reason: Some("guessed match skipped (--skip-guessed)".into()),
                error: None,
                duration: None,
                notices: Vec::new(),
                report: None,
                transcript: None,
            };
            report.skipped += 1;
            on_event(BatchEvent::SongFinished { index, result: res.clone() });
            report.songs.push(res);
            continue;
        }

        let sync_opts = SyncOptions {
            format: SyncOutputFormat::Ttml,
            language: job.language.clone().unwrap_or_else(|| opts.default_language.clone()),
            aligners: opts.aligners.clone(),
            separator_id: opts.separator_id.clone(),
            stems: job.stems.clone(),
            overwrite: opts.overwrite,
            dry_run: opts.dry_run,
            include_transcript: opts.include_transcript,
            include_words: false,
            info_patch: job.info_patch.clone(),
        };

        let outcome = sync_song(
            pipeline,
            &job.audio,
            &SyncSource::File(lyrics_path.clone()),
            Some(&job.output),
            &sync_opts,
            cancel,
            &mut |stage, progress| {
                on_event(BatchEvent::SongStage {
                    index,
                    audio: job.audio.clone(),
                    stage,
                    progress,
                });
            },
        );

        let song_res = match outcome {
            Ok(sr) if sr.skipped => {
                report.skipped += 1;
                BatchSongResult {
                    audio: job.audio.clone(),
                    lyrics: Some(lyrics_path.clone()),
                    output: job.output.clone(),
                    guessed: job.guessed,
                    status: BatchSongStatus::Skipped,
                    reason: sr.skip_reason,
                    error: None,
                    duration: None,
                    notices: Vec::new(),
                    report: Some(sr.report),
                    transcript: None,
                }
            }
            Ok(sr) if sr.dry_run => {
                report.dry_run += 1;
                BatchSongResult {
                    audio: job.audio.clone(),
                    lyrics: Some(lyrics_path.clone()),
                    output: job.output.clone(),
                    guessed: job.guessed,
                    status: BatchSongStatus::DryRun,
                    reason: Some("dry run".into()),
                    error: None,
                    duration: None,
                    notices: Vec::new(),
                    report: Some(sr.report),
                    transcript: None,
                }
            }
            Ok(sr) => {
                report.synced += 1;
                BatchSongResult {
                    audio: job.audio.clone(),
                    lyrics: Some(lyrics_path.clone()),
                    output: job.output.clone(),
                    guessed: job.guessed,
                    status: BatchSongStatus::Synced,
                    reason: None,
                    error: None,
                    duration: sr.duration,
                    notices: sr.notices,
                    report: Some(sr.report),
                    transcript: sr.transcript,
                }
            }
            Err(e) if cancel.load(Ordering::Relaxed) || e.to_string().to_ascii_lowercase().contains("cancel") => {
                report.cancelled += 1;
                BatchSongResult {
                    audio: job.audio.clone(),
                    lyrics: Some(lyrics_path.clone()),
                    output: job.output.clone(),
                    guessed: job.guessed,
                    status: BatchSongStatus::Cancelled,
                    reason: Some("cancelled".into()),
                    error: None,
                    duration: None,
                    notices: Vec::new(),
                    report: None,
                    transcript: None,
                }
            }
            Err(e) => {
                report.failed += 1;
                BatchSongResult {
                    audio: job.audio.clone(),
                    lyrics: Some(lyrics_path.clone()),
                    output: job.output.clone(),
                    guessed: job.guessed,
                    status: BatchSongStatus::Failed,
                    reason: None,
                    error: Some(format!("{e:#}")),
                    duration: None,
                    notices: Vec::new(),
                    report: None,
                    transcript: None,
                }
            }
        };

        let failed = song_res.status == BatchSongStatus::Failed;
        let was_cancelled = song_res.status == BatchSongStatus::Cancelled;
        on_event(BatchEvent::SongFinished { index, result: song_res.clone() });
        report.songs.push(song_res);

        if was_cancelled || (failed && opts.fail_fast) {
            break;
        }
    }

    on_event(BatchEvent::Finished { report: report.clone() });
    report
}

impl SongInfo {
    /// Applies non-empty fields from `self` onto `other`, returning merged `SongInfo`.
    pub fn merged_with(&self, patch: &SongInfoPatch) -> SongInfo {
        SongInfo {
            title: patch.title.clone().unwrap_or_else(|| self.title.clone()),
            artists: patch.artists.clone().unwrap_or_else(|| self.artists.clone()),
            album: patch.album.clone().unwrap_or_else(|| self.album.clone()),
            isrc: patch.isrc.clone().unwrap_or_else(|| self.isrc.clone()),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::time::{SystemTime, UNIX_EPOCH};

    fn pairs(audio: &[&str], lyrics: &[&str]) -> Vec<(String, Option<String>, bool)> {
        let a: Vec<PathBuf> = audio.iter().map(PathBuf::from).collect();
        let l: Vec<PathBuf> = lyrics.iter().map(PathBuf::from).collect();
        match_files(&a, &l)
            .into_iter()
            .map(|p| (p.audio.to_string_lossy().into_owned(), p.lyrics.map(|x| x.to_string_lossy().into_owned()), p.guessed))
            .collect()
    }

    #[test]
    fn match_identical_stems_across_folders() {
        assert_eq!(
            pairs(
                &["/m/Yeat - Hatër [4YsCObFC_Ms].opus", "/m/BORED [hEGR_5kHMV8].mp3"],
                &["/l/BORED [hEGR_5kHMV8].lrc", "/l/Yeat - Hatër [4YsCObFC_Ms].lrc"]
            ),
            vec![
                ("/m/Yeat - Hatër [4YsCObFC_Ms].opus".into(), Some("/l/Yeat - Hatër [4YsCObFC_Ms].lrc".into()), false),
                ("/m/BORED [hEGR_5kHMV8].mp3".into(), Some("/l/BORED [hEGR_5kHMV8].lrc".into()), false),
            ]
        );
    }

    #[test]
    fn match_ignores_video_ids_official_tags_track_numbers_accents_and_case() {
        assert_eq!(
            pairs(&["/m/03 - Playboi Carti - Sky [Official Video] [KnumAWWWgUE].opus"], &["/l/playboi carti - sky.txt"]),
            vec![(
                "/m/03 - Playboi Carti - Sky [Official Video] [KnumAWWWgUE].opus".into(),
                Some("/l/playboi carti - sky.txt".into()),
                false
            )]
        );
        assert_eq!(
            pairs(&["/m/Mavi - yastıgımda saclar (Official Visualizer).opus"], &["/l/MAVI - YASTIGIMDA SAÇLAR.lrc"])[0].1.as_deref(),
            Some("/l/MAVI - YASTIGIMDA SAÇLAR.lrc")
        );
    }

    #[test]
    fn match_keeps_cyrillic_names_apart() {
        assert_eq!(name_tokens(Path::new("Клоннекс - Попа Яна.lrc")), ["клоннекс", "попа", "яна"]);
        let p = pairs(
            &["/m/Клоннекс - Попа Яна.opus", "/m/Клоннекс - Банyak.opus"],
            &["/l/клоннекс - банyak.txt", "/l/Клоннекс - Попа Яна.txt"],
        );
        assert_eq!(p[0].1.as_deref(), Some("/l/Клоннекс - Попа Яна.txt"));
        assert_eq!(p[1].1.as_deref(), Some("/l/клоннекс - банyak.txt"));
    }

    #[test]
    fn match_flags_similar_names_as_guesses() {
        assert_eq!(
            pairs(&["/m/Nettspend - shine n peace (prod. x).mp3", "/m/Yeat - Money.mp3"], &["/l/shine n peace.txt", "/l/Yeat - Talk.txt"]),
            vec![
                ("/m/Nettspend - shine n peace (prod. x).mp3".into(), Some("/l/shine n peace.txt".into()), true),
                ("/m/Yeat - Money.mp3".into(), None, false),
            ]
        );
    }

    #[test]
    fn match_prefers_plain_over_earlier_ttml() {
        assert_eq!(
            pairs(&["/m/a.mp3", "/m/b.mp3"], &["/m/a.ttml", "/m/a.txt"]),
            vec![("/m/a.mp3".into(), Some("/m/a.txt".into()), false), ("/m/b.mp3".into(), None, false)]
        );
    }

    #[test]
    fn helpers_classify_and_build_output_paths() {
        assert_eq!(kind_of(Path::new("x.OPUS")), Some(FileKind::Audio));
        assert_eq!(kind_of(Path::new("x.lrc")), Some(FileKind::Lyrics));
        assert_eq!(kind_of(Path::new("x.ttml")), Some(FileKind::Lyrics));
        assert_eq!(kind_of(Path::new("x.jpg")), None);
        assert_eq!(output_path(Path::new("/m/Song [id].opus"), None), PathBuf::from("/m/Song [id].ttml"));
        assert_eq!(output_path(Path::new("/m/Song.mp3"), Some(Path::new("/out/"))), PathBuf::from("/out/Song.ttml"));
    }

    #[test]
    fn stems_go_with_their_song() {
        let paths = |names: &[&str]| names.iter().map(PathBuf::from).collect::<Vec<_>>();
        let audio = paths(&["/m/01 - Sky [abc].flac", "/m/sky (Acapella).wav", "/m/Sky - Ad-Libs.wav", "/m/Other_vocals.wav", "/m/Vocals.mp3"]);
        let songs = match_stems(&audio, &[]);
        let stems = Stems { vocals: Some(audio[1].clone()), adlibs: Some(audio[2].clone()) };
        let alone = |i: usize| (audio[i].clone(), Stems::default());
        assert_eq!(songs, [(audio[0].clone(), stems), alone(3), alone(4)]);

        let own_lyrics = match_stems(&audio[..2], &paths(&["/l/sky (Acapella).txt"]));
        assert_eq!(own_lyrics, [alone(0), alone(1)]);
    }

    #[test]
    fn discover_and_atomic_write_in_temp_dir() {
        let nanos = SystemTime::now().duration_since(UNIX_EPOCH).unwrap().as_nanos();
        let dir = std::env::temp_dir().join(format!("soloveyko-batch-test-{}-{nanos}", std::process::id()));
        fs::create_dir_all(dir.join("audio")).unwrap();
        fs::create_dir_all(dir.join("lyrics")).unwrap();
        fs::write(dir.join("audio/01 - Track One [abc].wav"), b"").unwrap();
        fs::write(dir.join("audio/.hidden.wav"), b"").unwrap();
        fs::write(dir.join("lyrics/track one.txt"), b"hello world").unwrap();
        fs::write(dir.join("lyrics/orphan.lrc"), b"[00:01.00]orphan").unwrap();

        let disc = discover_pairs(std::slice::from_ref(&dir), DEFAULT_MAX_DEPTH);
        assert_eq!(disc.pairs.len(), 1);
        assert_eq!(disc.pairs[0].lyrics.as_deref(), Some(dir.join("lyrics/track one.txt").as_path()));
        assert!(!disc.pairs[0].guessed);
        assert_eq!(disc.unpaired_lyrics, vec![dir.join("lyrics/orphan.lrc")]);

        let out = dir.join("nested/out.ttml");
        atomic_write_text(&out, "first").unwrap();
        atomic_write_text(&out, "second").unwrap();
        assert_eq!(fs::read_to_string(&out).unwrap(), "second");

        let _ = fs::remove_dir_all(&dir);
    }
}
