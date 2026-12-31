use std::ffi::OsString;
use std::fs;
use std::io::{self, Read, Write};
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, Ordering};
use std::time::Instant;

use anyhow::{Context, Result, bail, ensure};
use clap::{Args, Parser, Subcommand, ValueEnum};
use serde::{Deserialize, Serialize};
use soloveyko_core::batch::{
    self, BatchEvent, BatchJob, BatchOptions, BatchSongStatus, DEFAULT_MAX_DEPTH, RealignOptions, SongInfoPatch,
    SyncOptions, SyncOutputFormat, SyncSource, atomic_write_text, base_name, discover_pairs,
    output_path, resolve_models_with,
};
use soloveyko_core::lyrics::lrc::to_lrc;
use soloveyko_core::hub;
use soloveyko_core::lyrics::ops::{self, EditOp};
use soloveyko_core::lyrics::plain::to_plain_text;
use soloveyko_core::lyrics::ttml::serialize_ttml;
use soloveyko_core::lyrics::{self, LyricsDoc};
use soloveyko_core::models::{self, Model, Role};
use soloveyko_core::pipeline::{Pipeline, Request, Stage, Stems};
use soloveyko_core::system::{self, Fit};
use soloveyko_core::update;
use soloveyko_core::words::Correction;

use crate::integrations::{self, McpClientId};
use crate::singers::Label;
use crate::words::{self, Check, Original, SEVERAL_ALIGNERS, SEVERAL_TRANSCRIBERS, Song, adjacent_lyrics, default_output, guess_notice, nullable};

#[derive(Parser, Debug)]
#[command(
    name = "soloveyko",
    version,
    about = "Word-sync lyrics into Apple Music TTML with local AI alignment"
)]
struct Cli {
    #[command(subcommand)]
    command: Command,
}

#[derive(Subcommand, Debug)]
enum Command {
    /// Show detected hardware, GPU backend, model recommendations and storage path.
    System {
        #[arg(long)]
        json: bool,
    },
    /// Inspect, download or delete local AI models.
    Models(ModelsArgs),
    /// Preview how audio and lyrics files in paths/folders pair up for batch sync.
    Match {
        #[arg(required = true)]
        paths: Vec<PathBuf>,
        #[arg(long, default_value_t = DEFAULT_MAX_DEPTH)]
        max_depth: usize,
        #[arg(long)]
        json: bool,
    },
    /// Align a single audio file against lyrics and write TTML (or LRC/JSON).
    Sync(SyncArgs),
    /// Batch-align folders, file lists, explicit pairs, or a JSON manifest.
    Batch(BatchArgs),
    /// Re-align specific lines in an existing lyrics/TTML file.
    Realign(RealignArgs),
    /// Write the lyrics of a song from what is sung in it, with word times. A draft to correct.
    Write(WriteArgs),
    /// Suggest corrections to a song's lyrics: words sung differently, missing lines, lines nobody sings.
    Check(CheckArgs),
    /// Mark which of two singers sings each line of synced lyrics (v1 and v2), by the sound of their voices.
    /// For songs with two singers: a solo song gets split as well. About 1 line in 12 comes out wrong.
    /// Needs the voice model: `models download redimnet-m`.
    Singers(SingersArgs),
    /// Inspect timing, metadata, word counts and overlaps in a lyrics file (use - for stdin).
    Inspect {
        lyrics: String,
        #[arg(long, default_value = "")]
        lang: String,
        #[arg(long)]
        words: bool,
        #[arg(long)]
        json: bool,
    },
    /// Edit metadata, shift timestamps, fill short gaps, or apply structured edits to a lyrics file.
    Edit(EditArgs),
    /// Convert between plain text, LRC, enhanced LRC, TTML and JSON (use - for stdin).
    Convert {
        input: String,
        #[arg(long, value_enum)]
        to: ConvertFormat,
        #[arg(short, long)]
        output: Option<PathBuf>,
        #[arg(long, default_value = "")]
        lang: String,
    },
    /// Print the raw characters the aligner hears in an audio file (useful for QA). `write` gives readable lyrics.
    Transcribe {
        audio: PathBuf,
        #[arg(long)]
        aligner: Option<String>,
        #[arg(long)]
        separator: Option<String>,
        #[arg(long)]
        json: bool,
    },
    /// Start the MCP server on stdio, or inspect/configure Claude & Codex integrations.
    Mcp(McpArgs),
    /// Open the desktop GUI, optionally preloading files or folders.
    #[command(visible_alias = "gui")]
    Open {
        paths: Vec<PathBuf>,
    },
}

#[derive(Args, Debug)]
struct McpArgs {
    #[command(subcommand)]
    action: Option<McpAction>,
}

#[derive(Subcommand, Debug)]
enum McpAction {
    /// Show MCP integration status for Claude Code, Claude Desktop and Codex.
    Status {
        #[arg(long)]
        json: bool,
    },
    /// Enable Soloveyko's MCP server for detected clients, named clients, or --all.
    Install {
        #[arg(value_enum)]
        clients: Vec<McpClientId>,
        #[arg(long)]
        all: bool,
        #[arg(long)]
        json: bool,
    },
    /// Remove Soloveyko's MCP server from named clients or --all.
    Uninstall {
        #[arg(value_enum)]
        clients: Vec<McpClientId>,
        #[arg(long)]
        all: bool,
        #[arg(long)]
        json: bool,
    },
}

#[derive(Args, Debug)]
struct ModelsArgs {
    #[command(subcommand)]
    action: Option<ModelsAction>,
}

#[derive(Subcommand, Debug)]
enum ModelsAction {
    /// List catalog and added models, sizes, install status and hardware fit.
    List {
        #[arg(long)]
        json: bool,
    },
    /// Download models (or recommended defaults with --recommended).
    ///
    /// Transcribers, which `write` and `check` need, are optional and only downloaded by name, for example
    /// `models download cohere-transcribe`.
    Download {
        ids: Vec<String>,
        /// The aligner and separator recommended for this computer. Not a transcriber: name one as well if you want it.
        #[arg(long)]
        recommended: bool,
        #[arg(long, conflicts_with = "jsonl")]
        json: bool,
        #[arg(long)]
        jsonl: bool,
    },
    /// Add models that aren't in the catalog and download them.
    Add {
        /// Hugging Face models (owner/name), Hugging Face or ModelScope links, direct .onnx links, or files and folders. Transcribers are GGUF models that come with an mmproj file.
        #[arg(required = true)]
        sources: Vec<String>,
        /// Only list the models; download them later with `models download`.
        #[arg(long)]
        no_download: bool,
        #[arg(long, conflicts_with = "jsonl")]
        json: bool,
        #[arg(long)]
        jsonl: bool,
    },
    /// Bring downloaded models up to date.
    ///
    /// Solovey and models added from Hugging Face or ModelScope are compared with their page, the others with the
    /// version this app comes with. A model works while its update downloads.
    Update {
        /// Only these models instead of every downloaded one.
        ids: Vec<String>,
        /// Only say which have an update.
        #[arg(long)]
        check: bool,
        #[arg(long, conflicts_with = "jsonl")]
        json: bool,
        #[arg(long)]
        jsonl: bool,
    },
    /// Delete downloaded models from disk. Added models also leave the list.
    Delete {
        #[arg(required = true)]
        ids: Vec<String>,
        #[arg(long)]
        json: bool,
    },
}

#[derive(Clone, Copy, Debug, ValueEnum)]
enum OutputFormatArg {
    Ttml,
    Lrc,
    EnhancedLrc,
    Json,
}

impl From<OutputFormatArg> for SyncOutputFormat {
    fn from(v: OutputFormatArg) -> Self {
        match v {
            OutputFormatArg::Ttml => SyncOutputFormat::Ttml,
            OutputFormatArg::Lrc => SyncOutputFormat::Lrc,
            OutputFormatArg::EnhancedLrc => SyncOutputFormat::EnhancedLrc,
            OutputFormatArg::Json => SyncOutputFormat::Json,
        }
    }
}

#[derive(Clone, Copy, Debug, ValueEnum)]
enum ConvertFormat {
    Ttml,
    Plain,
    Lrc,
    EnhancedLrc,
    Json,
}

/// Separate recordings of the voices. Both must start when the song does.
#[derive(Args, Debug)]
struct StemArgs {
    /// The song's acapella, used instead of separating the vocals from the song.
    #[arg(long, value_name = "AUDIO")]
    vocals: Option<PathBuf>,
    /// The song's adlibs on their own; the (backing vocals) in the lyrics are timed from them.
    #[arg(long, value_name = "AUDIO")]
    adlibs: Option<PathBuf>,
}

impl From<StemArgs> for Stems {
    fn from(args: StemArgs) -> Self {
        Stems { vocals: args.vocals, adlibs: args.adlibs }
    }
}

#[derive(Args, Debug)]
struct SyncArgs {
    audio: PathBuf,
    #[arg(short, long, conflicts_with_all = ["lyrics_text", "lyrics_stdin"])]
    lyrics: Option<PathBuf>,
    #[arg(long, conflicts_with_all = ["lyrics", "lyrics_stdin"])]
    lyrics_text: Option<String>,
    #[arg(long, conflicts_with_all = ["lyrics", "lyrics_text"])]
    lyrics_stdin: bool,
    #[arg(short, long, conflicts_with = "stdout")]
    output: Option<PathBuf>,
    #[arg(long, conflicts_with = "json")]
    stdout: bool,
    #[arg(long, value_enum, default_value_t = OutputFormatArg::Ttml)]
    format: OutputFormatArg,
    #[arg(long, default_value = "en")]
    lang: String,
    #[arg(long, value_name = "ID,...", help = SEVERAL_ALIGNERS)]
    aligner: Option<String>,
    #[arg(long)]
    separator: Option<String>,
    #[command(flatten)]
    stems: StemArgs,
    #[arg(long)]
    title: Option<String>,
    #[arg(long = "artist")]
    artists: Vec<String>,
    #[arg(long)]
    album: Option<String>,
    #[arg(long)]
    isrc: Option<String>,
    #[arg(long = "songwriter")]
    songwriters: Vec<String>,
    #[arg(long)]
    overwrite: bool,
    #[arg(long)]
    dry_run: bool,
    #[arg(long)]
    transcript: bool,
    #[arg(long)]
    include_words: bool,
    #[arg(long)]
    json: bool,
}

#[derive(Args, Debug)]
struct SongArgs {
    audio: PathBuf,
    /// Aligner model, or several separated by commas (see `sync --help`).
    #[arg(long, value_name = "ID,...")]
    aligner: Option<String>,
    /// Separator model, or `none` to listen to the song as it is.
    #[arg(long, value_name = "ID")]
    separator: Option<String>,
    #[command(flatten)]
    stems: StemArgs,
}

impl SongArgs {
    fn song(self, language: Option<String>, transcriber: Option<String>) -> Song {
        Song {
            audio: self.audio,
            language,
            transcriber_id: transcriber,
            aligner_id: self.aligner,
            separator_id: self.separator.map(Some),
            stems: self.stems.into(),
        }
    }
}

#[derive(Args, Debug)]
struct WriteArgs {
    #[command(flatten)]
    song: SongArgs,
    /// The language sung, as a code or a name (`es`, `Spanish`). Left out, the transcriber works it out.
    #[arg(long)]
    lang: Option<String>,
    /// Transcriber model [default: the first downloaded one that knows the language].
    #[arg(long, value_name = "ID")]
    transcriber: Option<String>,
    /// Where to write the lyrics [default: next to the audio].
    #[arg(short, long, conflicts_with = "stdout")]
    output: Option<PathBuf>,
    /// Print the lyrics instead of writing a file.
    #[arg(long, conflicts_with = "json")]
    stdout: bool,
    #[arg(long, value_enum, default_value_t = OutputFormatArg::Ttml)]
    format: OutputFormatArg,
    /// Replace a file that is already there. Without it, the song is skipped.
    #[arg(long)]
    overwrite: bool,
    #[arg(long)]
    json: bool,
}

#[derive(Args, Debug)]
struct CheckArgs {
    #[command(flatten)]
    song: SongArgs,
    /// The lyrics to check [default: the file next to the audio that is named like it].
    #[arg(short, long)]
    lyrics: Option<PathBuf>,
    /// The language sung, as a code or a name (`es`, `Spanish`). Left out, the lyrics tell.
    #[arg(long)]
    lang: Option<String>,
    #[arg(long, value_name = "ID,...", help = SEVERAL_TRANSCRIBERS)]
    transcriber: Option<String>,
    /// Make the corrections in the lyrics file. In timed lyrics, lines that get new words are timed again.
    /// Plain text and LRC keep all other lines as they were written.
    #[arg(long)]
    apply: bool,
    /// Write the corrected lyrics here and leave the lyrics file alone.
    #[arg(short, long, requires = "apply")]
    output: Option<PathBuf>,
    /// Drop corrections that gain less than this. 5 is a slight gain, 50 a clear one.
    #[arg(long, value_name = "N", default_value_t = 0.0)]
    min_gain: f32,
    #[arg(long)]
    json: bool,
}

#[derive(Args, Debug)]
struct BatchArgs {
    paths: Vec<PathBuf>,
    #[arg(long)]
    out_dir: Option<PathBuf>,
    #[arg(long)]
    overwrite: bool,
    #[arg(long)]
    skip_guessed: bool,
    #[arg(long)]
    fail_fast: bool,
    #[arg(long)]
    dry_run: bool,
    #[arg(long, default_value_t = DEFAULT_MAX_DEPTH)]
    max_depth: usize,
    #[arg(long, default_value = "en")]
    lang: String,
    #[arg(long, value_name = "ID,...", help = SEVERAL_ALIGNERS)]
    aligner: Option<String>,
    #[arg(long)]
    separator: Option<String>,
    #[arg(long = "pair", value_name = "AUDIO=LYRICS")]
    pairs: Vec<String>,
    #[arg(long, value_name = "PATH_OR_-")]
    manifest: Option<String>,
    #[arg(long)]
    transcript: bool,
    #[arg(long, conflicts_with = "jsonl")]
    json: bool,
    #[arg(long)]
    jsonl: bool,
}

#[derive(Args, Debug)]
struct RealignArgs {
    audio: PathBuf,
    lyrics: PathBuf,
    #[arg(long, value_delimiter = ',', required = true)]
    lines: Vec<String>,
    #[arg(long)]
    from: Option<f64>,
    #[arg(long)]
    to: Option<f64>,
    #[arg(short, long)]
    output: Option<PathBuf>,
    #[arg(long, value_name = "ID,...", help = SEVERAL_ALIGNERS)]
    aligner: Option<String>,
    #[arg(long)]
    separator: Option<String>,
    #[command(flatten)]
    stems: StemArgs,
    #[arg(long, default_value = "en")]
    lang: String,
    #[arg(long)]
    dry_run: bool,
    #[arg(long)]
    json: bool,
}

#[derive(Args, Debug)]
struct SingersArgs {
    audio: PathBuf,
    /// Lyrics with word or line times.
    lyrics: PathBuf,
    /// A .ttml file, as only TTML names singers [default: the lyrics file, or a .ttml file beside it].
    #[arg(short, long)]
    output: Option<PathBuf>,
    /// The model that takes the music away [default: the recommended one, or another that is installed].
    #[arg(long, conflicts_with = "vocals")]
    separator: Option<String>,
    /// The song's own acapella, starting when the song does. No separator is needed then.
    #[arg(long)]
    vocals: Option<PathBuf>,
    #[arg(long)]
    json: bool,
}

#[derive(Args, Debug)]
struct EditArgs {
    lyrics: String,
    #[arg(short, long, conflicts_with = "stdout")]
    output: Option<PathBuf>,
    #[arg(long, conflicts_with = "json")]
    stdout: bool,
    #[arg(long)]
    lang: Option<String>,
    #[arg(long)]
    title: Option<String>,
    #[arg(long = "artist")]
    artists: Vec<String>,
    #[arg(long)]
    clear_artists: bool,
    #[arg(long)]
    album: Option<String>,
    #[arg(long)]
    isrc: Option<String>,
    #[arg(long = "songwriter")]
    songwriters: Vec<String>,
    #[arg(long)]
    clear_songwriters: bool,
    #[arg(long, allow_hyphen_values = true)]
    offset: Option<f64>,
    #[arg(long, value_delimiter = ',')]
    offset_lines: Option<Vec<String>>,
    #[arg(long)]
    fill_gaps: Option<f64>,
    #[arg(long)]
    snap_overlaps: bool,
    #[arg(long = "set-line", value_name = "ID=TEXT")]
    set_lines: Vec<String>,
    #[arg(long = "set-agent", value_name = "IDS=AGENT")]
    set_agents: Vec<String>,
    /// Trade the lines of the singers v1 and v2.
    #[arg(long)]
    swap_singers: bool,
    /// Edits as a JSON list, such as the `edit` of the corrections `check --json` prints.
    #[arg(long, value_name = "JSON_FILE_OR_-")]
    patch: Option<String>,
    #[arg(long)]
    json: bool,
}

#[derive(Deserialize)]
#[serde(rename_all = "camelCase")]
struct ManifestItem {
    audio: PathBuf,
    lyrics: Option<PathBuf>,
    output: Option<PathBuf>,
    language: Option<String>,
    info: Option<SongInfoPatch>,
    songwriters: Option<Vec<String>>,
    #[serde(default)]
    guessed: bool,
    #[serde(flatten)]
    stems: Stems,
}

#[derive(Deserialize)]
#[serde(rename_all = "camelCase")]
struct ManifestObject {
    pairs: Vec<ManifestItem>,
    out_dir: Option<PathBuf>,
    overwrite: Option<bool>,
    skip_guessed: Option<bool>,
    fail_fast: Option<bool>,
    dry_run: Option<bool>,
    language: Option<String>,
    aligner_id: Option<String>,
    #[serde(default, deserialize_with = "nullable")]
    separator_id: Option<Option<String>>,
}

#[derive(Deserialize)]
#[serde(untagged)]
enum ManifestInput {
    List(Vec<ManifestItem>),
    Object(ManifestObject),
}

#[derive(Deserialize)]
#[serde(untagged)]
enum PatchInput {
    List(Vec<EditOp>),
    Object { ops: Vec<EditOp> },
}

pub fn run_from_args<I, T>(args: I) -> i32
where
    I: IntoIterator<Item = T>,
    T: Into<OsString> + Clone,
{
    let cli = match Cli::try_parse_from(args) {
        Ok(c) => c,
        Err(e) => {
            let code = e.exit_code();
            let _ = e.print();
            return code;
        }
    };
    match dispatch(cli.command) {
        Ok(code) => code,
        Err(e) => {
            eprintln!("error: {e:#}");
            1
        }
    }
}

fn dispatch(cmd: Command) -> Result<i32> {
    match cmd {
        Command::System { json } => cmd_system(json).map(|_| 0),
        Command::Models(args) => cmd_models(args).map(|_| 0),
        Command::Match { paths, max_depth, json } => cmd_match(&paths, max_depth, json).map(|_| 0),
        Command::Sync(args) => cmd_sync(args).map(|_| 0),
        Command::Batch(args) => cmd_batch(args),
        Command::Realign(args) => cmd_realign(args).map(|_| 0),
        Command::Write(args) => cmd_write(args).map(|_| 0),
        Command::Check(args) => cmd_check(args).map(|_| 0),
        Command::Singers(args) => cmd_singers(args).map(|_| 0),
        Command::Inspect { lyrics, lang, words, json } => cmd_inspect(&lyrics, &lang, words, json).map(|_| 0),
        Command::Edit(args) => cmd_edit(args).map(|_| 0),
        Command::Convert { input, to, output, lang } => cmd_convert(&input, to, output.as_deref(), &lang).map(|_| 0),
        Command::Transcribe { audio, aligner, separator, json } => cmd_transcribe(&audio, aligner.as_deref(), separator.as_deref(), json).map(|_| 0),
        Command::Mcp(args) => cmd_mcp(args),
        Command::Open { .. } => {
            bail!("The `open` command requires the desktop GUI binary (`soloveyko open [paths...]`).");
        }
    }
}

pub fn parse_separator_arg(raw: Option<&str>) -> Option<Option<&str>> {
    match raw {
        None => None,
        Some(s) if s.eq_ignore_ascii_case("none") => Some(None),
        Some(s) => Some(Some(s)),
    }
}

fn read_input(path_or_dash: &str) -> Result<(String, Option<String>)> {
    if path_or_dash == "-" {
        let mut buf = String::new();
        io::stdin().read_to_string(&mut buf).context("reading stdin")?;
        Ok((buf, None))
    } else {
        let p = Path::new(path_or_dash);
        let text = fs::read_to_string(p).with_context(|| format!("reading {}", p.display()))?;
        Ok((text, Some(base_name(p))))
    }
}

fn stage_label(stage: Stage) -> &'static str {
    match stage {
        Stage::LoadingModel => "loading model",
        Stage::Decoding => "decoding",
        Stage::Separating => "separating vocals",
        Stage::Analyzing => "analyzing",
        Stage::Transcribing => "writing down the words",
        Stage::Aligning => "aligning",
    }
}

fn fit_label(fit: Fit) -> &'static str {
    match fit {
        Fit::Recommended => "recommended",
        Fit::Good => "good",
        Fit::Slow => "slow",
        Fit::TooBig => "too-big",
    }
}

fn cmd_system(json: bool) -> Result<()> {
    let info = system::detect();
    let models_dir = models::models_dir();
    let rec_aligner = info.recommended(Role::Aligner);
    let rec_separator = info.recommended(Role::Separator);
    let rec_transcriber = info.recommended(Role::Transcriber);
    let fits = system::fits(&info);

    if json {
        #[derive(Serialize)]
        #[serde(rename_all = "camelCase")]
        struct FitEntry<'a> {
            id: &'a str,
            name: &'a str,
            role: Role,
            installed: bool,
            fit: Fit,
            reason: String,
        }
        #[derive(Serialize)]
        #[serde(rename_all = "camelCase")]
        struct Payload<'a> {
            #[serde(flatten)]
            system: &'a system::SystemInfo,
            models_dir: PathBuf,
            recommended_aligner: Option<&'a str>,
            recommended_separator: Option<&'a str>,
            recommended_transcriber: Option<&'a str>,
            fits: Vec<FitEntry<'a>>,
        }
        let payload = Payload {
            system: &info,
            models_dir,
            recommended_aligner: rec_aligner,
            recommended_separator: rec_separator,
            recommended_transcriber: rec_transcriber,
            fits: fits
                .into_iter()
                .map(|(m, fit, reason)| FitEntry {
                    id: m.id,
                    name: m.name,
                    role: m.role,
                    installed: m.installed(),
                    fit,
                    reason,
                })
                .collect(),
        };
        println!("{}", serde_json::to_string_pretty(&payload)?);
        return Ok(());
    }

    println!("OS: {} · RAM: {} MB · CPU threads: {}", info.os, info.ram_mb, info.cpu_threads);
    println!("GPU backend: {}", info.gpu_backend);
    for gpu in &info.gpus {
        let vram = gpu.vram_mb.map_or("unknown".to_string(), |m| format!("{m} MB"));
        println!("GPU: {} ({}, VRAM: {vram})", gpu.name, gpu.vendor);
    }
    println!("Models dir: {}", models_dir.display());
    println!("Recommendation: {}", info.recommendation);
    if let Some(m) = rec_transcriber.and_then(models::get).filter(|m| !m.installed()) {
        println!("To write or check lyrics: soloveyko models download {} ({:.2} GB)", m.id, m.missing_bytes() as f64 / 1e9);
    }
    println!();
    let width = fits.iter().map(|(m, ..)| m.id.len()).max().unwrap_or(0);
    for (m, fit, reason) in fits {
        println!(
            "{:<width$} {:<11} {:<11} installed={:<5} {reason}",
            m.id,
            m.role.name(),
            fit_label(fit),
            m.installed()
        );
    }
    Ok(())
}

#[derive(Serialize)]
#[serde(rename_all = "camelCase")]
pub struct ModelJsonEntry {
    pub id: &'static str,
    pub name: &'static str,
    pub role: Role,
    pub description: &'static str,
    pub download_bytes: u64,
    pub vram_mb: u32,
    pub ram_mb: u32,
    pub license: &'static str,
    pub languages: &'static str,
    pub installed: bool,
    /// Where the user added it from; absent for catalog models.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub source: Option<&'static str>,
    pub fit: Fit,
    pub fit_reason: String,
}

pub fn build_model_entries(info: &system::SystemInfo) -> Vec<ModelJsonEntry> {
    system::fits(info)
        .into_iter()
        .map(|(m, fit, fit_reason)| ModelJsonEntry {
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
            source: m.source,
            fit,
            fit_reason,
        })
        .collect()
}

fn cmd_models(args: ModelsArgs) -> Result<()> {
    let action = args.action.unwrap_or(ModelsAction::List { json: false });
    match action {
        ModelsAction::List { json } => {
            let info = system::detect();
            let entries = build_model_entries(&info);
            if json {
                println!("{}", serde_json::to_string_pretty(&entries)?);
            } else {
                println!("models dir: {}", models::models_dir().display());
                let width = entries.iter().map(|e| e.id.len()).max().unwrap_or(0);
                for e in entries {
                    println!(
                        "{:<width$} {:<11} {:>6.2} GB  {:<11} installed={:<5} {}",
                        e.id,
                        e.role.name(),
                        e.download_bytes as f64 / 1e9,
                        fit_label(e.fit),
                        e.installed,
                        e.name
                    );
                }
            }
        }
        ModelsAction::Download { mut ids, recommended, json, jsonl } => {
            if recommended {
                let info = system::detect();
                if let Some(a) = info.recommended(Role::Aligner) {
                    ids.push(a.to_string());
                }
                if let Some(s) = info.recommended(Role::Separator) {
                    ids.push(s.to_string());
                }
            }
            if ids.is_empty() {
                bail!("specify one or more model IDs or pass --recommended");
            }
            let found: Vec<_> = ids.iter().map(|id| models::get(id).with_context(|| format!("unknown model '{id}'"))).collect::<Result<_>>()?;
            download_models(&found, json, jsonl)?;
        }
        ModelsAction::Add { sources, no_download, json, jsonl } => {
            let added: Vec<_> = sources.iter().map(|s| hub::add(s).with_context(|| format!("can't add {s}"))).collect::<Result<_>>()?;
            for m in &added {
                if jsonl {
                    println!("{}", serde_json::json!({ "event": "added", "id": m.id, "name": m.name, "role": m.role }));
                } else if !json {
                    println!("added {} ({}, {:.2} GB to download)", m.id, m.role.name(), m.missing_bytes() as f64 / 1e9);
                }
            }
            if !no_download {
                download_models(&added, json, jsonl)?;
            } else if json {
                println!("{}", serde_json::to_string_pretty(&added.iter().map(|m| model_state(m)).collect::<Vec<_>>())?);
            }
        }
        ModelsAction::Update { ids, check, json, jsonl } => {
            let (found, mut failed) = find_updates(&ids, &AtomicBool::new(false))?;
            for (id, e) in &failed {
                eprintln!("can't check {id}: {e:#}");
            }
            if !check {
                update::finish();
                failed.extend(fetch_models(&found, json, jsonl, update::install)?);
            } else if json {
                println!("{}", serde_json::to_string_pretty(&found.iter().map(|m| update_state(m)).collect::<Vec<_>>())?);
            } else {
                for m in &found {
                    if jsonl {
                        println!("{}", serde_json::json!({ "event": "update", "id": m.id, "name": m.name, "bytes": update::bytes(m) }));
                    } else {
                        println!("{}: {} is available ({:.2} GB to download)", m.id, m.name, update::bytes(m) as f64 / 1e9);
                    }
                }
            }
            if found.is_empty() && failed.is_empty() && !json && !jsonl {
                println!("every model is up to date");
            }
            ensure!(failed.is_empty(), "{} couldn't be {}", failed.iter().map(|(id, _)| *id).collect::<Vec<_>>().join(", "), if check { "checked" } else { "updated" });
        }
        ModelsAction::Delete { ids, json } => {
            let mut deleted = Vec::new();
            for id in ids {
                let m = models::get(&id).with_context(|| format!("unknown model '{id}'"))?;
                m.delete()?;
                if !json {
                    println!("deleted {}", m.id);
                }
                deleted.push(m.id);
            }
            if json {
                println!("{}", serde_json::to_string_pretty(&serde_json::json!({ "deleted": deleted }))?);
            }
        }
    }
    Ok(())
}

/// Models that something didn't work for, by id.
pub type Failed = Vec<(&'static str, anyhow::Error)>;

/// The new versions of the models named, or of every downloaded one, and those that couldn't be checked.
pub fn find_updates(ids: &[String], cancel: &AtomicBool) -> Result<(Vec<&'static Model>, Failed)> {
    let named = |id: &String| {
        let m = models::get(id).with_context(|| format!("unknown model '{id}'"))?;
        ensure!(m.installed(), "{} is not downloaded yet", m.name);
        Ok(m)
    };
    let asked: Vec<_> = if ids.is_empty() { models::all().into_iter().filter(|m| m.installed()).collect() } else { ids.iter().map(named).collect::<Result<_>>()? };
    let (mut found, mut failed) = (Vec::new(), Vec::new());
    for m in asked {
        ensure!(!cancel.load(Ordering::Relaxed), "cancelled");
        match update::find(m) {
            Ok(new) => found.extend(new),
            Err(e) => failed.push((m.id, e)),
        }
    }
    Ok((found, failed))
}

pub fn update_state(new: &Model) -> serde_json::Value {
    serde_json::json!({ "id": new.id, "name": new.name, "bytes": update::bytes(new) })
}

fn model_state(m: &Model) -> serde_json::Value {
    serde_json::json!({ "id": m.id, "name": m.name, "installed": m.installed() })
}

fn download_models(found: &[&'static Model], json: bool, jsonl: bool) -> Result<()> {
    let failed = fetch_models(found, json, jsonl, |m, cancel, progress| update::latest(m).download(cancel, progress))?;
    ensure!(failed.is_empty(), "{} couldn't be downloaded", failed.iter().map(|(id, _)| *id).collect::<Vec<_>>().join(", "));
    Ok(())
}

/// Shows how `fetch` gets on with each model. One that fails doesn't keep the others from coming.
fn fetch_models(found: &[&'static Model], json: bool, jsonl: bool, fetch: impl Fn(&'static Model, &AtomicBool, &mut dyn FnMut(u64, u64)) -> Result<()>) -> Result<Failed> {
    let cancel = AtomicBool::new(false);
    let mut failed = Vec::new();
    let mut results = Vec::new();
    for m in found {
        let mut last_emit = Instant::now();
        let mut last_pct = 101u64;
        let result = fetch(m, &cancel, &mut |done, total| {
            let pct = done * 100 / total.max(1);
            if jsonl {
                if last_emit.elapsed().as_millis() >= 250 || done == total {
                    last_emit = Instant::now();
                    let line = serde_json::json!({
                        "event": "progress",
                        "id": m.id,
                        "downloaded": done,
                        "total": total,
                    });
                    println!("{line}");
                }
            } else if !json && pct != last_pct {
                last_pct = pct;
                eprint!("\r{}: {pct}%", m.id);
            }
        });
        if let Err(e) = result {
            eprintln!("\r{}: {e:#}", m.id);
            failed.push((m.id, e));
            continue;
        }
        // The page may have had another version than the one asked for.
        let m = models::get(m.id).unwrap_or(m);
        if !json && !jsonl {
            eprintln!("\r{}: done      ", m.id);
        }
        if jsonl {
            println!("{}", serde_json::json!({ "event": "done", "id": m.id, "installed": m.installed() }));
        }
        results.push(model_state(m));
    }
    if json {
        println!("{}", serde_json::to_string_pretty(&results)?);
    }
    Ok(failed)
}

fn cmd_match(paths: &[PathBuf], max_depth: usize, json: bool) -> Result<()> {
    let disc = discover_pairs(paths, max_depth);
    if json {
        println!("{}", serde_json::to_string_pretty(&disc)?);
        return Ok(());
    }
    if !disc.failed_paths.is_empty() {
        for p in &disc.failed_paths {
            eprintln!("warning: could not read {}", p.display());
        }
    }
    if disc.pairs.is_empty() {
        println!("No audio files found.");
    } else {
        for p in &disc.pairs {
            let lyr = p.lyrics.as_ref().map_or("(none)".to_string(), |l| l.display().to_string());
            let flag = if p.guessed { " [guessed]" } else { "" };
            println!("{} -> {lyr}{flag}", p.audio.display());
            for (what, stem) in [("vocals", &p.stems.vocals), ("adlibs", &p.stems.adlibs)] {
                if let Some(stem) = stem {
                    println!("  {what}: {}", stem.display());
                }
            }
        }
    }
    if !disc.unpaired_lyrics.is_empty() {
        println!("\nUnpaired lyrics ({}):", disc.unpaired_lyrics.len());
        for l in &disc.unpaired_lyrics {
            println!("  {}", l.display());
        }
    }
    Ok(())
}

/// Prints how far along a song is, a few times a second at most.
fn report_progress(audio: &Path) -> impl FnMut(Stage, f32) + use<> {
    let name = base_name(audio);
    let mut last: Option<(Stage, Instant)> = None;
    move |stage, progress| {
        if last.is_none_or(|(s, at)| s != stage || at.elapsed().as_millis() >= 250) || progress >= 1.0 {
            last = Some((stage, Instant::now()));
            eprintln!("{name}: {} ({:.0}%)", stage_label(stage), progress * 100.0);
        }
    }
}

fn print_ending_line(text: &str) {
    print!("{text}");
    if !text.ends_with('\n') {
        println!();
    }
}

fn cmd_sync(args: SyncArgs) -> Result<()> {
    let system = system::detect();
    let format: SyncOutputFormat = args.format.into();
    let stems = Stems::from(args.stems);
    let separator = stems.separator(parse_separator_arg(args.separator.as_deref()));
    let (aligners, separator_id) = resolve_models_with(&system, args.aligner.as_deref(), separator, !args.dry_run)?;

    let lyrics_source = if let Some(p) = args.lyrics {
        SyncSource::File(p)
    } else if let Some(text) = args.lyrics_text {
        SyncSource::Inline { text, file_name: None }
    } else if args.lyrics_stdin {
        let mut text = String::new();
        io::stdin().read_to_string(&mut text).context("reading lyrics from stdin")?;
        SyncSource::Inline { text, file_name: None }
    } else if let Some((adj, guessed)) = adjacent_lyrics(&args.audio) {
        if guessed {
            eprintln!("notice: {}", guess_notice(&args.audio, &adj));
        }
        SyncSource::File(adj)
    } else {
        bail!(
            "no lyrics provided and no matching lyrics file found next to {}; pass --lyrics, --lyrics-text, or --lyrics-stdin",
            args.audio.display()
        );
    };

    let output = if args.stdout {
        None
    } else {
        Some(args.output.unwrap_or_else(|| default_output(&args.audio, format)))
    };

    let info_patch = SongInfoPatch {
        title: args.title,
        artists: (!args.artists.is_empty()).then_some(args.artists),
        album: args.album,
        isrc: args.isrc,
        songwriters: (!args.songwriters.is_empty()).then_some(args.songwriters),
    };

    let opts = SyncOptions {
        format,
        language: args.lang,
        aligners,
        separator_id,
        stems,
        overwrite: args.overwrite,
        dry_run: args.dry_run,
        include_transcript: args.transcript,
        include_words: args.include_words,
        info_patch: (!info_patch.is_empty()).then_some(info_patch),
    };

    let mut pipeline = Pipeline::new(system)?;
    let cancel = AtomicBool::new(false);
    let mut res = batch::sync_song(
        &mut pipeline,
        &args.audio,
        &lyrics_source,
        output.as_deref(),
        &opts,
        &cancel,
        &mut report_progress(&args.audio),
    )?;

    for notice in &res.notices {
        eprintln!("notice: {notice}");
    }

    if args.stdout {
        if let Some(rendered) = res.rendered.take() {
            print_ending_line(&rendered);
        }
        return Ok(());
    }

    if args.json {
        if !args.include_words {
            res.rendered = None;
        }
        println!("{}", serde_json::to_string_pretty(&res)?);
        return Ok(());
    }

    if res.skipped {
        println!("Skipped: {}", res.skip_reason.unwrap_or_default());
    } else if res.dry_run {
        println!(
            "Dry run: {} ({} words) -> {}",
            args.audio.display(),
            res.report.total_words,
            res.output.as_ref().map_or("-".to_string(), |p| p.display().to_string())
        );
    } else {
        println!(
            "Synced {}/{} words -> {}",
            res.report.timed_words,
            res.report.total_words,
            res.output.as_ref().map_or("-".to_string(), |p| p.display().to_string())
        );
        if !res.report.low_confidence.is_empty() {
            println!("{} word(s) flagged for review: they may start somewhere else", res.report.low_confidence.len());
        }
        if let Some(tr) = &res.transcript {
            println!("Transcript: {tr}");
        }
    }
    Ok(())
}

fn cmd_write(args: WriteArgs) -> Result<()> {
    let format = args.format.into();
    let output = if args.stdout { None } else { Some(args.output.unwrap_or_else(|| default_output(&args.song.audio, format))) };
    let job = words::Write { song: args.song.song(args.lang, args.transcriber), output, format, overwrite: args.overwrite };
    let system = system::detect();
    let plan = job.plan(&system)?;
    let mut res = job.run(&plan, &mut Pipeline::new(system)?, &AtomicBool::new(false), &mut report_progress(&job.song.audio))?;
    for notice in &res.notices {
        eprintln!("notice: {notice}");
    }
    if args.stdout {
        print_ending_line(&res.rendered.unwrap_or_default());
    } else if args.json {
        res.rendered = None;
        println!("{}", serde_json::to_string_pretty(&res)?);
    } else if res.skipped {
        println!("Skipped: {}", res.skip_reason.unwrap_or_default());
    } else {
        let output = res.output.unwrap_or_default();
        println!("Wrote {} lines, {}/{} words timed -> {}", res.line_count, res.timed_words, res.total_words, output.display());
    }
    Ok(())
}

fn cmd_check(args: CheckArgs) -> Result<()> {
    let audio = args.song.audio.clone();
    let mut job = Check::of(args.song.song(args.lang, args.transcriber), args.lyrics.map(SyncSource::File))?;
    (job.min_gain, job.apply, job.output) = (args.min_gain, args.apply, args.output);
    let system = system::detect();
    let plan = job.plan(&system)?;
    let res = job.run(&plan, &mut Pipeline::new(system)?, &AtomicBool::new(false), &mut report_progress(&audio))?;
    for notice in &res.notices {
        eprintln!("notice: {notice}");
    }
    if args.json {
        println!("{}", serde_json::to_string_pretty(&res)?);
        return Ok(());
    }
    for correction in &res.corrections {
        println!("{}", correction_text(correction));
    }
    let lyrics = res.lyrics_path.as_deref().map(base_name).unwrap_or_default();
    match (res.corrections.len(), &res.output) {
        (0, None) => println!("Nothing to correct in {lyrics}."),
        (0, Some(path)) => println!("Nothing to correct in {lyrics}. Wrote the same lyrics -> {}", path.display()),
        (n, Some(path)) => println!("Made {n} correction(s) -> {}", path.display()),
        (n, None) => println!("{n} correction(s) suggested for {lyrics}. Pass --apply to make them, or --min-gain to keep only the surer ones."),
    }
    Ok(())
}

fn cmd_singers(args: SingersArgs) -> Result<()> {
    let job = Label { audio: args.audio.clone(), lyrics_path: args.lyrics, output_path: args.output, separator_id: args.separator, vocals: args.vocals };
    let system = system::detect();
    let res = job.run(&system, &mut Pipeline::new(system.clone())?, &AtomicBool::new(false), &mut report_progress(&args.audio))?;
    for notice in &res.notices {
        eprintln!("notice: {notice}");
    }
    if args.json {
        println!("{}", serde_json::to_string_pretty(&res)?);
        return Ok(());
    }
    for line in &res.lines {
        println!("{} {}: {}", line.agent, line.line_id, line.text);
    }
    println!("Labelled {} line(s) -> {}", res.lines.len(), res.output.display());
    Ok(())
}

/// Such as `1:02.5 L12: "hold me closet" -> "hold me closer" (gain 23)`.
fn correction_text(correction: &Correction) -> String {
    let at = correction.at.map(|t| (t * 10.0).round() as u32).map_or("-".into(), |t| format!("{}:{:02}.{}", t / 600, t / 10 % 60, t % 10));
    let now = correction.now.as_deref().unwrap_or_default();
    let change = match &correction.edit {
        EditOp::EditLine { line_id, text } => format!("{line_id}: \"{now}\" -> \"{text}\""),
        EditOp::DeleteLine { line_id } => format!("{line_id}: remove \"{now}\""),
        EditOp::InsertLine { after: Some(line), text, .. } => format!("after {line}: add \"{text}\""),
        EditOp::InsertLine { before: Some(line), text, .. } => format!("before {line}: add \"{text}\""),
        other => format!("{other:?}"),
    };
    format!("{at} {change} (gain {:.0})", correction.gain)
}

fn cmd_batch(args: BatchArgs) -> Result<i32> {
    if args.paths.is_empty() && args.pairs.is_empty() && args.manifest.is_none() {
        bail!("provide files/folders, --pair AUDIO=LYRICS, or --manifest");
    }

    let mut out_dir = args.out_dir;
    let mut overwrite = args.overwrite;
    let mut skip_guessed = args.skip_guessed;
    let mut fail_fast = args.fail_fast;
    let mut dry_run = args.dry_run;
    let mut default_language = args.lang;
    let mut aligner_override = args.aligner;
    let mut separator_override = parse_separator_arg(args.separator.as_deref()).map(|inner| inner.map(str::to_string));

    let mut jobs: Vec<BatchJob> = Vec::new();

    if let Some(manifest_arg) = &args.manifest {
        let (raw, _) = read_input(manifest_arg)?;
        let parsed: ManifestInput = serde_json::from_str(&raw).context("parsing batch manifest JSON")?;
        let items = match parsed {
            ManifestInput::List(items) => items,
            ManifestInput::Object(obj) => {
                if out_dir.is_none() {
                    out_dir = obj.out_dir;
                }
                if !overwrite {
                    overwrite = obj.overwrite.unwrap_or(false);
                }
                if !skip_guessed {
                    skip_guessed = obj.skip_guessed.unwrap_or(false);
                }
                if !fail_fast {
                    fail_fast = obj.fail_fast.unwrap_or(false);
                }
                if !dry_run {
                    dry_run = obj.dry_run.unwrap_or(false);
                }
                if let Some(l) = obj.language {
                    default_language = l;
                }
                if aligner_override.is_none() {
                    aligner_override = obj.aligner_id;
                }
                if separator_override.is_none() {
                    separator_override = obj.separator_id.map(|inner| inner.filter(|s| !s.eq_ignore_ascii_case("none")));
                }
                obj.pairs
            }
        };
        for item in items {
            let output = item.output.unwrap_or_else(|| output_path(&item.audio, out_dir.as_deref()));
            let mut info_patch = item.info.unwrap_or_default();
            if item.songwriters.is_some() {
                info_patch.songwriters = item.songwriters;
            }
            jobs.push(BatchJob {
                audio: item.audio,
                lyrics: item.lyrics,
                guessed: item.guessed,
                output,
                language: item.language,
                info_patch: (!info_patch.is_empty()).then_some(info_patch),
                stems: item.stems,
            });
        }
    }

    for spec in &args.pairs {
        let (audio_str, lyrics_str) = spec
            .split_once('=')
            .with_context(|| format!("invalid --pair '{spec}', expected AUDIO=LYRICS"))?;
        let audio = PathBuf::from(audio_str);
        let output = output_path(&audio, out_dir.as_deref());
        jobs.push(BatchJob {
            audio,
            lyrics: Some(PathBuf::from(lyrics_str)),
            guessed: false,
            output,
            language: None,
            info_patch: None,
            stems: Stems::default(),
        });
    }

    if !args.paths.is_empty() {
        let disc = discover_pairs(&args.paths, args.max_depth);
        for p in &disc.failed_paths {
            eprintln!("warning: could not read {}", p.display());
        }
        for pair in disc.pairs {
            let output = output_path(&pair.audio, out_dir.as_deref());
            jobs.push(BatchJob {
                audio: pair.audio,
                lyrics: pair.lyrics,
                guessed: pair.guessed,
                output,
                language: None,
                info_patch: None,
                stems: pair.stems,
            });
        }
    }

    let system = system::detect();
    let mut sep_opt: Option<Option<&str>> = separator_override.as_ref().map(|o| o.as_deref());
    if !jobs.is_empty() && jobs.iter().all(|j| j.stems.vocals.is_some()) {
        sep_opt = Some(None);
    }
    let (aligners, separator_id) = resolve_models_with(&system, aligner_override.as_deref(), sep_opt, !dry_run)?;

    let opts = BatchOptions {
        default_language,
        aligners,
        separator_id,
        overwrite,
        skip_guessed,
        fail_fast,
        dry_run,
        include_transcript: args.transcript,
    };

    let mut pipeline = Pipeline::new(system)?;
    let cancel = AtomicBool::new(false);
    let mut last_stage: Option<(usize, Stage)> = None;
    let mut last_emit = Instant::now();

    let report = batch::batch_sync(&mut pipeline, &jobs, &opts, &cancel, &mut |ev| {
        if args.jsonl {
            if let BatchEvent::SongStage { progress, .. } = &ev {
                if *progress < 1.0 && last_emit.elapsed().as_millis() < 200 {
                    return;
                }
                last_emit = Instant::now();
            }
            if let Ok(line) = serde_json::to_string(&ev) {
                println!("{line}");
            }
            return;
        }
        if args.json {
            return;
        }
        match ev {
            BatchEvent::Started { total } => eprintln!("Starting batch of {total} song(s)..."),
            BatchEvent::SongStarted { index, total, audio, .. } => {
                eprintln!("[{}/{}] {}", index + 1, total, base_name(&audio));
            }
            BatchEvent::SongStage { index, audio, stage, progress } => {
                if last_stage != Some((index, stage)) || last_emit.elapsed().as_millis() >= 500 || progress >= 1.0 {
                    last_stage = Some((index, stage));
                    last_emit = Instant::now();
                    eprintln!("  {}: {} ({:.0}%)", base_name(&audio), stage_label(stage), progress * 100.0);
                }
            }
            BatchEvent::SongFinished { result, .. } => match result.status {
                BatchSongStatus::Synced => {
                    let rep = result.report.as_ref();
                    println!(
                        "SYNCED   {} -> {} ({}/{} words)",
                        base_name(&result.audio),
                        result.output.display(),
                        rep.map_or(0, |r| r.timed_words),
                        rep.map_or(0, |r| r.total_words)
                    );
                }
                BatchSongStatus::Skipped => {
                    println!("SKIPPED  {} ({})", base_name(&result.audio), result.reason.unwrap_or_default());
                }
                BatchSongStatus::Unmatched => {
                    println!("UNPAIRED {} (no lyrics)", base_name(&result.audio));
                }
                BatchSongStatus::DryRun => {
                    println!("DRY-RUN  {} -> {}", base_name(&result.audio), result.output.display());
                }
                BatchSongStatus::Failed => {
                    eprintln!("FAILED   {}: {}", base_name(&result.audio), result.error.unwrap_or_default());
                }
                BatchSongStatus::Cancelled => {
                    eprintln!("CANCELLED {}", base_name(&result.audio));
                }
            },
            BatchEvent::Finished { report } => {
                eprintln!(
                    "Done: {} synced, {} skipped, {} unmatched, {} failed",
                    report.synced, report.skipped, report.unmatched, report.failed
                );
            }
        }
    });

    if args.json {
        println!("{}", serde_json::to_string_pretty(&report)?);
    }

    Ok(if report.failed > 0 { 1 } else { 0 })
}

fn cmd_realign(args: RealignArgs) -> Result<()> {
    let system = system::detect();
    let stems = Stems::from(args.stems);
    let separator = stems.separator(parse_separator_arg(args.separator.as_deref()));
    let (aligners, separator_id) = resolve_models_with(&system, args.aligner.as_deref(), separator, !args.dry_run)?;

    let explicit_range = match (args.from, args.to) {
        (Some(f), Some(t)) => Some((f, t)),
        (None, None) => None,
        _ => bail!("provide both --from and --to, or neither to infer the range from surrounding lines"),
    };

    let output = if args.dry_run {
        None
    } else {
        Some(args.output.unwrap_or_else(|| {
            let is_ttml = args
                .lyrics
                .extension()
                .and_then(|e| e.to_str())
                .is_some_and(|e| matches!(e.to_ascii_lowercase().as_str(), "ttml" | "xml"));
            if is_ttml { args.lyrics.clone() } else { args.lyrics.with_extension("ttml") }
        }))
    };

    let mut pipeline = Pipeline::new(system)?;
    let cancel = AtomicBool::new(false);
    let realign_opts = RealignOptions {
        line_ids: args.lines,
        language: args.lang,
        aligners,
        separator_id,
        stems,
        explicit_range,
        dry_run: args.dry_run,
    };
    let mut res = batch::realign_song(
        &mut pipeline,
        &args.audio,
        &args.lyrics,
        output.as_deref(),
        &realign_opts,
        &cancel,
        &mut |stage, p| eprintln!("{}: {} ({:.0}%)", base_name(&args.audio), stage_label(stage), p * 100.0),
    )?;
    for notice in &res.notices {
        eprintln!("notice: {notice}");
    }
    res.rendered = None;

    if args.json {
        println!("{}", serde_json::to_string_pretty(&res)?);
    } else if res.dry_run {
        println!(
            "Dry run: would re-align {} line(s) in [{:.2}s, {:.2}s]",
            res.lines_realigned, res.range.0, res.range.1
        );
    } else {
        println!(
            "Re-aligned {} line(s) in [{:.2}s, {:.2}s] -> {}",
            res.lines_realigned,
            res.range.0,
            res.range.1,
            res.output.as_ref().map_or("-".to_string(), |p| p.display().to_string())
        );
    }
    Ok(())
}

fn cmd_inspect(lyrics_arg: &str, lang: &str, words: bool, json: bool) -> Result<()> {
    let (raw, file_name) = read_input(lyrics_arg)?;
    let (doc, format) = lyrics::parse_lyrics(&raw, lang, file_name.as_deref())?;
    let insp = ops::inspect_doc(&doc, Some(format));

    if json {
        #[derive(Serialize)]
        #[serde(rename_all = "camelCase")]
        struct Payload<'a> {
            #[serde(flatten)]
            summary: &'a ops::LyricsInspection,
            #[serde(skip_serializing_if = "Option::is_none")]
            doc: Option<&'a LyricsDoc>,
        }
        let payload = Payload { summary: &insp, doc: words.then_some(&doc) };
        println!("{}", serde_json::to_string_pretty(&payload)?);
        return Ok(());
    }

    println!(
        "Format: {:?} · Timing: {:?} · Language: {}",
        format,
        insp.timing,
        if insp.language.is_empty() { "-" } else { &insp.language }
    );
    println!(
        "Sections: {} · Lines: {} ({} empty) · Words: {}/{} timed · Overlaps: {}",
        insp.section_count, insp.line_count, insp.empty_line_count, insp.timed_words, insp.total_words, insp.overlap_count
    );
    if let Some(dur) = insp.duration {
        println!("Duration: {dur:.3}s");
    }
    if !insp.info.is_empty() {
        println!(
            "Info: title={:?} artists={:?} album={:?} isrc={:?}",
            insp.info.title, insp.info.artists, insp.info.album, insp.info.isrc
        );
    }
    if !insp.overlaps.is_empty() {
        println!("Overlaps:");
        for o in &insp.overlaps {
            println!("  {} {:?}[{}] {:?}: begin {:.3} < prev end {:.3}", o.line_id, o.lane, o.index, o.text, o.begin, o.prev_end);
        }
    }
    if words {
        for (s_idx, sec) in doc.sections.iter().enumerate() {
            println!("\nSection {s_idx}: {}", sec.song_part.as_deref().unwrap_or("(none)"));
            for line in &sec.lines {
                let b = ops::line_begin(line).map_or("-".to_string(), |t| format!("{t:.3}s"));
                let e = ops::line_end(line).map_or("-".to_string(), |t| format!("{t:.3}s"));
                println!("  {} [{}] {b}..{e}: {}", line.id, line.agent, lyrics::plain::line_to_text(line));
            }
        }
    }
    Ok(())
}

fn cmd_edit(args: EditArgs) -> Result<()> {
    if args.lyrics == "-" && args.output.is_none() && !args.stdout {
        bail!("use -o <path> or --stdout when editing lyrics from stdin");
    }
    let (raw, file_name) = read_input(&args.lyrics)?;
    let original = Original::read(raw, file_name.as_deref())?;
    let mut doc = original.doc.clone();

    let mut edit_ops: Vec<EditOp> = Vec::new();
    if let Some(patch_arg) = &args.patch {
        let (patch_raw, _) = read_input(patch_arg)?;
        let parsed: PatchInput = serde_json::from_str(&patch_raw).context("parsing --patch JSON")?;
        match parsed {
            PatchInput::List(list) => edit_ops.extend(list),
            PatchInput::Object { ops } => edit_ops.extend(ops),
        }
    }
    if let Some(language) = args.lang {
        edit_ops.push(EditOp::SetLanguage { language });
    }
    let artists = (args.clear_artists || !args.artists.is_empty()).then_some(args.artists);
    let songwriters = (args.clear_songwriters || !args.songwriters.is_empty()).then_some(args.songwriters);
    if args.title.is_some() || artists.is_some() || args.album.is_some() || args.isrc.is_some() || songwriters.is_some() {
        edit_ops.push(EditOp::SetSongInfo {
            title: args.title,
            artists,
            album: args.album,
            isrc: args.isrc,
            songwriters,
            agents: None,
        });
    }
    for spec in args.set_lines {
        let (id, text) = spec
            .split_once('=')
            .with_context(|| format!("invalid --set-line '{spec}', expected ID=TEXT"))?;
        edit_ops.push(EditOp::EditLine { line_id: id.trim().to_string(), text: text.to_string() });
    }
    for spec in args.set_agents {
        let (ids_str, agent) = spec
            .split_once('=')
            .with_context(|| format!("invalid --set-agent '{spec}', expected IDS=AGENT"))?;
        let line_ids: Vec<String> = ids_str.split(',').map(|s| s.trim().to_string()).filter(|s| !s.is_empty()).collect();
        edit_ops.push(EditOp::SetAgent { line_ids, agent: agent.trim().to_string() });
    }
    if args.swap_singers {
        edit_ops.push(EditOp::SwapSingers);
    }
    if let Some(delta) = args.offset {
        edit_ops.push(EditOp::Offset { delta, line_ids: args.offset_lines });
    }
    if let Some(max_gap) = args.fill_gaps {
        edit_ops.push(EditOp::FillGaps { max_gap });
    }
    if args.snap_overlaps {
        edit_ops.push(EditOp::SnapOverlaps);
    }

    let applied = ops::apply_edits(&mut doc, &edit_ops)?;
    let insp = ops::inspect_doc(&doc, Some(original.format));

    if args.stdout {
        let rendered = serialize_ttml(&doc);
        print_ending_line(&rendered);
        return Ok(());
    }

    let out_path = args.output.unwrap_or_else(|| PathBuf::from(&args.lyrics));
    let rendered = original.render(&doc, Some(&out_path))?;
    atomic_write_text(&out_path, &rendered.text)?;
    if let Some(notice) = rendered.notice {
        eprintln!("notice: {notice}");
    }

    if args.json {
        println!(
            "{}",
            serde_json::to_string_pretty(&serde_json::json!({
                "output": out_path,
                "applied": applied,
                "inspection": insp,
            }))?
        );
    } else {
        println!("Applied {applied} edit(s) -> {}", out_path.display());
    }
    Ok(())
}

fn cmd_convert(input: &str, to: ConvertFormat, output: Option<&Path>, lang: &str) -> Result<()> {
    let (raw, file_name) = read_input(input)?;
    let (doc, _) = lyrics::parse_lyrics(&raw, lang, file_name.as_deref())?;
    let rendered = match to {
        ConvertFormat::Ttml => serialize_ttml(&doc),
        ConvertFormat::Plain => to_plain_text(&doc),
        ConvertFormat::Lrc => to_lrc(&doc, false),
        ConvertFormat::EnhancedLrc => to_lrc(&doc, true),
        ConvertFormat::Json => serde_json::to_string_pretty(&doc)?,
    };
    if let Some(out) = output {
        atomic_write_text(out, &rendered)?;
    } else {
        let mut stdout = io::stdout().lock();
        stdout.write_all(rendered.as_bytes())?;
        if !rendered.ends_with('\n') {
            stdout.write_all(b"\n")?;
        }
        stdout.flush()?;
    }
    Ok(())
}

fn cmd_transcribe(audio: &Path, aligner: Option<&str>, separator: Option<&str>, json: bool) -> Result<()> {
    if !audio.exists() {
        bail!("audio file does not exist: {}", audio.display());
    }
    let system = system::detect();
    let (aligners, separator_id) = resolve_models_with(&system, aligner, parse_separator_arg(separator), true)?;
    let mut pipeline = Pipeline::new(system)?;
    let req = Request {
        audio: audio.to_path_buf(),
        aligners: aligners.clone(),
        separator: separator_id.clone(),
        stems: Stems::default(),
    };
    let cancel = AtomicBool::new(false);
    let em_res = pipeline
        .emissions(&req, &cancel, &mut |stage, p| {
            eprintln!("{}: {} ({:.0}%)", base_name(audio), stage_label(stage), p * 100.0);
        })
        .map(|e| e.duration());
    let notices = pipeline.take_notices();
    let duration = em_res?;
    for n in &notices {
        eprintln!("notice: {n}");
    }
    let transcript = pipeline.transcript().unwrap_or_default();

    if json {
        println!(
            "{}",
            serde_json::to_string_pretty(&serde_json::json!({
                "audio": audio,
                "alignerId": aligners.join(","),
                "separatorId": separator_id,
                "duration": duration,
                "notices": notices,
                "transcript": transcript,
            }))?
        );
    } else {
        println!("{transcript}");
    }
    Ok(())
}

fn print_mcp_status(status: &integrations::McpIntegrationsStatus) {
    println!("MCP command: {} {}", status.command, status.args.join(" "));
    for c in &status.clients {
        let state = if let Some(err) = &c.error {
            format!("error ({err})")
        } else if c.outdated {
            "outdated path".into()
        } else if c.enabled {
            "enabled".into()
        } else if c.detected {
            "detected".into()
        } else {
            "not detected".into()
        };
        println!("{:<15} {:<14} {}", c.name, state, c.config_path);
    }
}

fn cmd_mcp(args: McpArgs) -> Result<i32> {
    let Some(action) = args.action else {
        crate::mcp::run_stdio()?;
        return Ok(0);
    };
    match action {
        McpAction::Status { json } => {
            let status = integrations::status()?;
            if json {
                println!("{}", serde_json::to_string_pretty(&status)?);
            } else {
                print_mcp_status(&status);
            }
            Ok(0)
        }
        McpAction::Install { clients, all, json } => {
            if clients.is_empty() && !all {
                let res = integrations::auto_enable_detected()?;
                if json {
                    println!("{}", serde_json::to_string_pretty(&res)?);
                } else {
                    print_mcp_status(&res.status);
                    for err in &res.errors {
                        eprintln!("error ({}): {}", err.client.name(), err.message);
                    }
                }
                return Ok(if res.errors.is_empty() { 0 } else { 1 });
            }
            let targets: Vec<McpClientId> = if all { McpClientId::ALL.to_vec() } else { clients };
            let mut status = integrations::status()?;
            for id in targets {
                status = integrations::set_enabled(id, true)?;
            }
            if json {
                println!("{}", serde_json::to_string_pretty(&status)?);
            } else {
                print_mcp_status(&status);
            }
            Ok(0)
        }
        McpAction::Uninstall { clients, all, json } => {
            if clients.is_empty() && !all {
                bail!("specify one or more client IDs (claude-code, claude-desktop, codex) or pass --all");
            }
            let targets: Vec<McpClientId> = if all { McpClientId::ALL.to_vec() } else { clients };
            let mut status = integrations::status()?;
            for id in targets {
                status = integrations::set_enabled(id, false)?;
            }
            if json {
                println!("{}", serde_json::to_string_pretty(&status)?);
            } else {
                print_mcp_status(&status);
            }
            Ok(0)
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn cli_parses_negative_offset_and_separator_none() {
        let cli = Cli::try_parse_from(["soloveyko", "edit", "song.ttml", "--offset", "-0.25", "-o", "out.ttml"]).unwrap();
        let Command::Edit(e) = cli.command else { panic!("expected edit") };
        assert_eq!(e.offset, Some(-0.25));

        assert_eq!(parse_separator_arg(None), None);
        assert_eq!(parse_separator_arg(Some("none")), Some(None));
        assert_eq!(parse_separator_arg(Some("NONE")), Some(None));
        assert_eq!(parse_separator_arg(Some("mdx-voc-ft")), Some(Some("mdx-voc-ft")));
    }

    #[test]
    fn write_and_check_take_the_models_and_stems_of_a_song() {
        let cli = Cli::try_parse_from(["soloveyko", "write", "a.mp3", "--lang", "Spanish", "--separator", "none", "--vocals", "v.wav", "--format", "lrc", "--overwrite"]).unwrap();
        let Command::Write(w) = cli.command else { panic!("expected write") };
        assert!(w.overwrite && w.output.is_none());
        let song = w.song.song(w.lang, w.transcriber);
        assert_eq!((song.language.as_deref(), song.separator_id, song.transcriber_id), (Some("Spanish"), Some(Some("none".into())), None));
        assert_eq!(song.stems.vocals, Some("v.wav".into()));

        let cli = Cli::try_parse_from(["soloveyko", "check", "a.mp3", "-l", "a.txt", "--transcriber", "x,y", "--aligner", "p,q", "--min-gain", "7.5", "--apply", "-o", "b.txt"]).unwrap();
        let Command::Check(c) = cli.command else { panic!("expected check") };
        assert_eq!((c.min_gain, c.apply, c.output), (7.5, true, Some("b.txt".into())));
        let song = c.song.song(c.lang, c.transcriber);
        assert_eq!((song.transcriber_id.as_deref(), song.aligner_id.as_deref()), (Some("x,y"), Some("p,q")));

        for wrong in [&["check", "a.mp3", "-o", "b.txt"][..], &["write", "a.mp3", "--stdout", "--json"], &["write", "a.mp3", "--stdout", "-o", "b.ttml"]] {
            assert!(Cli::try_parse_from([&["soloveyko"], wrong].concat()).is_err(), "{wrong:?}");
        }
    }

    #[test]
    fn corrections_read_well() {
        let correction = |edit, now: Option<&str>, at| correction_text(&Correction { edit, now: now.map(String::from), at, gain: 21.4 });
        let edit = EditOp::EditLine { line_id: "L2".into(), text: "hold on".into() };
        assert_eq!(correction(edit, Some("told on"), Some(59.96)), "1:00.0 L2: \"told on\" -> \"hold on\" (gain 21)");
        let insert = EditOp::InsertLine { after: None, before: Some("L1".into()), text: "hey you".into() };
        assert_eq!(correction(insert, None, Some(3.0)), "0:03.0 before L1: add \"hey you\" (gain 21)");
        let delete = EditOp::DeleteLine { line_id: "L9".into() };
        assert_eq!(correction(delete, Some("bye"), None), "- L9: remove \"bye\" (gain 21)");
    }

    #[test]
    fn manifest_distinguishes_omitted_vs_null_separator() {
        let omitted: ManifestObject = serde_json::from_str(r#"{"pairs": []}"#).unwrap();
        assert_eq!(omitted.separator_id, None);

        let nulled: ManifestObject = serde_json::from_str(r#"{"pairs": [], "separatorId": null}"#).unwrap();
        assert_eq!(nulled.separator_id, Some(None));

        let set: ManifestObject = serde_json::from_str(r#"{"pairs": [], "separatorId": "mdx-voc-ft"}"#).unwrap();
        assert_eq!(set.separator_id, Some(Some("mdx-voc-ft".to_string())));
    }
}
