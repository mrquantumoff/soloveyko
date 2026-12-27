use std::collections::HashMap;
use std::fs;
use std::io::{self, BufRead, BufWriter, Write};
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex, mpsc};
use std::time::Instant;

use anyhow::{Context, Result, bail};
use serde::{Deserialize, Serialize};
use serde_json::{Value, json};
use soloveyko_core::batch::{
    self, BatchEvent, BatchJob, BatchOptions, DEFAULT_MAX_DEPTH, RealignOptions, SongInfoPatch, SyncOptions,
    SyncOutputFormat, SyncSource, atomic_write_text, base_name, discover_pairs, find_adjacent_lyrics, output_path,
    resolve_models_with,
};
use soloveyko_core::lyrics::lrc::to_lrc;
use soloveyko_core::lyrics::ops::{self, EditOp};
use soloveyko_core::lyrics::plain::to_plain_text;
use soloveyko_core::lyrics::ttml::serialize_ttml;
use soloveyko_core::lyrics::{self, Timing};
use soloveyko_core::hub;
use soloveyko_core::models::{self, Model, Role};
use soloveyko_core::pipeline::{Pipeline, Request, Stage, Stems};
use soloveyko_core::system::{self, SystemInfo};

use crate::cli::build_model_entries;

const SUPPORTED_VERSIONS: &[&str] = &["2025-06-18", "2025-03-26", "2024-11-05"];
const DEFAULT_VERSION: &str = "2025-03-26";

type StdoutWriter = Arc<Mutex<BufWriter<io::Stdout>>>;
type CancelMap = Arc<Mutex<HashMap<String, Arc<AtomicBool>>>>;

#[derive(Debug, Clone, Serialize)]
#[serde(rename_all = "camelCase")]
struct CachedInfo {
    audio: PathBuf,
    aligner_id: String,
    separator_id: Option<String>,
    #[serde(flatten)]
    stems: Stems,
    duration: f64,
    frames: usize,
}

struct ServerState {
    system: SystemInfo,
    pipeline: Option<Pipeline>,
    cached: Option<CachedInfo>,
}

impl ServerState {
    fn new() -> Self {
        Self {
            system: system::detect(),
            pipeline: None,
            cached: None,
        }
    }

    fn pipeline(&mut self) -> Result<&mut Pipeline> {
        if self.pipeline.is_none() {
            self.pipeline = Some(Pipeline::new(self.system.clone())?);
        }
        Ok(self.pipeline.as_mut().unwrap())
    }

    fn update_cache_info(&mut self, audio: &Path, aligners: &[String], separator_id: &Option<String>, stems: &Stems) {
        if let Some(p) = &self.pipeline
            && let Some(em) = p.cached()
        {
            self.cached = Some(CachedInfo {
                audio: audio.to_path_buf(),
                aligner_id: aligners.join(","),
                separator_id: separator_id.clone(),
                stems: stems.clone(),
                duration: em.duration(),
                frames: em.frames,
            });
        }
    }
}

struct QueuedMessage {
    msg: Value,
    id_key: Option<String>,
    cancel: Option<Arc<AtomicBool>>,
}

fn write_frame(writer: &StdoutWriter, payload: &Value) {
    if let Ok(line) = serde_json::to_string(payload) {
        let mut guard = writer.lock().unwrap();
        let _ = guard.write_all(line.as_bytes());
        let _ = guard.write_all(b"\n");
        let _ = guard.flush();
    }
}

fn send_result(writer: &StdoutWriter, id: Value, result: Value) {
    write_frame(writer, &json!({ "jsonrpc": "2.0", "id": id, "result": result }));
}

fn send_error(writer: &StdoutWriter, id: Value, code: i64, message: impl Into<String>) {
    write_frame(
        writer,
        &json!({
            "jsonrpc": "2.0",
            "id": id,
            "error": { "code": code, "message": message.into() }
        }),
    );
}

fn emit_progress(writer: &StdoutWriter, token: Option<&Value>, progress: f64, total: Option<f64>, message: Option<&str>) {
    let Some(token) = token else { return };
    let mut params = serde_json::Map::new();
    params.insert("progressToken".into(), token.clone());
    params.insert("progress".into(), json!(progress));
    if let Some(t) = total {
        params.insert("total".into(), json!(t));
    }
    if let Some(m) = message {
        params.insert("message".into(), json!(m));
    }
    write_frame(
        writer,
        &json!({
            "jsonrpc": "2.0",
            "method": "notifications/progress",
            "params": Value::Object(params),
        }),
    );
}

pub fn run_stdio() -> Result<()> {
    let writer: StdoutWriter = Arc::new(Mutex::new(BufWriter::new(io::stdout())));
    let cancel_map: CancelMap = Arc::new(Mutex::new(HashMap::new()));
    let (tx, rx) = mpsc::channel::<QueuedMessage>();

    let reader_writer = writer.clone();
    let reader_cancels = cancel_map.clone();
    let reader_handle = std::thread::spawn(move || {
        let stdin = io::stdin();
        for line_res in stdin.lock().lines() {
            let Ok(line) = line_res else { break };
            let trimmed = line.trim();
            if trimmed.is_empty() {
                continue;
            }
            let msg: Value = match serde_json::from_str(trimmed) {
                Ok(v) => v,
                Err(e) => {
                    send_error(&reader_writer, Value::Null, -32700, format!("Parse error: {e}"));
                    continue;
                }
            };
            if msg.get("method").and_then(Value::as_str) == Some("notifications/cancelled") {
                if let Some(req_id) = msg.pointer("/params/requestId")
                    && let Ok(key) = serde_json::to_string(req_id)
                    && let Some(flag) = reader_cancels.lock().unwrap().get(&key)
                {
                    flag.store(true, Ordering::Relaxed);
                }
                continue;
            }

            let id = msg.get("id").filter(|v| !v.is_null());
            let (id_key, cancel) = if let Some(id_val) = id {
                let key = serde_json::to_string(id_val).ok();
                let flag = Arc::new(AtomicBool::new(false));
                if let Some(k) = &key {
                    reader_cancels.lock().unwrap().insert(k.clone(), flag.clone());
                }
                (key, Some(flag))
            } else {
                (None, None)
            };

            if tx.send(QueuedMessage { msg, id_key, cancel }).is_err() {
                break;
            }
        }
    });

    let mut state = ServerState::new();
    while let Ok(item) = rx.recv() {
        let cancel = item.cancel.unwrap_or_else(|| Arc::new(AtomicBool::new(false)));
        handle_message(&mut state, &writer, item.msg, &cancel);
        if let Some(k) = item.id_key {
            cancel_map.lock().unwrap().remove(&k);
        }
    }

    let _ = reader_handle.join();
    Ok(())
}

fn handle_message(state: &mut ServerState, writer: &StdoutWriter, msg: Value, cancel: &AtomicBool) {
    let id = msg.get("id").cloned().filter(|v| !v.is_null());
    let Some(method) = msg.get("method").and_then(Value::as_str) else {
        if let Some(id) = id {
            send_error(writer, id, -32600, "Invalid Request: missing method");
        }
        return;
    };
    let params = msg.get("params").cloned().unwrap_or_else(|| json!({}));

    if id.is_none() {
        // Notification — no response expected.
        return;
    }
    let id = id.unwrap();

    match method {
        "initialize" => {
            let requested = params.get("protocolVersion").and_then(Value::as_str).unwrap_or(DEFAULT_VERSION);
            let negotiated = if SUPPORTED_VERSIONS.contains(&requested) {
                requested
            } else {
                DEFAULT_VERSION
            };
            send_result(
                writer,
                id,
                json!({
                    "protocolVersion": negotiated,
                    "capabilities": {
                        "tools": { "listChanged": false },
                        "resources": { "subscribe": false, "listChanged": false },
                        "prompts": { "listChanged": false }
                    },
                    "serverInfo": {
                        "name": "soloveyko",
                        "version": env!("CARGO_PKG_VERSION")
                    },
                    "instructions": concat!(
                        "Soloveyko turns plain or LRC lyrics into word-synced Apple Music TTML using local AI alignment. ",
                        "Call `system_info` and `list_models` to check installed models and hardware fit. ",
                        "When the user has the song's acapella or a track of only its adlibs, pass them as `vocals` and `adlibs`: they beat separating the vocals. ",
                        "For folders of songs, call `match_batch` first to inspect auto-paired and guessed matches, then `batch_sync`. ",
                        "To QA a synced song, pass `includeTranscript: true` to `sync_song` (or call `transcribe_audio`), check `lowConfidence` words, ",
                        "and refine with `realign_lines` or `edit_lyrics`. Emissions stay cached across calls for the last processed song."
                    )
                }),
            );
        }
        "ping" => send_result(writer, id, json!({})),
        "tools/list" => send_result(writer, id, json!({ "tools": tool_definitions() })),
        "tools/call" => handle_tool_call(state, writer, id, &params, cancel),
        "resources/list" => send_result(
            writer,
            id,
            json!({
                "resources": [
                    {
                        "uri": "soloveyko://system",
                        "name": "System & Hardware Info",
                        "description": "Detected OS, CPU threads, RAM, GPUs, ONNX Runtime backend, and model recommendations.",
                        "mimeType": "application/json"
                    },
                    {
                        "uri": "soloveyko://models",
                        "name": "Model Catalog",
                        "description": "All aligner and vocal separator models with install status, sizes, and hardware fit.",
                        "mimeType": "application/json"
                    },
                    {
                        "uri": "soloveyko://cache",
                        "name": "Pipeline Cache Status",
                        "description": "Whether the alignment pipeline is warm and which audio/model emissions are currently cached.",
                        "mimeType": "application/json"
                    }
                ]
            }),
        ),
        "resources/read" => {
            let Some(uri) = params.get("uri").and_then(Value::as_str) else {
                send_error(writer, id, -32602, "Missing resource uri");
                return;
            };
            let content = match uri {
                "soloveyko://system" => serde_json::to_string_pretty(&json!({
                    "system": state.system,
                    "modelsDir": models::models_dir(),
                    "recommendedAligner": state.system.recommended(Role::Aligner),
                    "recommendedSeparator": state.system.recommended(Role::Separator),
                })),
                "soloveyko://models" => serde_json::to_string_pretty(&build_model_entries(&state.system)),
                "soloveyko://cache" => serde_json::to_string_pretty(&json!({
                    "warm": state.pipeline.is_some(),
                    "cached": state.cached,
                })),
                _ => {
                    send_error(writer, id, -32602, format!("Unknown resource URI: {uri}"));
                    return;
                }
            };
            match content {
                Ok(text) => send_result(
                    writer,
                    id,
                    json!({ "contents": [{ "uri": uri, "mimeType": "application/json", "text": text }] }),
                ),
                Err(e) => send_error(writer, id, -32603, format!("Serialization failed: {e}")),
            }
        }
        "prompts/list" => send_result(
            writer,
            id,
            json!({
                "prompts": [
                    {
                        "name": "batch-sync-folder",
                        "description": "Discover, review, batch-align, and QA a folder of audio and lyrics files.",
                        "arguments": [
                            { "name": "folder", "description": "Folder containing audio and/or lyrics files", "required": true },
                            { "name": "language", "description": "BCP-47 language code (default en)", "required": false },
                            { "name": "outDir", "description": "Optional output folder for TTML files", "required": false }
                        ]
                    },
                    {
                        "name": "sync-and-qa-song",
                        "description": "Align a single song, compare against the model transcript, and refine flagged lines.",
                        "arguments": [
                            { "name": "audio", "description": "Path to the audio file", "required": true },
                            { "name": "lyrics", "description": "Path to the lyrics file", "required": true },
                            { "name": "language", "description": "BCP-47 language code (default en)", "required": false }
                        ]
                    }
                ]
            }),
        ),
        "prompts/get" => {
            let Some(name) = params.get("name").and_then(Value::as_str) else {
                send_error(writer, id, -32602, "Missing prompt name");
                return;
            };
            let args = params.get("arguments").cloned().unwrap_or_else(|| json!({}));
            match name {
                "batch-sync-folder" => {
                    let folder = args.get("folder").and_then(Value::as_str).unwrap_or("<folder>");
                    let lang = args.get("language").and_then(Value::as_str).unwrap_or("en");
                    let out_dir = args.get("outDir").and_then(Value::as_str);
                    let out_note = out_dir.map_or("next to each audio file".to_string(), |d| format!("into `{d}`"));
                    send_result(
                        writer,
                        id,
                        json!({
                            "description": "Workflow for batch-syncing a folder of songs into word-timed Apple Music TTML",
                            "messages": [{
                                "role": "user",
                                "content": {
                                    "type": "text",
                                    "text": format!(
                                        "Batch-sync the songs in `{folder}` (language `{lang}`), saving TTML {out_note}:\n\
                                        1. Call `list_models` to confirm the recommended aligner and separator are installed.\n\
                                        2. Call `match_batch` with paths `[\"{folder}\"]` to inspect auto-paired tracks, guessed pairs, and unpaired files.\n\
                                        3. If any pairs are guessed or missing, confirm or override them via explicit `pairs` in `batch_sync`.\n\
                                        4. Run `batch_sync` with `includeTranscript: true`.\n\
                                        5. Summarize synced/skipped/failed songs and inspect any `lowConfidence` words or `unmatched` tracks."
                                    )
                                }
                            }]
                        }),
                    );
                }
                "sync-and-qa-song" => {
                    let audio = args.get("audio").and_then(Value::as_str).unwrap_or("<audio>");
                    let lyrics = args.get("lyrics").and_then(Value::as_str).unwrap_or("<lyrics>");
                    let lang = args.get("language").and_then(Value::as_str).unwrap_or("en");
                    send_result(
                        writer,
                        id,
                        json!({
                            "description": "Workflow for aligning and QA-checking a single song",
                            "messages": [{
                                "role": "user",
                                "content": {
                                    "type": "text",
                                    "text": format!(
                                        "Align `{audio}` with `{lyrics}` (language `{lang}`) and QA the result:\n\
                                        1. Call `sync_song` with `includeTranscript: true`.\n\
                                        2. Inspect `report.lowConfidence` and compare flagged words against the greedy `transcript`.\n\
                                        3. Call `inspect_lyrics` on the generated TTML to verify zero overlaps and full coverage.\n\
                                        4. If lines have typos or mistimed passages, fix text/timings with `edit_lyrics` or `realign_lines` (which reuses cached emissions)."
                                    )
                                }
                            }]
                        }),
                    );
                }
                _ => send_error(writer, id, -32602, format!("Unknown prompt: {name}")),
            }
        }
        _ => send_error(writer, id, -32601, format!("Method not found: {method}")),
    }
}

fn handle_tool_call(state: &mut ServerState, writer: &StdoutWriter, id: Value, params: &Value, cancel: &AtomicBool) {
    let Some(name) = params.get("name").and_then(Value::as_str) else {
        send_error(writer, id, -32602, "Missing tool name");
        return;
    };
    let args = params.get("arguments").cloned().unwrap_or_else(|| json!({}));
    let token = params.pointer("/_meta/progressToken").cloned();

    let known = matches!(
        name,
        "system_info"
            | "list_models"
            | "add_model"
            | "download_model"
            | "delete_model"
            | "match_batch"
            | "sync_song"
            | "batch_sync"
            | "inspect_lyrics"
            | "realign_lines"
            | "edit_lyrics"
            | "transcribe_audio"
            | "convert_lyrics"
    );
    if !known {
        send_error(writer, id, -32602, format!("Unknown tool: {name}"));
        return;
    }

    let result = dispatch_tool(state, writer, name, args, token.as_ref(), cancel);
    match result {
        Ok(val) => {
            let text = serde_json::to_string_pretty(&val).unwrap_or_else(|_| val.to_string());
            send_result(writer, id, json!({ "content": [{ "type": "text", "text": text }], "isError": false }));
        }
        Err(e) => {
            send_result(
                writer,
                id,
                json!({ "content": [{ "type": "text", "text": format!("{e:#}") }], "isError": true }),
            );
        }
    }
}

fn deserialize_optional_nullable<'de, D>(deserializer: D) -> Result<Option<Option<String>>, D::Error>
where
    D: serde::Deserializer<'de>,
{
    Deserialize::deserialize(deserializer).map(Some)
}

fn default_true() -> bool {
    true
}

fn sep_override(opt: Option<Option<String>>) -> Option<Option<String>> {
    opt.map(|inner| inner.filter(|s| !s.eq_ignore_ascii_case("none")))
}

fn stage_label(stage: Stage) -> &'static str {
    match stage {
        Stage::LoadingModel => "loading-model",
        Stage::Decoding => "decoding",
        Stage::Separating => "separating",
        Stage::Analyzing => "analyzing",
        Stage::Transcribing => "transcribing",
        Stage::Aligning => "aligning",
    }
}

fn dispatch_tool(
    state: &mut ServerState,
    writer: &StdoutWriter,
    name: &str,
    args: Value,
    token: Option<&Value>,
    cancel: &AtomicBool,
) -> Result<Value> {
    match name {
        "system_info" => Ok(json!({
            "system": state.system,
            "modelsDir": models::models_dir(),
            "recommendedAligner": state.system.recommended(Role::Aligner),
            "recommendedSeparator": state.system.recommended(Role::Separator),
        })),
        "list_models" => Ok(json!({
            "modelsDir": models::models_dir(),
            "models": build_model_entries(&state.system),
        })),
        "download_model" => {
            #[derive(Deserialize)]
            #[serde(rename_all = "camelCase")]
            struct P {
                id: Option<String>,
                #[serde(default)]
                recommended: bool,
            }
            let p: P = serde_json::from_value(args)?;
            let mut ids = Vec::new();
            if let Some(id) = p.id {
                ids.push(id);
            }
            if p.recommended {
                if let Some(a) = state.system.recommended(Role::Aligner) {
                    ids.push(a.to_string());
                }
                if let Some(s) = state.system.recommended(Role::Separator) {
                    ids.push(s.to_string());
                }
            }
            if ids.is_empty() {
                bail!("provide `id` or set `recommended: true`");
            }
            let found: Vec<_> = ids.iter().map(|id| models::get(id).with_context(|| format!("unknown model '{id}'"))).collect::<Result<_>>()?;
            Ok(json!({ "downloaded": download_models(&found, writer, token, cancel)? }))
        }
        "add_model" => {
            #[derive(Deserialize)]
            struct P {
                source: String,
                #[serde(default = "default_true")]
                download: bool,
            }
            let p: P = serde_json::from_value(args)?;
            emit_progress(writer, token, 0.0, Some(1.0), Some("checking the model"));
            let m = hub::add(&p.source)?;
            if p.download {
                download_models(&[m], writer, token, cancel)?;
            }
            Ok(json!({ "added": build_model_entries(&state.system).into_iter().find(|e| e.id == m.id) }))
        }
        "delete_model" => {
            #[derive(Deserialize)]
            struct P {
                id: String,
            }
            let p: P = serde_json::from_value(args)?;
            let m = models::get(&p.id).with_context(|| format!("unknown model '{}'", p.id))?;
            m.delete()?;
            Ok(json!({ "deleted": m.id, "installed": m.installed() }))
        }
        "match_batch" => {
            #[derive(Deserialize)]
            #[serde(rename_all = "camelCase")]
            struct P {
                paths: Vec<PathBuf>,
                max_depth: Option<usize>,
            }
            let p: P = serde_json::from_value(args)?;
            let disc = discover_pairs(&p.paths, p.max_depth.unwrap_or(DEFAULT_MAX_DEPTH));
            Ok(serde_json::to_value(disc)?)
        }
        "sync_song" => {
            #[derive(Deserialize)]
            #[serde(rename_all = "camelCase")]
            struct P {
                audio: PathBuf,
                lyrics_path: Option<PathBuf>,
                lyrics_text: Option<String>,
                lyrics_file_name: Option<String>,
                output_path: Option<PathBuf>,
                #[serde(default = "default_true")]
                write_file: bool,
                format: Option<SyncOutputFormat>,
                language: Option<String>,
                aligner_id: Option<String>,
                #[serde(default, deserialize_with = "deserialize_optional_nullable")]
                separator_id: Option<Option<String>>,
                #[serde(flatten)]
                stems: Stems,
                #[serde(default)]
                overwrite: bool,
                #[serde(default)]
                dry_run: bool,
                #[serde(default)]
                include_transcript: bool,
                #[serde(default)]
                include_words: bool,
                info: Option<SongInfoPatch>,
            }
            let p: P = serde_json::from_value(args)?;
            let format = p.format.unwrap_or(SyncOutputFormat::Ttml);
            let sep = sep_override(p.separator_id);
            let sep_ref: Option<Option<&str>> = p.stems.separator(sep.as_ref().map(|o| o.as_deref()));
            let (aligners, separator_id) =
                resolve_models_with(&state.system, p.aligner_id.as_deref(), sep_ref, !p.dry_run)?;

            let source = if let Some(lp) = p.lyrics_path {
                SyncSource::File(lp)
            } else if let Some(text) = p.lyrics_text {
                SyncSource::Inline { text, file_name: p.lyrics_file_name }
            } else if let Some(adj) = find_adjacent_lyrics(&p.audio) {
                SyncSource::File(adj)
            } else {
                bail!("no lyricsPath/lyricsText provided and no matching lyrics file found next to {}", p.audio.display());
            };

            let mut default_out = output_path(&p.audio, None);
            let ext = match format {
                SyncOutputFormat::Ttml => "ttml",
                SyncOutputFormat::Lrc | SyncOutputFormat::EnhancedLrc => "lrc",
                SyncOutputFormat::Json => "json",
            };
            default_out.set_extension(ext);
            let out = if p.write_file { p.output_path.or(Some(default_out)) } else { None };

            let opts = SyncOptions {
                format,
                language: p.language.unwrap_or_else(|| "en".to_string()),
                aligners: aligners.clone(),
                separator_id: separator_id.clone(),
                stems: p.stems.clone(),
                overwrite: p.overwrite,
                dry_run: p.dry_run,
                include_transcript: p.include_transcript,
                include_words: p.include_words,
                info_patch: p.info,
            };

            let mut last = Instant::now();
            let mut last_stage: Option<Stage> = None;
            let res = {
                let pipeline = state.pipeline()?;
                batch::sync_song(
                    pipeline,
                    &p.audio,
                    &source,
                    out.as_deref(),
                    &opts,
                    cancel,
                    &mut |stage, progress| {
                        if Some(stage) != last_stage || last.elapsed().as_millis() >= 200 || progress >= 1.0 {
                            last_stage = Some(stage);
                            last = Instant::now();
                            emit_progress(
                                writer,
                                token,
                                progress as f64,
                                Some(1.0),
                                Some(&format!("{}: {} ({:.0}%)", base_name(&p.audio), stage_label(stage), progress * 100.0)),
                            );
                        }
                    },
                )?
            };
            if !p.dry_run && !res.skipped {
                state.update_cache_info(&p.audio, &aligners, &separator_id, &p.stems);
            }
            Ok(serde_json::to_value(res)?)
        }
        "batch_sync" => {
            #[derive(Deserialize)]
            #[serde(rename_all = "camelCase")]
            struct PairArg {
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
            struct P {
                #[serde(default)]
                paths: Vec<PathBuf>,
                #[serde(default)]
                pairs: Vec<PairArg>,
                out_dir: Option<PathBuf>,
                #[serde(default)]
                overwrite: bool,
                #[serde(default)]
                skip_guessed: bool,
                #[serde(default)]
                fail_fast: bool,
                #[serde(default)]
                dry_run: bool,
                max_depth: Option<usize>,
                language: Option<String>,
                aligner_id: Option<String>,
                #[serde(default, deserialize_with = "deserialize_optional_nullable")]
                separator_id: Option<Option<String>>,
                #[serde(default)]
                include_transcript: bool,
            }
            let p: P = serde_json::from_value(args)?;
            if p.paths.is_empty() && p.pairs.is_empty() {
                bail!("provide `paths` or explicit `pairs`");
            }
            let mut jobs: Vec<BatchJob> = Vec::new();
            for item in p.pairs {
                let out = item.output.unwrap_or_else(|| output_path(&item.audio, p.out_dir.as_deref()));
                let mut patch = item.info.unwrap_or_default();
                if item.songwriters.is_some() {
                    patch.songwriters = item.songwriters;
                }
                jobs.push(BatchJob {
                    audio: item.audio,
                    lyrics: item.lyrics,
                    guessed: item.guessed,
                    output: out,
                    language: item.language,
                    info_patch: (!patch.is_empty()).then_some(patch),
                    stems: item.stems,
                });
            }
            if !p.paths.is_empty() {
                let disc = discover_pairs(&p.paths, p.max_depth.unwrap_or(DEFAULT_MAX_DEPTH));
                for pair in disc.pairs {
                    let out = output_path(&pair.audio, p.out_dir.as_deref());
                    jobs.push(BatchJob {
                        audio: pair.audio,
                        lyrics: pair.lyrics,
                        guessed: pair.guessed,
                        output: out,
                        language: None,
                        info_patch: None,
                        stems: pair.stems,
                    });
                }
            }

            let sep = sep_override(p.separator_id);
            let mut sep_ref: Option<Option<&str>> = sep.as_ref().map(|o| o.as_deref());
            if !jobs.is_empty() && jobs.iter().all(|j| j.stems.vocals.is_some()) {
                sep_ref = Some(None);
            }
            let (aligners, separator_id) =
                resolve_models_with(&state.system, p.aligner_id.as_deref(), sep_ref, !p.dry_run)?;

            let opts = BatchOptions {
                default_language: p.language.unwrap_or_else(|| "en".to_string()),
                aligners: aligners.clone(),
                separator_id: separator_id.clone(),
                overwrite: p.overwrite,
                skip_guessed: p.skip_guessed,
                fail_fast: p.fail_fast,
                dry_run: p.dry_run,
                include_transcript: p.include_transcript,
            };

            let total_jobs = jobs.len().max(1);
            let mut last = Instant::now();
            let mut last_song: Option<usize> = None;
            let report = {
                let pipeline = state.pipeline()?;
                batch::batch_sync(pipeline, &jobs, &opts, cancel, &mut |ev| match ev {
                    BatchEvent::SongStarted { index, total, audio, .. } => {
                        emit_progress(
                            writer,
                            token,
                            index as f64 / total.max(1) as f64,
                            Some(1.0),
                            Some(&format!("[{}/{}] {}", index + 1, total, base_name(&audio))),
                        );
                    }
                    BatchEvent::SongStage { index, audio, stage, progress } => {
                        if last.elapsed().as_millis() >= 250 || progress >= 1.0 {
                            last = Instant::now();
                            let frac = (index as f64 + progress as f64) / total_jobs as f64;
                            emit_progress(
                                writer,
                                token,
                                frac,
                                Some(1.0),
                                Some(&format!("[{}/{}] {}: {}", index + 1, total_jobs, base_name(&audio), stage_label(stage))),
                            );
                        }
                    }
                    BatchEvent::SongFinished { index, result } => {
                        if result.status == batch::BatchSongStatus::Synced {
                            last_song = Some(index);
                        }
                    }
                    BatchEvent::Finished { .. } => {
                        emit_progress(writer, token, 1.0, Some(1.0), Some("batch complete"));
                    }
                    _ => {}
                })
            };
            if let Some(job) = last_song.map(|i| &jobs[i]) {
                state.update_cache_info(&job.audio, &aligners, &separator_id, &job.stems);
            }
            Ok(serde_json::to_value(report)?)
        }
        "inspect_lyrics" => {
            #[derive(Deserialize)]
            #[serde(rename_all = "camelCase")]
            struct P {
                path: Option<PathBuf>,
                text: Option<String>,
                file_name: Option<String>,
                #[serde(default)]
                language: String,
                #[serde(default)]
                include_words: bool,
            }
            let p: P = serde_json::from_value(args)?;
            let (raw, fname) = match (p.path, p.text) {
                (Some(path), _) => (fs::read_to_string(&path).with_context(|| format!("reading {}", path.display()))?, Some(base_name(&path))),
                (None, Some(text)) => (text, p.file_name),
                (None, None) => bail!("provide `path` or `text`"),
            };
            let (doc, format) = lyrics::parse_lyrics(&raw, &p.language, fname.as_deref())?;
            let insp = ops::inspect_doc(&doc, Some(format));
            Ok(json!({
                "inspection": insp,
                "doc": p.include_words.then_some(doc),
            }))
        }
        "realign_lines" => {
            #[derive(Deserialize)]
            #[serde(rename_all = "camelCase")]
            struct P {
                audio: PathBuf,
                lyrics_path: PathBuf,
                output_path: Option<PathBuf>,
                line_ids: Vec<String>,
                from: Option<f64>,
                to: Option<f64>,
                language: Option<String>,
                aligner_id: Option<String>,
                #[serde(default, deserialize_with = "deserialize_optional_nullable")]
                separator_id: Option<Option<String>>,
                #[serde(flatten)]
                stems: Stems,
                #[serde(default)]
                dry_run: bool,
            }
            let p: P = serde_json::from_value(args)?;
            let explicit_range = match (p.from, p.to) {
                (Some(f), Some(t)) => Some((f, t)),
                (None, None) => None,
                _ => bail!("provide both `from` and `to`, or omit both"),
            };
            let sep = sep_override(p.separator_id);
            let sep_ref: Option<Option<&str>> = p.stems.separator(sep.as_ref().map(|o| o.as_deref()));
            let (aligners, separator_id) =
                resolve_models_with(&state.system, p.aligner_id.as_deref(), sep_ref, !p.dry_run)?;
            let output = if p.dry_run {
                None
            } else {
                Some(p.output_path.unwrap_or_else(|| p.lyrics_path.clone()))
            };

            let mut last = Instant::now();
            let realign_opts = RealignOptions {
                line_ids: p.line_ids,
                language: p.language.unwrap_or_else(|| "en".to_string()),
                aligners: aligners.clone(),
                separator_id: separator_id.clone(),
                stems: p.stems.clone(),
                explicit_range,
                dry_run: p.dry_run,
            };
            let res = {
                let pipeline = state.pipeline()?;
                batch::realign_song(
                    pipeline,
                    &p.audio,
                    &p.lyrics_path,
                    output.as_deref(),
                    &realign_opts,
                    cancel,
                    &mut |stage, progress| {
                        if last.elapsed().as_millis() >= 200 || progress >= 1.0 {
                            last = Instant::now();
                            emit_progress(writer, token, progress as f64, Some(1.0), Some(stage_label(stage)));
                        }
                    },
                )?
            };
            if !p.dry_run {
                state.update_cache_info(&p.audio, &aligners, &separator_id, &p.stems);
            }
            Ok(serde_json::to_value(res)?)
        }
        "edit_lyrics" => {
            #[derive(Deserialize)]
            #[serde(rename_all = "camelCase")]
            struct P {
                path: Option<PathBuf>,
                text: Option<String>,
                file_name: Option<String>,
                output_path: Option<PathBuf>,
                ops: Vec<EditOp>,
            }
            let p: P = serde_json::from_value(args)?;
            let (raw, fname, default_out) = match (p.path, p.text) {
                (Some(path), _) => {
                    let s = fs::read_to_string(&path).with_context(|| format!("reading {}", path.display()))?;
                    let b = base_name(&path);
                    (s, Some(b), Some(path))
                }
                (None, Some(text)) => (text, p.file_name, None),
                (None, None) => bail!("provide `path` or `text`"),
            };
            let (mut doc, format) = lyrics::parse_lyrics(&raw, "", fname.as_deref())?;
            let applied = ops::apply_edits(&mut doc, &p.ops)?;
            let insp = ops::inspect_doc(&doc, Some(format));
            let out_target = p.output_path.or(default_out);
            let rendered = match out_target.as_deref().and_then(|x| x.extension()).and_then(|e| e.to_str()) {
                Some(ext) if ext.eq_ignore_ascii_case("lrc") => to_lrc(&doc, doc.timing == Timing::Word),
                Some(ext) if ext.eq_ignore_ascii_case("txt") => to_plain_text(&doc),
                Some(ext) if ext.eq_ignore_ascii_case("json") => serde_json::to_string_pretty(&doc)?,
                _ => serialize_ttml(&doc),
            };
            if let Some(out) = &out_target {
                atomic_write_text(out, &rendered)?;
            }
            Ok(json!({
                "applied": applied,
                "output": out_target,
                "inspection": insp,
                "rendered": out_target.is_none().then_some(rendered),
            }))
        }
        "transcribe_audio" => {
            #[derive(Deserialize)]
            #[serde(rename_all = "camelCase")]
            struct P {
                audio: PathBuf,
                aligner_id: Option<String>,
                #[serde(default, deserialize_with = "deserialize_optional_nullable")]
                separator_id: Option<Option<String>>,
                vocals: Option<PathBuf>,
            }
            let p: P = serde_json::from_value(args)?;
            if !p.audio.exists() {
                bail!("audio file does not exist: {}", p.audio.display());
            }
            let stems = Stems { vocals: p.vocals, adlibs: None };
            let sep = sep_override(p.separator_id);
            let sep_ref: Option<Option<&str>> = stems.separator(sep.as_ref().map(|o| o.as_deref()));
            let (aligners, separator_id) = resolve_models_with(&state.system, p.aligner_id.as_deref(), sep_ref, true)?;
            let req = Request {
                audio: p.audio.clone(),
                aligners: aligners.clone(),
                separator: separator_id.clone(),
                stems: stems.clone(),
            };
            let mut last = Instant::now();
            let (duration, notices, transcript) = {
                let pipeline = state.pipeline()?;
                let em_res = pipeline
                    .emissions(&req, cancel, &mut |stage, progress| {
                        if last.elapsed().as_millis() >= 200 || progress >= 1.0 {
                            last = Instant::now();
                            emit_progress(writer, token, progress as f64, Some(1.0), Some(stage_label(stage)));
                        }
                    })
                    .map(|e| e.duration());
                let notices = pipeline.take_notices();
                let dur = em_res?;
                (dur, notices, pipeline.transcript().unwrap_or_default())
            };
            state.update_cache_info(&p.audio, &aligners, &separator_id, &stems);
            Ok(json!({
                "audio": p.audio,
                "alignerId": aligners.join(","),
                "separatorId": separator_id,
                "duration": duration,
                "notices": notices,
                "transcript": transcript,
            }))
        }
        "convert_lyrics" => {
            #[derive(Deserialize)]
            #[serde(rename_all = "kebab-case")]
            enum TargetFmt {
                Ttml,
                Plain,
                Lrc,
                EnhancedLrc,
                Json,
            }
            #[derive(Deserialize)]
            #[serde(rename_all = "camelCase")]
            struct P {
                path: Option<PathBuf>,
                text: Option<String>,
                file_name: Option<String>,
                output_path: Option<PathBuf>,
                to: TargetFmt,
                #[serde(default)]
                language: String,
            }
            let p: P = serde_json::from_value(args)?;
            let (raw, fname) = match (p.path, p.text) {
                (Some(path), _) => (fs::read_to_string(&path).with_context(|| format!("reading {}", path.display()))?, Some(base_name(&path))),
                (None, Some(text)) => (text, p.file_name),
                (None, None) => bail!("provide `path` or `text`"),
            };
            let (doc, from_fmt) = lyrics::parse_lyrics(&raw, &p.language, fname.as_deref())?;
            let rendered = match p.to {
                TargetFmt::Ttml => serialize_ttml(&doc),
                TargetFmt::Plain => to_plain_text(&doc),
                TargetFmt::Lrc => to_lrc(&doc, false),
                TargetFmt::EnhancedLrc => to_lrc(&doc, true),
                TargetFmt::Json => serde_json::to_string_pretty(&doc)?,
            };
            if let Some(out) = &p.output_path {
                atomic_write_text(out, &rendered)?;
            }
            Ok(json!({
                "fromFormat": from_fmt,
                "output": p.output_path,
                "rendered": p.output_path.is_none().then_some(rendered),
            }))
        }
        _ => bail!("unknown tool: {name}"),
    }
}

fn download_models(
    found: &[&'static Model],
    writer: &StdoutWriter,
    token: Option<&Value>,
    cancel: &AtomicBool,
) -> Result<Vec<Value>> {
    let mut out = Vec::new();
    for (idx, m) in found.iter().enumerate() {
        let mut last = Instant::now();
        m.download(cancel, &mut |done, total| {
            if last.elapsed().as_millis() >= 250 || done == total {
                last = Instant::now();
                let frac = (idx as f64 + done as f64 / total.max(1) as f64) / found.len() as f64;
                emit_progress(writer, token, frac, Some(1.0), Some(&format!("downloading {}: {}%", m.id, done * 100 / total.max(1))));
            }
        })?;
        out.push(json!({ "id": m.id, "name": m.name, "installed": m.installed() }));
    }
    Ok(out)
}

fn tool_definitions() -> Value {
    json!([
        {
            "name": "system_info",
            "description": "Detect OS, RAM, CPU threads, GPUs, ONNX Runtime backend, models directory, and recommended aligner/separator models.",
            "inputSchema": { "type": "object", "properties": {}, "additionalProperties": false },
            "annotations": { "readOnlyHint": true, "idempotentHint": true }
        },
        {
            "name": "list_models",
            "description": "List all aligner and vocal separator models, from the catalog and added by the user, with download size, VRAM/RAM requirements, installed status, and hardware fit.",
            "inputSchema": { "type": "object", "properties": {}, "additionalProperties": false },
            "annotations": { "readOnlyHint": true, "idempotentHint": true }
        },
        {
            "name": "download_model",
            "description": "Download a model by ID (or set `recommended: true` to download recommended aligner + separator). Resumable and SHA-256 verified.",
            "inputSchema": {
                "type": "object",
                "properties": {
                    "id": { "type": "string", "description": "Model id from `list_models` (e.g. omni-1b, omni-300m, mdx-voc-ft, bs-roformer)" },
                    "recommended": { "type": "boolean", "description": "If true, download the recommended aligner and separator for this machine" }
                },
                "additionalProperties": false
            },
            "annotations": { "readOnlyHint": false, "destructiveHint": false, "openWorldHint": true }
        },
        {
            "name": "add_model",
            "description": "Add a model that isn't in the catalog and download it. Reads its headers first and refuses models that can't run. Aligners must be CTC speech models that write single characters (wav2vec 2.0, HuBERT, w2v-BERT, or an ONNX export); separators must be ONNX exports of MDX-Net or RoFormer models. The returned id works as `alignerId` or `separatorId`.",
            "inputSchema": {
                "type": "object",
                "properties": {
                    "source": { "type": "string", "description": "Hugging Face model (owner/name), Hugging Face or ModelScope link to a model, folder or file, direct https link to an .onnx file, or absolute path to a file or folder" },
                    "download": { "type": "boolean", "description": "Download it right away (default true)" }
                },
                "required": ["source"],
                "additionalProperties": false
            },
            "annotations": { "readOnlyHint": false, "destructiveHint": false, "openWorldHint": true }
        },
        {
            "name": "delete_model",
            "description": "Delete a downloaded model directory from disk. A model added with `add_model` also leaves the list.",
            "inputSchema": {
                "type": "object",
                "properties": { "id": { "type": "string", "description": "Model id to delete" } },
                "required": ["id"],
                "additionalProperties": false
            },
            "annotations": { "readOnlyHint": false, "destructiveHint": true }
        },
        {
            "name": "match_batch",
            "description": "Scan files and folders and pair audio files with lyrics files using Soloveyko's name matcher (flags fuzzy guesses, lists unmatched audio and unpaired lyrics). Files named like `Song (Acapella).wav` or `Song (Adlibs).wav` become the `vocals` and `adlibs` of `Song`.",
            "inputSchema": {
                "type": "object",
                "properties": {
                    "paths": { "type": "array", "items": { "type": "string" }, "minItems": 1 },
                    "maxDepth": { "type": "integer", "minimum": 0 }
                },
                "required": ["paths"],
                "additionalProperties": false
            },
            "annotations": { "readOnlyHint": true, "idempotentHint": true }
        },
        {
            "name": "sync_song",
            "description": "Word-sync one audio file against lyrics (file path, inline text, or adjacent matching file) and write Apple Music TTML (or LRC/JSON). Caches emissions in the server.",
            "inputSchema": {
                "type": "object",
                "properties": {
                    "audio": { "type": "string", "description": "Path to audio file (mp3, flac, m4a, ogg, opus, wav)" },
                    "lyricsPath": { "type": "string", "description": "Path to plain text, LRC, or TTML lyrics file" },
                    "lyricsText": { "type": "string", "description": "Inline lyrics text (plain, LRC, or TTML)" },
                    "lyricsFileName": { "type": "string", "description": "Optional virtual filename hint when passing lyricsText" },
                    "outputPath": { "type": "string", "description": "Output path (defaults to <audio stem>.ttml next to audio)" },
                    "writeFile": { "type": "boolean", "description": "Whether to write outputPath to disk (default true; set false to only return rendered output)" },
                    "format": { "type": "string", "enum": ["ttml", "lrc", "enhanced-lrc", "json"] },
                    "language": { "type": "string", "description": "BCP-47 language code (default en)" },
                    "alignerId": { "type": "string", "description": "Aligner model id (defaults to machine recommendation)" },
                    "separatorId": { "type": ["string", "null"], "description": "Separator model id, or null / \"none\" to disable separation" },
                    "vocals": { "type": "string", "description": "Path to the song's own acapella, starting when the song does; used instead of separating the vocals" },
                    "adlibs": { "type": "string", "description": "Path to a track of only the adlibs, starting when the song does; (parenthesised) backing vocals are timed from it" },
                    "overwrite": { "type": "boolean" },
                    "dryRun": { "type": "boolean" },
                    "includeTranscript": { "type": "boolean", "description": "Include CTC greedy transcript of separated vocals for QA" },
                    "includeWords": { "type": "boolean", "description": "Include full parsed/timed LyricsDoc JSON in response" },
                    "info": {
                        "type": "object",
                        "properties": {
                            "title": { "type": "string" },
                            "artists": { "type": "array", "items": { "type": "string" } },
                            "album": { "type": "string" },
                            "isrc": { "type": "string" },
                            "songwriters": { "type": "array", "items": { "type": "string" } }
                        },
                        "additionalProperties": false
                    }
                },
                "required": ["audio"],
                "additionalProperties": false
            },
            "annotations": { "readOnlyHint": false, "destructiveHint": false }
        },
        {
            "name": "batch_sync",
            "description": "Batch-sync multiple songs from folders/paths and/or explicit audio-lyrics pairs into TTML files, keeping models warm across songs.",
            "inputSchema": {
                "type": "object",
                "properties": {
                    "paths": { "type": "array", "items": { "type": "string" } },
                    "pairs": {
                        "type": "array",
                        "items": {
                            "type": "object",
                            "properties": {
                                "audio": { "type": "string" },
                                "lyrics": { "type": ["string", "null"] },
                                "output": { "type": "string" },
                                "language": { "type": "string" },
                                "guessed": { "type": "boolean" },
                                "vocals": { "type": "string", "description": "Path to the song's own acapella, starting when the song does; used instead of separating the vocals" },
                                "adlibs": { "type": "string", "description": "Path to a track of only the adlibs, starting when the song does; (parenthesised) backing vocals are timed from it" },
                                "songwriters": { "type": "array", "items": { "type": "string" } },
                                "info": { "type": "object" }
                            },
                            "required": ["audio"]
                        }
                    },
                    "outDir": { "type": "string", "description": "Directory to write all TTML outputs into (defaults to next to each audio)" },
                    "overwrite": { "type": "boolean" },
                    "skipGuessed": { "type": "boolean" },
                    "failFast": { "type": "boolean" },
                    "dryRun": { "type": "boolean" },
                    "maxDepth": { "type": "integer", "minimum": 0 },
                    "language": { "type": "string" },
                    "alignerId": { "type": "string" },
                    "separatorId": { "type": ["string", "null"] },
                    "includeTranscript": { "type": "boolean" }
                },
                "additionalProperties": false
            },
            "annotations": { "readOnlyHint": false, "destructiveHint": false }
        },
        {
            "name": "inspect_lyrics",
            "description": "Inspect a plain, LRC, or TTML lyrics file or text: timing mode, duration, word counts, metadata, overlaps, and optionally full word timestamps.",
            "inputSchema": {
                "type": "object",
                "properties": {
                    "path": { "type": "string" },
                    "text": { "type": "string" },
                    "fileName": { "type": "string" },
                    "language": { "type": "string" },
                    "includeWords": { "type": "boolean" }
                },
                "additionalProperties": false
            },
            "annotations": { "readOnlyHint": true, "idempotentHint": true }
        },
        {
            "name": "realign_lines",
            "description": "Re-align specific line IDs (e.g. L3, L4) inside an existing lyrics/TTML file using inferred or explicit time bounds, reusing cached song emissions when warm.",
            "inputSchema": {
                "type": "object",
                "properties": {
                    "audio": { "type": "string" },
                    "lyricsPath": { "type": "string" },
                    "outputPath": { "type": "string", "description": "Defaults to overwriting lyricsPath" },
                    "lineIds": { "type": "array", "items": { "type": "string" }, "minItems": 1 },
                    "from": { "type": "number" },
                    "to": { "type": "number" },
                    "language": { "type": "string" },
                    "alignerId": { "type": "string" },
                    "separatorId": { "type": ["string", "null"] },
                    "vocals": { "type": "string", "description": "Path to the song's own acapella, starting when the song does; used instead of separating the vocals" },
                    "adlibs": { "type": "string", "description": "Path to a track of only the adlibs, starting when the song does; (parenthesised) backing vocals are timed from it" },
                    "dryRun": { "type": "boolean" }
                },
                "required": ["audio", "lyricsPath", "lineIds"],
                "additionalProperties": false
            },
            "annotations": { "readOnlyHint": false, "destructiveHint": false }
        },
        {
            "name": "edit_lyrics",
            "description": "Apply structured edits to a lyrics/TTML file (edit_line preserving aligned timings, set_song_info, offset, fill_gaps, snap_overlaps, set_word_time, split_line, merge_next, insert_line, delete_line, set_song_part, set_agent, set_language).",
            "inputSchema": {
                "type": "object",
                "properties": {
                    "path": { "type": "string" },
                    "text": { "type": "string" },
                    "fileName": { "type": "string" },
                    "outputPath": { "type": "string" },
                    "ops": {
                        "type": "array",
                        "items": {
                            "type": "object",
                            "properties": { "op": { "type": "string" } },
                            "required": ["op"]
                        }
                    }
                },
                "required": ["ops"],
                "additionalProperties": false
            },
            "annotations": { "readOnlyHint": false, "destructiveHint": false }
        },
        {
            "name": "transcribe_audio",
            "description": "Return the aligner's greedy CTC transcript of what it hears in the audio (after optional vocal separation). Reuses cached emissions when warm.",
            "inputSchema": {
                "type": "object",
                "properties": {
                    "audio": { "type": "string" },
                    "alignerId": { "type": "string" },
                    "separatorId": { "type": ["string", "null"] },
                    "vocals": { "type": "string", "description": "Path to the song's own acapella, starting when the song does; used instead of separating the vocals" }
                },
                "required": ["audio"],
                "additionalProperties": false
            },
            "annotations": { "readOnlyHint": true, "idempotentHint": true }
        },
        {
            "name": "convert_lyrics",
            "description": "Convert lyrics between plain text, LRC, enhanced LRC, Apple Music TTML, and JSON.",
            "inputSchema": {
                "type": "object",
                "properties": {
                    "path": { "type": "string" },
                    "text": { "type": "string" },
                    "fileName": { "type": "string" },
                    "outputPath": { "type": "string" },
                    "to": { "type": "string", "enum": ["ttml", "plain", "lrc", "enhanced-lrc", "json"] },
                    "language": { "type": "string" }
                },
                "required": ["to"],
                "additionalProperties": false
            },
            "annotations": { "readOnlyHint": false, "destructiveHint": false }
        }
    ])
}
