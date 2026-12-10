// Contract between the React UI and the Rust backend (Tauri commands and events).
// The Rust side (src-tauri/src/commands.rs) serializes these shapes with serde camelCase.

import type { Seconds } from "./lyrics/model";

export type ModelRole = "aligner" | "separator";

/** How well a model suits this machine. */
export type Fit = "recommended" | "good" | "slow" | "too-big";

export interface GpuInfo {
  name: string;
  vendor: "nvidia" | "amd" | "intel" | "apple" | "other";
  /** Dedicated VRAM, or the usable share of unified memory on Apple Silicon. Null when unknown. */
  vramMb: number | null;
  unifiedMemory: boolean;
}

export interface SystemInfo {
  os: "linux" | "windows" | "macos";
  ramMb: number;
  cpuThreads: number;
  gpus: GpuInfo[];
  /** The ONNX Runtime GPU backend this build uses: WebGPU on Linux, DirectML on Windows, CoreML on macOS. */
  gpuBackend: string;
  /** Plain-language summary of why the recommended models were picked. */
  recommendation: string;
}

export interface ModelEntry {
  id: string;
  name: string;
  role: ModelRole;
  description: string;
  downloadBytes: number;
  /** Approximate peak GPU memory while running. */
  vramMb: number;
  /** Approximate peak RAM when running on CPU. */
  ramMb: number;
  license: string;
  /** A short note such as "1,600+ languages" or "any". */
  languages: string;
  installed: boolean;
  fit: Fit;
  /** Why this fit was chosen, e.g. "Needs ~7.5 GB VRAM; you have 16 GB". */
  fitReason: string;
}

export interface DownloadProgress {
  id: string;
  downloaded: number;
  total: number;
}

export interface DownloadDone {
  id: string;
  error: string | null;
}

export interface AudioInfo {
  path: string;
  duration: Seconds;
  /** A WAV copy the webview can always play; pass through `convertFileSrc`. */
  playbackPath: string;
  /** Peak envelope, `peaksPerSecond` values per second, each 0..1. */
  peaks: number[];
  peaksPerSecond: number;
}

export interface SpectrogramInfo {
  /** Raw cells, frame-major, one byte each (0 silent, 255 loudest); pass through `convertFileSrc`. */
  dataPath: string;
  framesPerSecond: number;
  /** Log-spaced frequency bands per frame, lowest first. */
  bins: number;
  minHz: number;
  maxHz: number;
}

export interface AlignLine {
  id: string;
  words: string[];
  background: string[];
  /** The backing vocals are timed before the lead words, so they may start before the line does. */
  backgroundFirst: boolean;
}

export interface AlignRequest {
  /** The audio file to align against (any path `load_audio` accepts). */
  audio: string;
  lines: AlignLine[];
  alignerId: string;
  /** Null skips vocal separation. */
  separatorId: string | null;
  /** Restrict to a time range (re-aligning a few lines). Null aligns across the whole song. */
  range: { from: Seconds; to: Seconds } | null;
}

export interface WordTime {
  start: Seconds;
  end: Seconds;
  /** Mean log-probability per frame; closer to 0 is more confident. Below about -3 deserves a look. */
  confidence: number;
}

export interface AlignedLine {
  id: string;
  words: (WordTime | null)[];
  background: (WordTime | null)[];
}

export type AlignStage = "loading-model" | "decoding" | "separating" | "analyzing" | "aligning";

export interface AlignProgress {
  stage: AlignStage;
  /** 0..1 within the stage. */
  progress: number;
}

/** What a song link points to. */
export interface Track {
  title: string;
  artists: string[];
  duration: Seconds | null;
  /** "Artist - Title", safe as a file name. */
  name: string;
}

/** A YouTube upload: a search result, or the one picked for a Spotify track. */
export interface Video {
  url: string;
  title: string;
  channel: string;
  duration: Seconds;
  thumbnail: string | null;
}

export interface RemoteAudio {
  /** The downloaded file. Pass it to `load_audio` and `align`, then to `release_audio` once done. */
  path: string;
  track: Track;
  /** Set for Spotify links, whose audio comes from the YouTube upload with the same length. */
  matched: Video | null;
}

export type FetchStage = "finding" | "downloading";

export interface FetchProgress {
  stage: FetchStage;
  /** 0..1 within the stage. */
  progress: number;
}

export interface Commands {
  system_info: { args: Record<string, never>; result: SystemInfo };
  list_models: { args: Record<string, never>; result: ModelEntry[] };
  /** Resolves when the download finishes; progress arrives as `model-download-progress` events. */
  download_model: { args: { id: string }; result: void };
  cancel_download: { args: { id: string }; result: void };
  delete_model: { args: { id: string }; result: void };
  load_audio: { args: { path: string }; result: AudioInfo };
  load_spectrogram: { args: { path: string }; result: SpectrogramInfo };
  /** Progress arrives as `align-progress` events. Emissions are cached per audio + model + separator. */
  align: { args: { request: AlignRequest }; result: AlignedLine[] };
  cancel_align: { args: Record<string, never>; result: void };
  /** Files or folders passed via `soloveyko open ...`, consumed once on launch. */
  take_launch_paths: { args: Record<string, never>; result: string[] };
  mcp_integrations: { args: Record<string, never>; result: McpIntegrationsStatus };
  set_mcp_integration: { args: { client: McpClientId; enabled: boolean }; result: McpIntegrationsStatus };
  auto_enable_mcp: { args: Record<string, never>; result: AutoEnableMcpResult };
  /** Title, artists and length behind a Spotify track link or any link yt-dlp reads. */
  resolve_link: { args: { source: string }; result: Track };
  /** Up to ten YouTube results, live streams left out. */
  search_youtube: { args: { query: string }; result: Video[] };
  /** Downloads a link's audio with yt-dlp (a Spotify link's from the matching YouTube upload). Progress arrives as `fetch-progress` events. */
  fetch_audio: { args: { source: string }; result: RemoteAudio };
  cancel_fetch: { args: Record<string, never>; result: void };
  /** Deletes a song `fetch_audio` downloaded, with its playback copy and spectrogram. Does nothing for the user's own files. */
  release_audio: { args: { path: string }; result: void };
  /** Null when there is no newer public release, or in builds that can't update themselves. */
  check_update: { args: Record<string, never>; result: UpdateInfo | null };
  /** Downloads and installs the update found by `check_update`, then restarts the app. */
  install_update: { args: Record<string, never>; result: void };
}

export interface UpdateInfo {
  version: string;
  currentVersion: string;
  notes: string | null;
}

export interface UpdateProgress {
  downloaded: number;
  total: number | null;
}

/** Something the user should know about a run, e.g. a model fell back from the GPU to the CPU. */
export interface AlignNotice {
  message: string;
}

export type McpClientId = "claude-code" | "claude-desktop" | "codex";

export interface McpClientStatus {
  id: McpClientId;
  name: string;
  description: string;
  configPath: string;
  detected: boolean;
  enabled: boolean;
  outdated: boolean;
  configuredCommand: string | null;
  error: string | null;
}

export interface McpIntegrationsStatus {
  command: string;
  args: string[];
  clients: McpClientStatus[];
}

export interface McpClientError {
  client: McpClientId;
  message: string;
}

export interface AutoEnableMcpResult {
  status: McpIntegrationsStatus;
  updated: McpClientId[];
  errors: McpClientError[];
}

export interface Events {
  "model-download-progress": DownloadProgress;
  "model-download-done": DownloadDone;
  "align-progress": AlignProgress;
  "align-notice": AlignNotice;
  "fetch-progress": FetchProgress;
  "update-progress": UpdateProgress;
}
