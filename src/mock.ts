import type { AlignedLine, AlignRequest, AlignStage, AudioInfo, Commands, Events, Fit, McpClientId, McpClientStatus, McpIntegrationsStatus, ModelEntry, SystemInfo, Track, WordTime } from "./api";

type Handler = { [K in keyof Commands]: (args: Commands[K]["args"]) => Promise<Commands[K]["result"]> };
type Listener<K extends keyof Events> = (payload: Events[K]) => void;

const GB = 1024;
const vramParam = Number(new URLSearchParams(location.search).get("vram"));
const VRAM_MB = vramParam > 0 ? vramParam : 16 * GB;
const RAM_MB = 32 * GB;

const system: SystemInfo = {
  os: "linux",
  ramMb: RAM_MB,
  cpuThreads: 16,
  gpus: [{ name: "NVIDIA GeForce RTX 4080", vendor: "nvidia", vramMb: VRAM_MB, unifiedMemory: false }],
  gpuBackend: "WebGPU",
  recommendation: `Your NVIDIA GeForce RTX 4080 has ${Math.round(VRAM_MB / GB)} GB of VRAM. Omnilingual 3B runs comfortably on it with room left for vocal separation; 7B would not fit alongside it.`,
};

type CatalogEntry = Omit<ModelEntry, "installed" | "fit" | "fitReason">;

const aligner = (id: string, name: string, downloadGb: number, vramMb: number, ramMb: number, license: string, languages: string, description: string): CatalogEntry => ({
  id,
  name,
  role: "aligner",
  description,
  downloadBytes: downloadGb * 1e9,
  vramMb,
  ramMb,
  license,
  languages,
});

const catalog: CatalogEntry[] = [
  aligner("omni-300m", "Omnilingual 300M", 1.3, 1.5 * GB, 3 * GB, "Apache-2.0", "1,600+ languages", "Small CTC aligner; CPU-friendly."),
  aligner("omni-1b", "Omnilingual 1B", 2.0, 3 * GB, 6 * GB, "Apache-2.0", "1,600+ languages", "Better on dense or fast vocals."),
  aligner("omni-3b", "Omnilingual 3B", 6.2, 7.5 * GB, 14 * GB, "Apache-2.0", "1,600+ languages", "High accuracy for most songs."),
  aligner("omni-7b", "Omnilingual 7B", 13, 15 * GB, 28 * GB, "Apache-2.0", "1,600+ languages", "Best accuracy; needs a large GPU."),
  {
    id: "mdx-voc-ft",
    name: "UVR MDX-Net Voc FT",
    role: "separator",
    description: "Isolates vocals before aligning. Helps a lot on dense mixes.",
    downloadBytes: 67e6,
    vramMb: 1 * GB,
    ramMb: 2 * GB,
    license: "MIT",
    languages: "any",
  },
];

const RECOMMENDED = new Set([
  catalog.filter((m) => m.id.startsWith("omni") && m.vramMb <= VRAM_MB * 0.6).at(-1)?.id ?? "omni-300m",
  "mdx-voc-ft",
]);

function fitOf(m: CatalogEntry): [Fit, string] {
  const need = `Needs ~${(m.vramMb / GB).toFixed(1)} GB VRAM; you have ${Math.round(VRAM_MB / GB)} GB`;
  if (RECOMMENDED.has(m.id)) return ["recommended", need];
  if (m.vramMb <= VRAM_MB * 0.85) return ["good", need];
  if (m.ramMb <= RAM_MB / 2) return ["slow", `${need}; would run on the CPU`];
  return ["too-big", `${need}, and ~${Math.round(m.ramMb / GB)} GB RAM on CPU`];
}

const installed = new Set<string>();
const downloads = new Map<string, () => void>();
const listeners = new Map<keyof Events, Set<(payload: never) => void>>();

function emit<K extends keyof Events>(event: K, payload: Events[K]): void {
  for (const fn of listeners.get(event) ?? []) (fn as Listener<K>)(payload);
}

export function mockListen<K extends keyof Events>(event: K, fn: Listener<K>): () => void {
  const set = listeners.get(event) ?? new Set();
  listeners.set(event, set);
  const entry = (payload: never) => fn(payload);
  set.add(entry);
  return () => set.delete(entry);
}

const sleep = (ms: number) => new Promise((r) => setTimeout(r, ms));

// ---- audio ----

export const DEMO_AUDIO = "mock://demo-song.wav";
const files = new Map<string, File>();

export function registerMockFile(file: File): string {
  const path = `mock://${files.size}/${file.name}`;
  files.set(path, file);
  return path;
}

export const mockFile = (path: string): File | undefined => files.get(path);

const PEAKS_PER_SECOND = 50;
const DEMO_SECONDS = 60;

/** Pulsing tone so playback, peaks and karaoke all have something to follow. */
function demoAudio(): AudioInfo {
  const rate = 8000;
  const n = rate * DEMO_SECONDS;
  const envelope = (t: number) => (t < 1 || t > DEMO_SECONDS - 1 ? 0.05 : 0.25 + 0.6 * Math.abs(Math.sin(Math.PI * t * 1.25)) ** 3);
  const buffer = new DataView(new ArrayBuffer(44 + n * 2));
  const ascii = (at: number, s: string) => [...s].forEach((c, i) => buffer.setUint8(at + i, c.charCodeAt(0)));
  ascii(0, "RIFF");
  buffer.setUint32(4, 36 + n * 2, true);
  ascii(8, "WAVEfmt ");
  buffer.setUint32(16, 16, true);
  buffer.setUint16(20, 1, true);
  buffer.setUint16(22, 1, true);
  buffer.setUint32(24, rate, true);
  buffer.setUint32(28, rate * 2, true);
  buffer.setUint16(32, 2, true);
  buffer.setUint16(34, 16, true);
  ascii(36, "data");
  buffer.setUint32(40, n * 2, true);
  for (let i = 0; i < n; i++) {
    const t = i / rate;
    const tone = Math.sin(2 * Math.PI * 220 * t) * 0.6 + Math.sin(2 * Math.PI * 330 * t) * 0.3;
    buffer.setInt16(44 + i * 2, tone * envelope(t) * 0.5 * 32767, true);
  }
  const peaks = Array.from({ length: DEMO_SECONDS * PEAKS_PER_SECOND }, (_, i) => envelope(i / PEAKS_PER_SECOND) * (0.85 + 0.15 * Math.random()));
  const url = URL.createObjectURL(new Blob([buffer], { type: "audio/wav" }));
  return { path: DEMO_AUDIO, duration: DEMO_SECONDS, playbackPath: url, peaks, peaksPerSecond: PEAKS_PER_SECOND };
}

async function decodeFile(path: string, file: File): Promise<AudioInfo> {
  const playbackPath = URL.createObjectURL(file);
  const ctx = new AudioContext();
  try {
    const audio = await ctx.decodeAudioData(await file.arrayBuffer());
    const data = audio.getChannelData(0);
    const step = Math.max(1, Math.floor(audio.sampleRate / PEAKS_PER_SECOND));
    const peaks: number[] = [];
    for (let i = 0; i < data.length; i += step) {
      let max = 0;
      for (let j = i; j < Math.min(i + step, data.length); j++) max = Math.max(max, Math.abs(data[j]!));
      peaks.push(Math.min(1, max));
    }
    return { path, duration: audio.duration, playbackPath, peaks, peaksPerSecond: PEAKS_PER_SECOND };
  } finally {
    void ctx.close();
  }
}

let audio: AudioInfo | null = null;

// ---- alignment ----

let cancelAlign: (() => void) | null = null;

const hash = (s: string) => [...s].reduce((h, c) => (h * 31 + c.charCodeAt(0)) >>> 0, 7);

function fakeAlign(request: AlignRequest, duration: number): AlignedLine[] {
  const from = request.range?.from ?? Math.min(2, duration * 0.05);
  const to = request.range?.to ?? duration - Math.min(2, duration * 0.05);
  const slot = (to - from) / Math.max(1, request.lines.length);
  let counter = 0;
  const time = (text: string, start: number, end: number): WordTime | null => {
    counter++;
    if (counter % 23 === 7) return null;
    const h = hash(text + counter);
    const confidence = h % 9 === 0 ? -3.5 - (h % 3) : -0.2 - (h % 20) / 10;
    return { start: round(start), end: round(end), confidence };
  };
  return request.lines.map((line, i) => {
    const begin = from + i * slot + slot * 0.05;
    const sung = slot * 0.85;
    const mainSpan = line.background.length > 0 ? sung * 0.7 : sung;
    const step = mainSpan / Math.max(1, line.words.length);
    const words = line.words.map((w, k) => time(w, begin + k * step, begin + (k + 0.9) * step));
    const bgStep = (sung - mainSpan) / Math.max(1, line.background.length);
    const background = line.background.map((w, k) => time(w, begin + mainSpan + k * bgStep, begin + mainSpan + (k + 0.9) * bgStep));
    return { id: line.id, words, background };
  });
}

let cancelFetch: (() => void) | null = null;

function mockTrack(source: string): Track {
  if (!/^(https?:\/\/|spotify:track:)/.test(source.trim())) throw new Error("Paste a Spotify track link or a link yt-dlp can download, starting with https://");
  const title = `Demo song ${hash(source) % 100}`;
  return { title, artists: ["Demo Artist"], duration: DEMO_SECONDS, name: `Demo Artist - ${title}` };
}

const round = (t: number) => Math.round(t * 1000) / 1000;

async function runStages(stages: AlignStage[], cancelled: () => boolean) {
  for (const stage of stages) {
    for (let p = 0; p <= 1.0001; p += 0.1) {
      if (cancelled()) throw new Error("Alignment cancelled");
      emit("align-progress", { stage, progress: Math.min(1, p) });
      await sleep(70);
    }
  }
}

const MOCK_MCP_COMMAND = "/usr/local/bin/soloveyko";

const mockMcpClients: McpClientStatus[] = [
  {
    id: "claude-code",
    name: "Claude Code",
    description: "Anthropic CLI (~/.claude.json user scope)",
    configPath: "/home/user/.claude.json",
    detected: true,
    enabled: false,
    outdated: false,
    configuredCommand: null,
    error: null,
  },
  {
    id: "claude-desktop",
    name: "Claude Desktop",
    description: "Claude desktop app (claude_desktop_config.json)",
    configPath: "/home/user/.config/Claude/claude_desktop_config.json",
    detected: false,
    enabled: false,
    outdated: false,
    configuredCommand: null,
    error: null,
  },
  {
    id: "codex",
    name: "Codex",
    description: "OpenAI Codex CLI & IDE extensions (~/.codex/config.toml)",
    configPath: "/home/user/.codex/config.toml",
    detected: true,
    enabled: false,
    outdated: false,
    configuredCommand: null,
    error: null,
  },
];

const mockMcpStatus = (): McpIntegrationsStatus => ({
  command: MOCK_MCP_COMMAND,
  args: ["mcp"],
  clients: mockMcpClients.map((c) => ({ ...c })),
});

const handlers: Handler = {
  system_info: async () => system,
  list_models: async () =>
    catalog.map((m) => {
      const [fit, fitReason] = fitOf(m);
      return { ...m, installed: installed.has(m.id), fit, fitReason };
    }),
  download_model: async ({ id }) => {
    const model = catalog.find((m) => m.id === id);
    if (!model) throw new Error(`Unknown model ${id}`);
    let cancelled = false;
    downloads.set(id, () => (cancelled = true));
    const total = model.downloadBytes;
    try {
      for (let i = 0; i <= 40; i++) {
        if (cancelled) {
          emit("model-download-done", { id, error: "Download cancelled" });
          throw new Error("Download cancelled");
        }
        emit("model-download-progress", { id, downloaded: (total * i) / 40, total });
        await sleep(100);
      }
      installed.add(id);
      emit("model-download-done", { id, error: null });
    } finally {
      downloads.delete(id);
    }
  },
  cancel_download: async ({ id }) => downloads.get(id)?.(),
  delete_model: async ({ id }) => void installed.delete(id),
  load_audio: async ({ path }) => {
    const file = files.get(path);
    audio = file ? await decodeFile(path, file) : demoAudio();
    return audio;
  },
  load_spectrogram: async () => {
    throw new Error("The spectrogram needs the desktop app");
  },
  align: async ({ request }) => {
    const duration = audio?.path === request.audio ? audio.duration : 180;
    if (!installed.has(request.alignerId)) throw new Error(`Model ${request.alignerId} is not installed`);
    if (request.separatorId && !installed.has(request.separatorId)) throw new Error(`Model ${request.separatorId} is not installed`);
    let cancelled = false;
    cancelAlign = () => (cancelled = true);
    try {
      const stages: AlignStage[] = ["decoding", ...(request.separatorId ? (["separating"] as const) : []), "loading-model", "analyzing", "aligning"];
      await runStages(stages, () => cancelled);
      return fakeAlign(request, duration);
    } finally {
      cancelAlign = null;
    }
  },
  cancel_align: async () => cancelAlign?.(),
  take_launch_paths: async () => [],
  mcp_integrations: async () => mockMcpStatus(),
  set_mcp_integration: async ({ client, enabled }) => {
    const entry = mockMcpClients.find((c) => c.id === client);
    if (entry) {
      entry.enabled = enabled;
      entry.outdated = false;
      entry.configuredCommand = enabled ? MOCK_MCP_COMMAND : null;
    }
    return mockMcpStatus();
  },
  auto_enable_mcp: async () => {
    const updated: McpClientId[] = [];
    for (const c of mockMcpClients) {
      if ((c.detected || c.enabled) && (!c.enabled || c.outdated)) {
        c.enabled = true;
        c.outdated = false;
        c.configuredCommand = MOCK_MCP_COMMAND;
        updated.push(c.id);
      }
    }
    return { status: mockMcpStatus(), updated, errors: [] };
  },
  resolve_link: async ({ source }) => mockTrack(source),
  search_youtube: async ({ query }) => {
    await sleep(300);
    return ["Official Audio", "Lyrics", "Live"].map((tag, i) => ({
      url: `https://www.youtube.com/watch?v=mock${i}`,
      title: `${query} (${tag})`,
      channel: i === 0 ? "Demo Artist - Topic" : "Somebody",
      duration: DEMO_SECONDS + i * 7,
      thumbnail: null,
    }));
  },
  fetch_audio: async ({ source }) => {
    const track = mockTrack(source);
    let cancelled = false;
    cancelFetch = () => (cancelled = true);
    try {
      for (const stage of ["finding", "downloading"] as const) {
        for (let p = 0; p <= 1.0001; p += 0.2) {
          if (cancelled) throw new Error("Download cancelled");
          emit("fetch-progress", { stage, progress: Math.min(1, p) });
          await sleep(80);
        }
      }
    } finally {
      cancelFetch = null;
    }
    const spotify = source.includes("spotify");
    return {
      path: DEMO_AUDIO,
      track,
      matched: spotify ? { url: "https://www.youtube.com/watch?v=demo", title: `${track.name} (Official Audio)`, channel: `${track.artists[0]} - Topic`, duration: DEMO_SECONDS, thumbnail: null } : null,
    };
  },
  cancel_fetch: async () => cancelFetch?.(),
  release_audio: async () => {},
  check_update: async () => null,
  install_update: async () => {},
};

export function mockInvoke<K extends keyof Commands>(cmd: K, args: Commands[K]["args"]): Promise<Commands[K]["result"]> {
  return handlers[cmd](args);
}
