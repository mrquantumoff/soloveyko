import { convertFileSrc, invoke } from "@tauri-apps/api/core";
import { listen } from "@tauri-apps/api/event";
import { getCurrentWebview } from "@tauri-apps/api/webview";
import { getCurrentWindow } from "@tauri-apps/api/window";
import { open, save } from "@tauri-apps/plugin-dialog";
import { exists, readDir, readTextFile, stat, writeTextFile } from "@tauri-apps/plugin-fs";
import type { AudioInfo, Commands, Events } from "./api";
import { DEMO_AUDIO, mockFile, mockInvoke, mockListen, registerMockFile } from "./mock";

export const inTauri = "__TAURI_INTERNALS__" in window;

type ArgsOf<K extends keyof Commands> = Commands[K]["args"] extends Record<string, never> ? [args?: Commands[K]["args"]] : [args: Commands[K]["args"]];

export function call<K extends keyof Commands>(cmd: K, ...[args]: ArgsOf<K>): Promise<Commands[K]["result"]> {
  const payload = (args ?? {}) as Commands[K]["args"];
  return inTauri ? invoke<Commands[K]["result"]>(cmd, payload) : mockInvoke(cmd, payload);
}

/** Subscribes to a backend event; resolves to the unsubscribe function. */
export async function on<K extends keyof Events>(event: K, handler: (payload: Events[K]) => void): Promise<() => void> {
  if (!inTauri) return mockListen(event, handler);
  return listen<Events[K]>(event, (e) => handler(e.payload));
}

export const audioSrc = (info: AudioInfo): string => (inTauri ? convertFileSrc(info.playbackPath) : info.playbackPath);

export interface FileFilter {
  name: string;
  extensions: string[];
}

export const AUDIO_FILTER: FileFilter = { name: "Audio", extensions: ["mp3", "flac", "m4a", "ogg", "opus", "wav"] };
export const TTML_FILTER: FileFilter = { name: "TTML lyrics", extensions: ["ttml", "xml"] };
export const LYRICS_FILTER: FileFilter = { name: "Lyrics", extensions: ["txt", "lrc", "ttml", "xml"] };

/**
 * Dev builds only: end-to-end tests queue paths in `window.__e2ePaths` to answer the native file dialogs,
 * which WebDriver can't drive. Vite drops this from production builds.
 */
const e2ePath = (): string | null | undefined =>
  import.meta.env.DEV ? (window as { __e2ePaths?: string[] }).__e2ePaths?.shift() : undefined;

async function openDialog(filter: FileFilter): Promise<string | null> {
  const queued = e2ePath();
  if (queued !== undefined) return queued;
  const path = await open({ multiple: false, directory: false, filters: [filter] });
  return typeof path === "string" ? path : null;
}

/** Asks for folders or several files at once (desktop only). E2E tests queue them newline-separated. */
export async function pickPaths(what: "folder" | "files"): Promise<string[]> {
  const queued = e2ePath();
  if (queued !== undefined) return queued ? queued.split("\n") : [];
  const picked =
    what === "folder"
      ? await open({ multiple: true, directory: true })
      : await open({ multiple: true, directory: false, filters: [{ name: "Audio and lyrics", extensions: [...AUDIO_FILTER.extensions, ...LYRICS_FILTER.extensions] }] });
  return picked === null ? [] : Array.isArray(picked) ? picked : [picked];
}

const MAX_DEPTH = 4;

/** Replaces folders with the files inside them, a few levels deep. Unreadable paths go to `failed`. */
export async function expandPaths(paths: string[]): Promise<{ files: string[]; failed: string[] }> {
  const files: string[] = [];
  const failed: string[] = [];
  const walk = async (path: string, depth: number): Promise<void> => {
    try {
      if (!(await stat(path)).isDirectory) {
        files.push(path);
        return;
      }
      if (depth > MAX_DEPTH) return;
      const sep = path.includes("\\") && !path.includes("/") ? "\\" : "/";
      for (const entry of await readDir(path)) {
        if (!entry.name.startsWith(".")) await walk(`${path.replace(/[\\/]$/, "")}${sep}${entry.name}`, depth + 1);
      }
    } catch {
      failed.push(path);
    }
  };
  for (const path of paths) await walk(path, 0);
  return { files, failed };
}

/** Calls `handler` with the paths dropped onto the window, and `hovering` while files are dragged over it. */
export function onFilesDropped(handler: (paths: string[]) => void, hovering?: (over: boolean) => void): () => void {
  if (!inTauri) return () => {};
  const pending = getCurrentWebview().onDragDropEvent(({ payload }) => {
    if (payload.type === "drop") {
      hovering?.(false);
      handler(payload.paths);
    } else hovering?.(payload.type !== "leave");
  });
  return () => void pending.then((unlisten) => unlisten());
}

export const pathExists = (path: string): Promise<boolean> => exists(path);
export const readText = (path: string): Promise<string> => readTextFile(path);
export const writeText = (path: string, text: string): Promise<void> => writeTextFile(path, text);

function pickBrowserFile(filter: FileFilter): Promise<File | null> {
  return new Promise((resolve) => {
    const input = document.createElement("input");
    input.type = "file";
    input.hidden = true;
    input.accept = filter.extensions.map((e) => `.${e}`).join(",");
    const done = (file: File | null) => {
      input.remove();
      resolve(file);
    };
    input.addEventListener("change", () => done(input.files?.[0] ?? null));
    input.addEventListener("cancel", () => done(null));
    document.body.append(input);
    input.click();
  });
}

/** Asks for a file and returns a path `load_audio` accepts. */
export async function pickAudioPath(): Promise<string | null> {
  if (inTauri) return openDialog(AUDIO_FILTER);
  const file = await pickBrowserFile(AUDIO_FILTER);
  return file ? registerMockFile(file) : null;
}

export const DEMO_AUDIO_PATH = inTauri ? null : DEMO_AUDIO;

export interface TextFile {
  name: string;
  /** Null when the browser mock can't write back to the original file. */
  path: string | null;
  text: string;
}


export async function openTextFile(filter: FileFilter): Promise<TextFile | null> {
  if (inTauri) {
    const path = await openDialog(filter);
    if (path === null) return null;
    return { name: baseName(path), path, text: await readTextFile(path) };
  }
  const file = await pickBrowserFile(filter);
  return file ? { name: file.name, path: null, text: await file.text() } : null;
}

/** Writes to `path` when given, otherwise asks where to save. Returns the path written (the download name in the browser mock), or null if cancelled. */
export async function saveTextFile(text: string, suggestedName: string, path: string | null): Promise<string | null> {
  if (inTauri) {
    const target = path ?? e2ePath() ?? (await save({ defaultPath: suggestedName, filters: [TTML_FILTER] }));
    if (!target) return null;
    await writeTextFile(target, text);
    return target;
  }
  const url = URL.createObjectURL(new Blob([text], { type: "application/ttml+xml" }));
  const a = document.createElement("a");
  a.href = url;
  a.download = suggestedName;
  a.click();
  setTimeout(() => URL.revokeObjectURL(url), 1000);
  return suggestedName;
}

export const baseName = (path: string): string => path.split(/[\\/]/).pop() ?? path;

export const fileNameOf = (path: string): string => (inTauri ? baseName(path) : (mockFile(path)?.name ?? baseName(path)));

/** Runs `allowClose` before the window closes or the page unloads; closing proceeds only if it resolves true. */
export function guardClose(allowClose: () => Promise<boolean>, isDirty: () => boolean): () => void {
  if (inTauri) {
    const pending = getCurrentWindow().onCloseRequested(async (event) => {
      if (isDirty() && !(await allowClose())) event.preventDefault();
    });
    return () => void pending.then((unlisten) => unlisten());
  }
  const onBeforeUnload = (e: BeforeUnloadEvent) => {
    if (isDirty()) e.preventDefault();
  };
  window.addEventListener("beforeunload", onBeforeUnload);
  return () => window.removeEventListener("beforeunload", onBeforeUnload);
}
