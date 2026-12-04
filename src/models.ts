import { useCallback, useEffect, useRef, useState } from "react";
import type { DownloadProgress, ModelEntry, ModelRole, SystemInfo } from "./api";
import { call, on } from "./backend";

const STORAGE_KEY = "soloveyko.models";
const NONE = "none";

const without = <T>(record: Record<string, T>, key: string): Record<string, T> =>
  Object.fromEntries(Object.entries(record).filter(([k]) => k !== key));

export interface ActiveModels {
  aligner: string | null;
  /** Null means "no vocal separation". */
  separator: string | null;
}

function readStored(): Partial<Record<ModelRole, string>> {
  try {
    const raw = localStorage.getItem(STORAGE_KEY);
    return raw ? (JSON.parse(raw) as Partial<Record<ModelRole, string>>) : {};
  } catch {
    return {};
  }
}

function writeStored(active: ActiveModels): void {
  try {
    localStorage.setItem(STORAGE_KEY, JSON.stringify({ aligner: active.aligner, separator: active.separator ?? NONE }));
  } catch {
    // Storage can be unavailable (private mode); the choice then lasts for this session only.
  }
}

export const hasStoredChoice = (): boolean => readStored().aligner !== undefined;

function resolveActive(models: ModelEntry[], current: ActiveModels | null): ActiveModels {
  const stored = readStored();
  const pick = (role: ModelRole, wanted: string | null | undefined): string | null => {
    const ofRole = models.filter((m) => m.role === role);
    if (wanted === NONE && role === "separator") return null;
    if (wanted && ofRole.some((m) => m.id === wanted)) return wanted;
    return ofRole.find((m) => m.fit === "recommended")?.id ?? ofRole[0]?.id ?? null;
  };
  return {
    aligner: pick("aligner", current?.aligner ?? stored.aligner),
    separator: current ? current.separator : pick("separator", stored.separator),
  };
}

export interface Models {
  system: SystemInfo | null;
  models: ModelEntry[];
  progress: Record<string, DownloadProgress>;
  active: ActiveModels;
  setActive: (role: ModelRole, id: string | null) => void;
  download: (id: string) => Promise<void>;
  cancel: (id: string) => void;
  remove: (id: string) => Promise<void>;
}

export function useModels(onError: (message: string) => void): Models {
  const [system, setSystem] = useState<SystemInfo | null>(null);
  const [models, setModels] = useState<ModelEntry[]>([]);
  const [progress, setProgress] = useState<Record<string, DownloadProgress>>({});
  const [active, setActiveState] = useState<ActiveModels>({ aligner: null, separator: null });
  const doneErrors = useRef<Record<string, string | null>>({});

  const refresh = useCallback(async () => {
    const list = await call("list_models");
    setModels(list);
    setActiveState((prev) => resolveActive(list, prev.aligner === null ? null : prev));
  }, []);

  useEffect(() => {
    call("system_info").then(setSystem, (e) => onError(String(e)));
    refresh().catch((e) => onError(String(e)));
    const subs = [
      on("model-download-progress", (p) => setProgress((prev) => (prev[p.id] ? { ...prev, [p.id]: p } : prev))),
      on("model-download-done", ({ id, error }) => {
        doneErrors.current[id] = error;
        setProgress((prev) => without(prev, id));
        void refresh();
      }),
    ];
    return () => subs.forEach((s) => void s.then((off) => off()));
  }, [refresh, onError]);

  const setActive = useCallback((role: ModelRole, id: string | null) => {
    setActiveState((prev) => {
      const next = { ...prev, [role]: id };
      writeStored(next);
      return next;
    });
  }, []);

  const download = useCallback(
    async (id: string) => {
      const total = models.find((m) => m.id === id)?.downloadBytes ?? 0;
      setProgress((prev) => ({ ...prev, [id]: { id, downloaded: 0, total } }));
      doneErrors.current[id] = null;
      try {
        await call("download_model", { id });
        const reported = doneErrors.current[id];
        if (reported && !/cancel/i.test(reported)) onError(`Download failed: ${reported}`);
      } catch (e) {
        if (!/cancel/i.test(String(e))) onError(`Download failed: ${String(e)}`);
      } finally {
        setProgress((prev) => without(prev, id));
        await refresh();
      }
    },
    [models, refresh, onError],
  );

  const cancel = useCallback((id: string) => void call("cancel_download", { id }), []);

  const remove = useCallback(
    async (id: string) => {
      try {
        await call("delete_model", { id });
      } catch (e) {
        onError(`Could not delete: ${String(e)}`);
      }
      await refresh();
    },
    [refresh, onError],
  );

  return { system, models, progress, active, setActive, download, cancel, remove };
}
