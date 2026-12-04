import { AUDIO_FILTER, baseName, LYRICS_FILTER } from "./backend";

export type FileKind = "audio" | "lyrics";

/** One song of a batch: an audio file and the lyrics paired with it. */
export interface BatchPair {
  audio: string;
  lyrics: string | null;
  /** Paired by similar names rather than an identical one, so worth a look. */
  guessed: boolean;
}

const FUZZY_MIN = 0.5;
/** When one stem has several lyrics files, plain lyrics win over an earlier run's TTML. */
const LYRICS_PRIORITY = ["txt", "lrc", "ttml", "xml"];
const NOISE = /\((?:[^)]*\b(?:official|video|audio|lyrics?|visuali[sz]er|hd|hq|remaster(?:ed)?|explicit|clean)\b[^)]*)\)/giu;

const extOf = (path: string) => path.split(".").pop()?.toLowerCase() ?? "";
const stemOf = (path: string) => baseName(path).replace(/\.[^.]+$/, "");
const dirOf = (path: string) => path.slice(0, Math.max(path.lastIndexOf("/"), path.lastIndexOf("\\")));

export function kindOf(path: string): FileKind | null {
  const ext = extOf(path);
  if (AUDIO_FILTER.extensions.includes(ext)) return "audio";
  if (LYRICS_FILTER.extensions.includes(ext)) return "lyrics";
  return null;
}

/** Name tokens that survive decoration: video ids, "(Official Video)", track numbers, accents and punctuation. */
export function nameTokens(path: string): string[] {
  const stem = stemOf(path)
    .normalize("NFKD")
    .replace(/\p{M}/gu, "")
    .toLowerCase()
    .replace(/ı/g, "i")
    .replace(/\[[^\]]*\]/g, " ")
    .replace(NOISE, " ")
    .replace(/^\s*\d{1,3}(?:[\s._)-]+)/, "");
  return stem.match(/[\p{L}\p{N}]+/gu) ?? [];
}

function similarity(a: string[], b: string[]): number {
  if (a.length === 0 || b.length === 0) return 0;
  const setA = new Set(a);
  const setB = new Set(b);
  const shared = [...setA].filter((t) => setB.has(t)).length;
  return shared / (setA.size + setB.size - shared);
}

const priority = (path: string) => {
  const i = LYRICS_PRIORITY.indexOf(extOf(path));
  return i < 0 ? LYRICS_PRIORITY.length : i;
};

/**
 * Pairs each audio file with at most one lyrics file, one to one: identical stems first, then identical
 * cleaned-up names, then the most similar names above a threshold (flagged as guesses).
 */
export function matchFiles(audio: string[], lyrics: string[]): BatchPair[] {
  const free = [...lyrics].sort((a, b) => priority(a) - priority(b));
  const result = new Map<string, BatchPair>();
  const take = (a: string, l: string, guessed: boolean) => {
    result.set(a, { audio: a, lyrics: l, guessed });
    free.splice(free.indexOf(l), 1);
  };
  const keys: Array<(path: string) => string> = [stemOf, (p) => nameTokens(p).join(" ")];
  for (const key of keys) {
    for (const a of audio) {
      if (result.has(a)) continue;
      const k = key(a);
      const l = k && free.find((f) => key(f) === k);
      if (l) take(a, l, false);
    }
  }
  const candidates = audio
    .filter((a) => !result.has(a))
    .flatMap((a) => free.map((l) => ({ a, l, score: similarity(nameTokens(a), nameTokens(l)) })))
    .filter((c) => c.score >= FUZZY_MIN)
    .sort((x, y) => y.score - x.score || priority(x.l) - priority(y.l));
  for (const { a, l } of candidates) {
    if (!result.has(a) && free.includes(l)) take(a, l, true);
  }
  return audio.map((a) => result.get(a) ?? { audio: a, lyrics: null, guessed: false });
}

/** Where a song's TTML goes: next to the audio, or into `outDir`. */
export function outputPath(audio: string, outDir: string | null): string {
  const dir = outDir ?? dirOf(audio);
  const sep = dir.includes("\\") && !dir.includes("/") ? "\\" : "/";
  return `${dir}${dir.endsWith(sep) ? "" : sep}${stemOf(audio)}.ttml`;
}
