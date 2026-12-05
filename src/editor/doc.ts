import type { AlignLine } from "../api";
import type { Line, LyricsDoc, Seconds, Word } from "../lyrics/model";
import { isEmptyLine, lineBegin, lineEnd } from "../lyrics/ops";

export type Lane = "main" | "bg";

export interface WordRef {
  lineId: string;
  lane: Lane;
  index: number;
}

export const LANES: Lane[] = ["main", "bg"];

export const laneWords = (line: Line, lane: Lane): Word[] => (lane === "main" ? line.words : line.background);

export const refKey = (ref: WordRef): string => `${ref.lineId}/${ref.lane}/${ref.index}`;

export const sameRef = (a: WordRef | null, b: WordRef | null): boolean =>
  a !== null && b !== null && a.lineId === b.lineId && a.lane === b.lane && a.index === b.index;

export const allLines = (doc: LyricsDoc): Line[] => doc.sections.flatMap((s) => s.lines);

export const findLine = (doc: LyricsDoc, id: string): Line | undefined => allLines(doc).find((l) => l.id === id);

export function locateLine(doc: LyricsDoc, id: string): { section: number; index: number } | null {
  for (const [section, s] of doc.sections.entries()) {
    const index = s.lines.findIndex((l) => l.id === id);
    if (index >= 0) return { section, index };
  }
  return null;
}

export function wordAt(doc: LyricsDoc, ref: WordRef): Word | undefined {
  const line = findLine(doc, ref.lineId);
  return line ? laneWords(line, ref.lane)[ref.index] : undefined;
}

/** Reading order used by tap-sync and prev/next selection: each line's main words, then its backing vocals. */
export function wordOrder(doc: LyricsDoc): WordRef[] {
  return allLines(doc).flatMap((line) =>
    LANES.flatMap((lane) => laneWords(line, lane).map((_, index) => ({ lineId: line.id, lane, index }))),
  );
}

export function freshLineId(doc: LyricsDoc, taken: Set<string> = new Set(allLines(doc).map((l) => l.id))): string {
  let n = taken.size + 1;
  while (taken.has(`L${n}`)) n++;
  return `L${n}`;
}

const normalize = (text: string): string => text.toLowerCase().replace(/[\p{P}\p{S}]/gu, "");

/**
 * Maps each new word index to the old index whose timing it should inherit.
 * Words matched by a longest common subsequence keep their timing; an equally long run of
 * replaced words between two matches inherits positionally (a corrected typo keeps its time).
 */
export function matchWords(before: string[], after: string[]): (number | null)[] {
  const a = before.map(normalize);
  const b = after.map(normalize);
  const lcs = Array.from({ length: a.length + 1 }, () => Array.from({ length: b.length + 1 }, () => 0));
  for (let i = a.length - 1; i >= 0; i--) {
    for (let j = b.length - 1; j >= 0; j--) {
      lcs[i]![j] = a[i] === b[j] ? lcs[i + 1]![j + 1]! + 1 : Math.max(lcs[i + 1]![j]!, lcs[i]![j + 1]!);
    }
  }
  const map: (number | null)[] = Array.from({ length: b.length }, () => null);
  const pairs: [number, number][] = [];
  for (let i = 0, j = 0; i < a.length && j < b.length; ) {
    if (a[i] === b[j]) pairs.push([i++, j++]);
    else if (lcs[i + 1]![j]! >= lcs[i]![j + 1]!) i++;
    else j++;
  }
  let prevI = -1;
  let prevJ = -1;
  for (const [i, j] of [...pairs, [a.length, b.length] as [number, number]]) {
    if (i - prevI === j - prevJ) for (let k = 1; k < i - prevI; k++) map[prevJ + k] = prevI + k;
    if (j < b.length) map[j] = i;
    prevI = i;
    prevJ = j;
  }
  return map;
}

const firstBegin = (words: Word[]) => Math.min(...words.flatMap((w) => (w.begin === null ? [] : [w.begin])));

export function alignLines(doc: LyricsDoc, lineIds: string[] | null): AlignLine[] {
  return allLines(doc)
    .filter((l) => !isEmptyLine(l) && (lineIds === null || lineIds.includes(l.id)))
    .map((l) => ({
      id: l.id,
      words: l.words.map((w) => w.text),
      background: l.background.map((w) => w.text),
      backgroundFirst: firstBegin(l.background) < firstBegin(l.words),
    }));
}

const REALIGN_MARGIN = 0.5;

/** The window to re-align selected lines in: from the previous timed line's end to the next timed line's begin. */
export function realignRange(doc: LyricsDoc, lineIds: string[], duration: Seconds): { from: Seconds; to: Seconds } {
  const lines = allLines(doc);
  const picked = lines.flatMap((l, i) => (lineIds.includes(l.id) ? [i] : []));
  if (picked.length === 0) return { from: 0, to: duration };
  const first = Math.min(...picked);
  const last = Math.max(...picked);
  const prevEnd = lines.slice(0, first).map(lineEnd).filter((t) => t !== null).at(-1) ?? 0;
  const nextBegin = lines.slice(last + 1).map(lineBegin).find((t) => t !== null) ?? duration;
  const own = picked.map((i) => lines[i]!);
  const begins = own.map(lineBegin).filter((t) => t !== null);
  const ends = own.map(lineEnd).filter((t) => t !== null);
  const from = Math.min(prevEnd, ...begins.map((t) => t - REALIGN_MARGIN));
  const to = Math.max(nextBegin, ...ends.map((t) => t + REALIGN_MARGIN));
  return { from: Math.max(0, from), to: Math.min(duration, to) };
}
