import { EMPTY_INFO, type Agent, type Line, type LyricsDoc, type Section, type Seconds, type Timing, type Word } from "./model";

const timesOf = (words: Word[], pick: "begin" | "end"): Seconds[] =>
  words.flatMap((w) => (w[pick] === null ? [] : [w[pick]]));

const allWords = (line: Line): Word[] => [...line.words, ...line.background];

export function lineBegin(line: Line): Seconds | null {
  const times = timesOf(allWords(line), "begin");
  return times.length > 0 ? Math.min(...times) : line.begin;
}

export function lineEnd(line: Line): Seconds | null {
  const times = timesOf(allWords(line), "end");
  return times.length > 0 ? Math.max(...times) : line.end;
}

export const isEmptyLine = (line: Line): boolean => allWords(line).length === 0;

const isFullyTimed = (line: Line): boolean =>
  allWords(line).every((w) => w.begin !== null && w.end !== null);

export function docTiming(doc: LyricsDoc): Timing {
  const lines = doc.sections.flatMap((s) => s.lines).filter((l) => !isEmptyLine(l));
  if (lines.length === 0) return "None";
  if (lines.every(isFullyTimed)) return "Word";
  if (lines.every((l) => lineBegin(l) !== null)) return "Line";
  return "None";
}

type Timed = Word & { begin: Seconds; end: Seconds };
const isTimed = (w: Word): w is Timed => w.begin !== null && w.end !== null;

/**
 * Makes each word start where the one before it ends, so no two words overlap. A word that sits inside the
 * one before it cuts that one short instead. Returns whether any time changed.
 */
export function snapOverlaps(words: Word[]): boolean {
  let changed = false;
  let prev: Timed | null = null;
  for (const w of words) {
    if (!isTimed(w)) continue;
    if (prev && w.begin < prev.end) {
      if (w.end > prev.end) {
        w.begin = prev.end;
        changed = true;
      } else if (w.begin >= prev.begin) {
        prev.end = w.begin;
        changed = true;
      }
    }
    prev = w;
  }
  return changed;
}

/** For each word, whether it starts before the timed word ahead of it ends: what snapping can't fix, a word dragged out of order. */
export function overlapping(words: Word[]): boolean[] {
  let prevEnd = -Infinity;
  return words.map((w) => {
    if (!isTimed(w)) return false;
    const bad = w.begin < prevEnd;
    prevEnd = w.end;
    return bad;
  });
}

export function cloneDoc(doc: LyricsDoc): LyricsDoc {
  return structuredClone(doc);
}

const DEFAULT_AGENT: Agent = { id: "v1", type: "person", name: null };

/** Builds a doc from importer output: assigns L1..Ln ids in order, adds agent v1, derives timing. */
export function newDoc(language: string, sections: Section[]): LyricsDoc {
  let n = 0;
  for (const line of sections.flatMap((s) => s.lines)) line.id = `L${++n}`;
  const doc: LyricsDoc = {
    language,
    timing: "None",
    agents: [{ ...DEFAULT_AGENT }],
    sections,
    songwriters: [],
    info: EMPTY_INFO,
    extraMetadata: "",
  };
  doc.timing = docTiming(doc);
  return doc;
}
