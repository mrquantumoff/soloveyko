import type { Line, LyricsDoc, Seconds, Word } from "./model";
import { newDoc } from "./ops";
import { tokenizeWords } from "./plain";

/** Length given to the final word of an enhanced file that has no closing tag and no following line. */
const LAST_WORD_FALLBACK: Seconds = 1;

const LINE_TAG = /^\s*\[(\d+):(\d{1,2})(?:[.:](\d+))?\]/;
const WORD_TAG = /<(\d+):(\d{1,2})(?:[.:](\d+))?>/;
const OFFSET_TAG = /^\s*\[offset:\s*([+-]?\d+)\s*\]/i;

const toSeconds = (m: string, s: string, frac: string | undefined): Seconds =>
  Math.round((Number(m) * 60 + Number(s) + (frac ? Number(`0.${frac}`) : 0)) * 1000) / 1000;

interface Entry {
  time: Seconds;
  text: string;
}

function readEntries(text: string): Entry[] {
  const entries: Entry[] = [];
  let offset = 0;
  for (const raw of text.split(/\r?\n/)) {
    const off = OFFSET_TAG.exec(raw);
    if (off) {
      offset = Number(off[1]) / 1000;
      continue;
    }
    const times: Seconds[] = [];
    let rest = raw;
    for (let tag = LINE_TAG.exec(rest); tag; tag = LINE_TAG.exec(rest)) {
      times.push(toSeconds(tag[1]!, tag[2]!, tag[3]));
      rest = rest.slice(tag[0].length);
    }
    for (const time of times) entries.push({ time: Math.max(0, time - offset), text: rest });
  }
  return entries.sort((a, b) => a.time - b.time);
}

interface Unit {
  time: Seconds;
  text: string;
}

function enhancedWords(entry: Entry, lineEndHint: Seconds | null): Word[] {
  const parts = entry.text.split(new RegExp(WORD_TAG.source));
  const units: Unit[] = [];
  const lead = parts[0] ?? "";
  if (lead.trim()) units.push({ time: entry.time, text: lead });
  for (let i = 1; i + 3 < parts.length; i += 4) {
    units.push({ time: toSeconds(parts[i]!, parts[i + 1]!, parts[i + 2]), text: parts[i + 3] ?? "" });
  }
  const words: Word[] = [];
  units.forEach((unit, i) => {
    const trimmed = unit.text.trim();
    if (/^\s/.test(unit.text)) {
      const prev = words[words.length - 1];
      if (prev) prev.spaceAfter = true;
    }
    if (!trimmed) return;
    const end = units[i + 1]?.time ?? lineEndHint ?? unit.time + LAST_WORD_FALLBACK;
    words.push({ text: trimmed, begin: unit.time, end, spaceAfter: /\s$/.test(unit.text) });
  });
  const last = words[words.length - 1];
  if (last) last.spaceAfter = false;
  return words;
}

/** Parses `[mm:ss.xx]` line-synced LRC and enhanced `<mm:ss.xx>` word-synced LRC. */
export function parseLrc(text: string, language = ""): LyricsDoc {
  const entries = readEntries(text);
  const lines: Line[] = [];
  entries.forEach((entry, i) => {
    const next = entries[i + 1]?.time ?? null;
    const body = entry.text.trim();
    if (!body) return;
    const base = { id: "", agent: "v1", background: [] };
    if (WORD_TAG.test(body)) {
      const words = enhancedWords(entry, next);
      if (words.length > 0) lines.push({ ...base, words, begin: null, end: null });
      return;
    }
    lines.push({ ...base, words: tokenizeWords(body), begin: entry.time, end: next });
  });
  return newDoc(language, lines.length > 0 ? [{ songPart: null, lines }] : []);
}
