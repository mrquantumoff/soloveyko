import type { Line, LyricsDoc, Section, Word } from "./model";
import { newDoc } from "./ops";

const CJK = /[\p{Script=Han}\p{Script=Hiragana}\p{Script=Katakana}\p{Script=Thai}ー]/u;
const MARK = /\p{M}/u;
const TRAILING_PUNCT = /(?![\p{Ps}\p{Pi}])[\p{P}\p{S}]/u;
const PUNCT_ONLY = /^[\p{P}\p{S}]+$/u;

const SONG_PARTS: Record<string, string> = {
  verse: "Verse",
  chorus: "Chorus",
  prechorus: "PreChorus",
  bridge: "Bridge",
  intro: "Intro",
  outro: "Outro",
  hook: "Hook",
};

const word = (text: string): Word => ({ text, begin: null, end: null, spaceAfter: false });

/**
 * Splits on whitespace; CJK, kana and Thai characters become one word each
 * (combining marks and adjacent punctuation stay with their character).
 * Only the last word of each whitespace-separated chunk gets `spaceAfter`.
 */
export function tokenizeWords(text: string): Word[] {
  const chunks = text.split(/\s+/).filter(Boolean);
  const words: Word[] = [];
  chunks.forEach((chunk, index) => {
    const start = words.length;
    let run = "";
    let lastIsCjk = false;
    for (const ch of chunk) {
      if (MARK.test(ch) && run === "" && words.length > start) {
        words[words.length - 1]!.text += ch;
      } else if (CJK.test(ch)) {
        const prefix = PUNCT_ONLY.test(run) ? run : "";
        if (run && !prefix) words.push(word(run));
        run = "";
        words.push(word(prefix + ch));
        lastIsCjk = true;
      } else if (lastIsCjk && run === "" && TRAILING_PUNCT.test(ch)) {
        words[words.length - 1]!.text += ch;
      } else {
        run += ch;
        lastIsCjk = false;
      }
    }
    if (run) words.push(word(run));
    if (words.length > start) words[words.length - 1]!.spaceAfter = index < chunks.length - 1;
  });
  return words;
}

export function normalizeSongPart(raw: string): string | null {
  const name = raw.split(":")[0] ?? "";
  const key = name.toLowerCase().replace(/[\s_-]+/g, "").replace(/\d+$/, "");
  return SONG_PARTS[key] ?? null;
}

export function parseLine(text: string): Line {
  const bg: string[] = [];
  const main = text.replace(/\(([^()]*)\)/g, (group, inner: string) => {
    if (inner.trim()) bg.push(group);
    return " ";
  });
  return {
    id: "",
    agent: "v1",
    words: tokenizeWords(main),
    background: tokenizeWords(bg.join(" ")),
    begin: null,
    end: null,
  };
}

export function parsePlainLyrics(text: string, language = ""): LyricsDoc {
  const sections: Section[] = [];
  let current: Section = { songPart: null, lines: [] };
  const startSection = () => {
    if (current.lines.length > 0) {
      sections.push(current);
      current = { songPart: null, lines: [] };
    }
  };
  for (const raw of text.split(/\r?\n/)) {
    const line = raw.trim();
    if (line === "") {
      startSection();
      continue;
    }
    const header = /^\[([^\]]*)\]$/.exec(line);
    if (header) {
      startSection();
      current.songPart = normalizeSongPart(header[1] ?? "");
      continue;
    }
    current.lines.push(parseLine(line));
  }
  startSection();
  return newDoc(language, sections);
}

export function wordsToText(words: Word[]): string {
  return words.map((w) => w.text + (w.spaceAfter ? " " : "")).join("").trimEnd();
}

export function lineToText(line: Line): string {
  let bg = wordsToText(line.background);
  if (bg && !(bg.startsWith("(") && bg.endsWith(")"))) bg = `(${bg})`;
  return [wordsToText(line.words), bg].filter(Boolean).join(" ");
}

/** Inverse of {@link parsePlainLyrics}. Backing vocals always come out as a trailing `(...)`. */
export function toPlainText(doc: LyricsDoc): string {
  return doc.sections
    .map((section) => {
      const header = section.songPart ? [`[${section.songPart}]`] : [];
      return [...header, ...section.lines.map(lineToText)].join("\n");
    })
    .join("\n\n");
}
