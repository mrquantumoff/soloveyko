import type { LyricsDoc } from "./model";
import { parseLrc } from "./lrc";
import { parsePlainLyrics } from "./plain";
import { parseTtml } from "./ttml";

/** Picks the parser from the file extension when known, otherwise sniffs the text. */
export function parseLyrics(text: string, language: string, fileName: string | null = null): LyricsDoc {
  const ext = fileName?.split(".").pop()?.toLowerCase();
  const trimmed = text.trimStart();
  if (ext === "ttml" || ext === "xml" || (!ext && (trimmed.startsWith("<tt") || trimmed.startsWith("<?xml")))) {
    const doc = parseTtml(text);
    return doc.language ? doc : { ...doc, language };
  }
  if (ext === "lrc" || (!ext && /^\s*\[\d+:\d+(?:[.:]\d+)?\]/m.test(text))) return parseLrc(text, language);
  return parsePlainLyrics(text, language);
}
