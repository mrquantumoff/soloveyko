import { useState } from "react";
import type { LyricsDoc } from "../lyrics/model";
import { parseLrc } from "../lyrics/lrc";
import { parsePlainLyrics } from "../lyrics/plain";
import { parseTtml } from "../lyrics/ttml";
import { LYRICS_FILTER, openTextFile } from "../backend";
import { Icon, Modal } from "../ui";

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

interface Props {
  language: string;
  onImport: (doc: LyricsDoc) => void;
  onClose: () => void;
  onError: (message: string) => void;
}

export function ImportDialog({ language, onImport, onClose, onError }: Props) {
  const [text, setText] = useState("");
  const submit = (raw: string, fileName: string | null) => {
    try {
      onImport(parseLyrics(raw, language, fileName));
    } catch (e) {
      onError(e instanceof Error ? e.message : String(e));
    }
  };
  const openFile = async () => {
    try {
      const file = await openTextFile(LYRICS_FILTER);
      if (file) submit(file.text, file.name);
    } catch (e) {
      onError(`Couldn't read the file: ${e instanceof Error ? e.message : String(e)}`);
    }
  };
  return (
    <Modal
      title="Import lyrics"
      onClose={onClose}
      footer={
        <>
          <button onClick={() => void openFile()}>
            <Icon name="file" />
            Open .txt / .lrc / .ttml…
          </button>
          <span className="spacer" />
          <button onClick={onClose}>Cancel</button>
          <button className="primary" disabled={!text.trim()} onClick={() => submit(text, null)}>
            Import
          </button>
        </>
      }
    >
      <p className="muted">
        Paste plain lyrics, one line per row. Blank lines separate sections, <code>[Chorus]</code> headers name them, and{" "}
        <code>(parentheses)</code> mark backing vocals. LRC and TTML are detected automatically.
      </p>
      <textarea
        className="import-text"
        value={text}
        onChange={(e) => setText(e.target.value)}
        placeholder={"[Verse]\nFirst line of the song\nSecond line (ooh)\n\n[Chorus]\n…"}
        autoFocus
        spellCheck={false}
      />
    </Modal>
  );
}
