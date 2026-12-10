import { useLayoutEffect, useRef } from "react";
import { Icon } from "../ui";

export const LANGUAGES: [code: string, name: string][] = [
  ["en", "English"],
  ["es", "Spanish"],
  ["pt", "Portuguese"],
  ["fr", "French"],
  ["de", "German"],
  ["it", "Italian"],
  ["nl", "Dutch"],
  ["sv", "Swedish"],
  ["no", "Norwegian"],
  ["da", "Danish"],
  ["fi", "Finnish"],
  ["pl", "Polish"],
  ["cs", "Czech"],
  ["uk", "Ukrainian"],
  ["ru", "Russian"],
  ["tr", "Turkish"],
  ["el", "Greek"],
  ["ro", "Romanian"],
  ["hu", "Hungarian"],
  ["ar", "Arabic"],
  ["he", "Hebrew"],
  ["fa", "Persian"],
  ["hi", "Hindi"],
  ["id", "Indonesian"],
  ["vi", "Vietnamese"],
  ["th", "Thai"],
  ["ja", "Japanese"],
  ["ko", "Korean"],
  ["zh", "Chinese"],
];

interface Props {
  language: string;
  canSync: boolean;
  syncHint: string;
  aligning: boolean;
  onNew: () => void;
  onOpenAudio: () => void;
  onOpenLink: () => void;
  onImport: () => void;
  onOpenTtml: () => void;
  onSave: () => void;
  onExport: () => void;
  onSongInfo: () => void;
  onLanguage: (code: string) => void;
  onSync: () => void;
  onBatch: (() => void) | null;
  onModels: () => void;
  onSettings: () => void;
}

export function TopBar(p: Props) {
  const known = LANGUAGES.some(([code]) => code === p.language);
  const bar = useRef<HTMLElement>(null);
  const batch = p.onBatch !== undefined;
  useLayoutEffect(() => {
    const el = bar.current;
    if (!el) return;
    // Hide the fewest labels that let every button fit: minor ones (t1) first, then the rest.
    const fit = () => {
      for (const level of ["0", "1", "2"]) {
        el.dataset.compact = level;
        if (el.scrollWidth <= el.clientWidth) break;
      }
    };
    fit();
    const observer = new ResizeObserver(fit);
    observer.observe(el);
    return () => observer.disconnect();
  }, [p.language, p.canSync, batch]);
  return (
    <header className="topbar" ref={bar}>
      <div className="brand">
        <img src="/favicon.svg" alt="" />
        <span className="label t1">Soloveyko</span>
      </div>
      <div className="group">
        <button onClick={p.onNew} title="New document">
          <Icon name="file" />
          <span className="label t1">New</span>
        </button>
        <button onClick={p.onOpenAudio} title="Open audio (mp3, flac, m4a, ogg, opus, wav)">
          <Icon name="audio" />
          <span className="label t2">Open audio</span>
        </button>
        <button onClick={p.onOpenLink} title="Download a song from a Spotify track link or any link yt-dlp reads">
          <Icon name="download" />
          <span className="label t2">Open link…</span>
        </button>
        <button onClick={p.onImport} title="Paste or open plain lyrics, LRC or TTML">
          <Icon name="lyrics" />
          <span className="label t2">Import lyrics</span>
        </button>
        <button onClick={p.onOpenTtml} title="Open a TTML file">
          <Icon name="open" />
          <span className="label t1">Open TTML</span>
        </button>
        <span className="divider" />
        <button onClick={p.onSave} title="Save (Ctrl+S)">
          <Icon name="save" />
          <span className="label t1">Save</span>
        </button>
        <button onClick={p.onExport} title="Save as a new TTML file">
          <Icon name="export" />
          <span className="label t1">Export…</span>
        </button>
        <span className="divider" />
        <button onClick={p.onSongInfo} title="Title, artists, album, ISRC, songwriters and singer names">
          <Icon name="info" />
          <span className="label t1">Song info…</span>
        </button>
      </div>
      <span className="spacer" />
      <div className="group">
        <select value={p.language} onChange={(e) => p.onLanguage(e.target.value)} aria-label="Lyrics language" title="Language of the lyrics">
          {!known && <option value={p.language}>{p.language}</option>}
          {LANGUAGES.map(([code, name]) => (
            <option key={code} value={code}>
              {name} ({code})
            </option>
          ))}
        </select>
        {p.onBatch && (
          <button onClick={p.onBatch} title="Sync many songs at once: pick or drop folders of audio and lyrics">
            <Icon name="sync" />
            <span className="label t2">Batch…</span>
          </button>
        )}
        <button onClick={p.onModels} title="Choose and download models">
          <Icon name="chip" />
          <span className="label t2">Models</span>
        </button>
        <button onClick={p.onSettings} title="Settings and AI agent (MCP) integrations">
          <Icon name="settings" />
          <span className="label t2">Settings</span>
        </button>
        <button className={p.aligning ? "primary busy" : "primary"} onClick={p.aligning ? undefined : p.onSync} aria-disabled={p.aligning} title={p.syncHint}>
          <Icon name="sync" />
          {p.canSync ? "Sync" : "Sync…"}
        </button>
      </div>
    </header>
  );
}
