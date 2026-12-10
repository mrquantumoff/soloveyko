import { useEffect, useMemo, useRef, useState } from "react";
import type { AlignStage, FetchStage, Track } from "../api";
import { baseName, call, expandPaths, on, pathExists, pickPaths, readText, writeText } from "../backend";
import { type BatchPair, kindOf, matchFiles, outputPath } from "../batch";
import { FETCH_LABEL, splitLinks, withTrackInfo } from "../links";
import { alignLines, allLines } from "../editor/doc";
import { editorReducer, initEditor } from "../editor/state";
import type { LyricsDoc } from "../lyrics/model";
import { parseLyrics } from "../lyrics/parse";
import { serializeTtml } from "../lyrics/ttml";
import { Icon, Modal, Progress } from "../ui";
import { STAGE_LABEL } from "./StatusBar";

type Status =
  | { kind: "waiting" }
  | { kind: "running"; stage: AlignStage | FetchStage | null; progress: number }
  /** `audio` is what Open loads: the file, or for a link the exact upload the TTML was timed against. */
  | { kind: "done"; output: string; audio: string; doc: LyricsDoc; timed: number; total: number }
  | { kind: "skipped"; reason: string }
  | { kind: "failed"; error: string };

export interface DroppedPaths {
  paths: string[];
  seq: number;
}

interface Props {
  visible: boolean;
  dropped: DroppedPaths | null;
  dragging: boolean;
  language: string;
  alignerId: string | null;
  separatorId: string | null;
  /** Why syncing can't start (missing models), or null. */
  blocker: string | null;
  modelsLabel: string;
  onClose: () => void;
  onOpen: (audio: string, ttml: string, doc: LyricsDoc) => void;
  onError: (message: string) => void;
}

const CANCELLED = "Alignment cancelled";
const isCancel = (e: unknown) => /cancel/i.test(String(e));
const wordCount = (doc: LyricsDoc, timed: boolean) =>
  allLines(doc)
    .flatMap((l) => [...l.words, ...l.background])
    .filter((w) => !timed || (w.begin !== null && w.end !== null)).length;

/** Songs from links take part in pairing under this made-up file name. */
const linkFile = (track: Track) => `${track.name}.link`;

export function BatchDialog(p: Props) {
  /** Audio files and song links. */
  const [audio, setAudio] = useState<string[]>([]);
  const [links, setLinks] = useState<Record<string, Track>>({});
  const [pasting, setPasting] = useState<string | null>(null);
  const linksButton = useRef<HTMLButtonElement>(null);
  const wasPasting = useRef(false);
  useEffect(() => {
    // The paste box held focus; hand it back to the button that opened it.
    if (wasPasting.current && pasting === null) linksButton.current?.focus();
    wasPasting.current = pasting !== null;
  }, [pasting]);
  const [resolving, setResolving] = useState(false);
  const [lyrics, setLyrics] = useState<string[]>([]);
  const [manual, setManual] = useState<Record<string, string | null>>({});
  const [status, setStatus] = useState<Record<string, Status>>({});
  const [outDir, setOutDir] = useState<string | null>(null);
  const [overwrite, setOverwrite] = useState(false);
  const [running, setRunning] = useState(false);
  const cancelled = useRef(false);
  const current = useRef<string | null>(null);

  const rows: BatchPair[] = useMemo(() => {
    const taken = new Set(Object.values(manual));
    const free = audio.filter((a) => !(a in manual));
    const auto = matchFiles(
      free.map((a) => (links[a] ? linkFile(links[a]) : a)),
      lyrics.filter((l) => !taken.has(l)),
    ).map((r, i) => ({ ...r, audio: free[i]! }));
    return audio.map((a) => (a in manual ? { audio: a, lyrics: manual[a] ?? null, guessed: false } : auto.find((r) => r.audio === a)!));
  }, [audio, lyrics, manual, links]);
  const paired = new Set(rows.map((r) => r.lyrics));
  const unpaired = lyrics.filter((l) => !paired.has(l));
  const todo = rows.filter((r) => r.lyrics && status[r.audio]?.kind !== "done");
  const blocker = p.blocker ?? (outDir === null && todo.some((r) => links[r.audio]) ? "Choose a folder for the TTML of songs from links" : null);
  const label = (row: string) => links[row]?.name ?? baseName(row);

  const addLinks = async (text: string) => {
    setResolving(true);
    const failed: string[] = [];
    for (const source of splitLinks(text)) {
      if (audio.includes(source) || links[source]) continue;
      try {
        const track = await call("resolve_link", { source });
        setLinks((l) => ({ ...l, [source]: track }));
        setAudio((a) => [...a, source]);
      } catch (e) {
        if (/cancel/i.test(String(e))) break;
        failed.push(`${source}: ${String(e)}`);
      }
    }
    setResolving(false);
    setPasting(null);
    if (failed.length) p.onError(`Couldn't add ${failed.join("; ")}`);
  };

  const add = async (paths: string[]) => {
    const { files, failed } = await expandPaths(paths);
    if (failed.length) p.onError(`Couldn't read ${failed.map(baseName).join(", ")}. The app can only open files in your home folder and on mounted drives.`);
    const merge = (prev: string[], kind: "audio" | "lyrics") => [...new Set([...prev, ...files.filter((f) => kindOf(f) === kind)])].sort((a, b) => label(a).localeCompare(label(b)));
    setAudio((prev) => merge(prev, "audio"));
    setLyrics((prev) => merge(prev, "lyrics"));
  };

  const lastDrop = useRef(0);
  useEffect(() => {
    if (!p.dropped || p.dropped.seq === lastDrop.current) return;
    lastDrop.current = p.dropped.seq;
    void add(p.dropped.paths);
  });

  useEffect(() => {
    const show = ({ stage, progress }: { stage: AlignStage | FetchStage; progress: number }) => {
      const row = current.current;
      if (row) setStatus((s) => ({ ...s, [row]: { kind: "running", stage, progress } }));
    };
    const subs = [on("align-progress", show), on("fetch-progress", show)];
    return () => subs.forEach((sub) => void sub.then((off) => off()));
  }, []);

  /** Syncs one song. A song from a link is downloaded first and deleted as soon as it's aligned. */
  const syncOne = async (row: BatchPair & { lyrics: string }): Promise<Status> => {
    const track = links[row.audio];
    const output = outputPath(track ? linkFile(track) : row.audio, outDir);
    if (!overwrite && (await pathExists(output))) return { kind: "skipped", reason: `${baseName(output)} already exists` };
    const editor = initEditor(parseLyrics(await readText(row.lyrics), p.language, baseName(row.lyrics)));
    const total = wordCount(editor.doc, false);
    if (total === 0) return { kind: "failed", error: "The lyrics file has no words" };
    const fetched = track ? await call("fetch_audio", { source: row.audio }) : null;
    const audioPath = fetched?.path ?? row.audio;
    try {
      if (cancelled.current) throw new Error(CANCELLED);
      const result = await call("align", {
        request: { audio: audioPath, lines: alignLines(editor.doc, null), alignerId: p.alignerId!, separatorId: p.separatorId, range: null },
      });
      if (cancelled.current) throw new Error(CANCELLED);
      const aligned = editorReducer(editor, { type: "applyAligned", result }).doc;
      const doc = track ? withTrackInfo(aligned, track) : aligned;
      const timed = wordCount(doc, true);
      if (timed === 0) return { kind: "failed", error: "No words could be aligned" };
      await writeText(output, serializeTtml(doc));
      return { kind: "done", output, audio: fetched?.matched?.url ?? row.audio, doc, timed, total };
    } finally {
      if (track) void call("release_audio", { path: audioPath });
    }
  };

  const start = async () => {
    cancelled.current = false;
    setRunning(true);
    setStatus((s) => Object.fromEntries(Object.entries(s).filter(([, v]) => v.kind === "done")));
    for (const row of todo) {
      if (cancelled.current || !row.lyrics) break;
      current.current = row.audio;
      setStatus((s) => ({ ...s, [row.audio]: { kind: "running", stage: null, progress: 0 } }));
      let next: Status;
      try {
        next = await syncOne({ ...row, lyrics: row.lyrics });
      } catch (e) {
        next = isCancel(e) || cancelled.current ? { kind: "waiting" } : { kind: "failed", error: String(e) };
      }
      current.current = null;
      setStatus((s) => ({ ...s, [row.audio]: next }));
    }
    setRunning(false);
  };

  const stop = () => {
    cancelled.current = true;
    void call("cancel_align");
    void call("cancel_fetch");
  };

  const close = () => {
    if (running) stop();
    p.onClose();
  };

  const clear = () => {
    setAudio([]);
    setLinks({});
    setLyrics([]);
    setManual({});
    setStatus({});
  };

  if (!p.visible) return null;

  const counts = Object.values(status).reduce<Record<string, number>>((acc, s) => ({ ...acc, [s.kind]: (acc[s.kind] ?? 0) + 1 }), {});
  const summary = [
    counts.done && `${counts.done} synced`,
    counts.skipped && `${counts.skipped} skipped`,
    counts.failed && `${counts.failed} failed`,
  ].filter(Boolean);

  return (
    <Modal
      title="Batch sync"
      wide
      onClose={close}
      footer={
        <>
          <span className="batch-summary">{blocker ?? (summary.length ? summary.join(" · ") : p.modelsLabel)}</span>
          <span className="spacer" />
          {running ? (
            <button onClick={stop}>Stop</button>
          ) : (
            <button className="primary" onClick={() => void start()} disabled={!!blocker || todo.length === 0} title={blocker ?? undefined}>
              <Icon name="sync" />
              {todo.length ? `Sync ${todo.length} song${todo.length === 1 ? "" : "s"}` : "Sync"}
            </button>
          )}
        </>
      }
    >
      <div className={`batch-drop${p.dragging ? " over" : ""}`}>
        <span>Drop audio and lyrics files or folders here, or add song links. Files are paired by name.</span>
        <span className="spacer" />
        <button onClick={() => void pickPaths("folder").then(add)} disabled={running}>
          <Icon name="open" />
          Add folder…
        </button>
        <button onClick={() => void pickPaths("files").then(add)} disabled={running}>
          <Icon name="plus" />
          Add files…
        </button>
        <button ref={linksButton} onClick={() => setPasting("")} disabled={running || pasting !== null} title="Spotify track links or any links yt-dlp reads">
          <Icon name="download" />
          Add links…
        </button>
        {audio.length + lyrics.length > 0 && (
          <button className="ghost" onClick={clear} disabled={running}>
            Clear
          </button>
        )}
      </div>

      {pasting !== null && (
        <div className="batch-links">
          <textarea
            className="import-text"
            value={pasting}
            onChange={(e) => setPasting(e.target.value)}
            placeholder={"https://open.spotify.com/track/…\nhttps://www.youtube.com/watch?v=…"}
            aria-label="Song links, one per line"
            aria-describedby="batch-links-help"
            readOnly={resolving}
            aria-busy={resolving}
            autoFocus
            spellCheck={false}
          />
          <p className="muted" id="batch-links-help">
            One link per line. Each song is paired with lyrics by its artist and title, downloaded with yt-dlp when its turn comes, and deleted once
            it's synced. Spotify songs come from the YouTube upload with the same length.
          </p>
          <div className="batch-links-actions">
            <span className="spacer" />
            <button onClick={() => (resolving ? void call("cancel_fetch") : setPasting(null))}>Cancel</button>
            <button
              className={resolving ? "primary busy" : "primary"}
              disabled={splitLinks(pasting).length === 0}
              aria-disabled={resolving}
              onClick={() => {
                if (!resolving) void addLinks(pasting);
              }}
            >
              Add {splitLinks(pasting).length || ""} link{splitLinks(pasting).length === 1 ? "" : "s"}
            </button>
          </div>
        </div>
      )}

      {rows.length === 0 ? (
        <p className="batch-empty">{lyrics.length ? `${lyrics.length} lyrics files added. Now add the songs' audio.` : "No songs yet."}</p>
      ) : (
        <div className="batch-table-wrap">
          <table className="batch-table">
            <thead>
              <tr>
                <th>Audio</th>
                <th>Lyrics</th>
                <th>Status</th>
              </tr>
            </thead>
            <tbody>
              {rows.map((row) => (
                <BatchRow
                  key={row.audio}
                  row={row}
                  name={label(row.audio)}
                  status={status[row.audio] ?? { kind: "waiting" }}
                  options={lyrics}
                  disabled={running}
                  onLyrics={(l) => setManual((m) => ({ ...m, [row.audio]: l }))}
                  onRemove={() => setAudio((a) => a.filter((x) => x !== row.audio))}
                  onOpen={(s) => p.onOpen(s.audio, s.output, s.doc)}
                />
              ))}
            </tbody>
          </table>
        </div>
      )}
      {unpaired.length > 0 && rows.length > 0 && (
        <p className="batch-note">
          {unpaired.length} lyrics file{unpaired.length === 1 ? "" : "s"} not paired: {unpaired.map(baseName).join(", ")}
        </p>
      )}

      <div className="batch-options">
        <span>Save TTML</span>
        <label>
          <input type="radio" checked={outDir === null} onChange={() => setOutDir(null)} disabled={running} />
          next to each audio file
        </label>
        <label>
          <input
            type="radio"
            checked={outDir !== null}
            disabled={running}
            onChange={() => void pickPaths("folder").then((dirs) => dirs[0] && setOutDir(dirs[0]))}
          />
          {outDir ? (
            <button className="link" onClick={() => void pickPaths("folder").then((dirs) => dirs[0] && setOutDir(dirs[0]))} disabled={running}>
              in {outDir}
            </button>
          ) : (
            "in a folder…"
          )}
        </label>
        <label>
          <input type="checkbox" checked={overwrite} onChange={(e) => setOverwrite(e.target.checked)} disabled={running} />
          Overwrite existing TTML
        </label>
      </div>
    </Modal>
  );
}

interface RowProps {
  row: BatchPair;
  /** The file name, or "Artist - Title" for a link. */
  name: string;
  status: Status;
  options: string[];
  disabled: boolean;
  onLyrics: (path: string | null) => void;
  onRemove: () => void;
  onOpen: (status: Extract<Status, { kind: "done" }>) => void;
}

function BatchRow({ row, name, status, options, disabled, onLyrics, onRemove, onOpen }: RowProps) {
  return (
    <tr className={`batch-row ${status.kind}`}>
      <td className="batch-file" title={row.audio}>
        {name}
      </td>
      <td>
        <select
          value={row.lyrics ?? ""}
          onChange={(e) => onLyrics(e.target.value || null)}
          disabled={disabled}
          className={row.guessed ? "guessed" : row.lyrics ? "" : "missing"}
          title={row.guessed ? "Paired by a similar name. Check it's the right song." : (row.lyrics ?? "No lyrics paired")}
          aria-label={`Lyrics for ${name}`}
        >
          <option value="">No lyrics</option>
          {options.map((l) => (
            <option key={l} value={l}>
              {baseName(l)}
            </option>
          ))}
        </select>
        {row.guessed && <span className="batch-guess" title="Paired by a similar name. Check it's the right song.">?</span>}
      </td>
      <td className="batch-status">
        <StatusCell status={status} hasLyrics={row.lyrics !== null} disabled={disabled} onOpen={onOpen} />
        {status.kind !== "running" && (
          <button className="icon-btn" onClick={onRemove} disabled={disabled} aria-label={`Remove ${name}`} title="Remove from the batch">
            <Icon name="close" />
          </button>
        )}
      </td>
    </tr>
  );
}

function StatusCell({ status, hasLyrics, disabled, onOpen }: { status: Status; hasLyrics: boolean; disabled: boolean; onOpen: RowProps["onOpen"] }) {
  switch (status.kind) {
    case "waiting":
      return <span className="muted">{hasLyrics ? "Waiting" : "Pick lyrics"}</span>;
    case "running":
      return (
        <span className="batch-running">
          {status.stage === null ? "Starting…" : status.stage in FETCH_LABEL ? FETCH_LABEL[status.stage as FetchStage] : STAGE_LABEL[status.stage as AlignStage]}
          <Progress small label="Sync progress" value={status.progress} />
        </span>
      );
    case "done":
      return (
        <span className="batch-done" title={status.output}>
          {status.timed}/{status.total} words
          <button className="link" onClick={() => onOpen(status)} disabled={disabled} title="Open in the editor">
            Open
          </button>
        </span>
      );
    case "skipped":
      return <span className="muted">Skipped: {status.reason}</span>;
    case "failed":
      return (
        <span className="batch-failed" title={status.error}>
          <Icon name="warning" />
          {status.error}
        </span>
      );
  }
}
