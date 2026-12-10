import { useCallback, useEffect, useReducer, useRef, useState } from "react";
import type { AlignProgress, AudioInfo, RemoteAudio, Track } from "./api";
import { DEMO_AUDIO_PATH, audioSrc, baseName, call, fileNameOf, guardClose, inTauri, on, onFilesDropped, openTextFile, pickAudioPath, readText, saveTextFile, TTML_FILTER } from "./backend";
import { kindOf } from "./batch";
import { isLink, matchNote, withTrackInfo } from "./links";
import { alignLines, allLines, realignRange } from "./editor/doc";
import { editorReducer, initEditor, isDirty, LOW_CONFIDENCE } from "./editor/state";
import type { LyricsDoc } from "./lyrics/model";
import { newDoc, overlapping } from "./lyrics/ops";
import { parseLyrics } from "./lyrics/parse";
import { parseTtml, serializeTtml } from "./lyrics/ttml";
import { DEFAULT_LAYOUT, SHARE_RANGE, Splitter, timelineHeight, useLayout, waveRange, type Layout } from "./layout";
import { readMcpAutoEnable } from "./mcpSettings";
import { hasStoredChoice, useModels } from "./models";
import { Player } from "./player";
import { BatchDialog, type DroppedPaths } from "./components/BatchDialog";
import { ImportDialog } from "./components/ImportDialog";
import { SettingsDialog } from "./components/SettingsDialog";
import { LinkDialog } from "./components/LinkDialog";
import { SongInfoDialog } from "./components/SongInfoDialog";
import { Karaoke } from "./components/Karaoke";
import { LyricsList } from "./components/LyricsList";
import { ModelsPanel } from "./components/ModelsPanel";
import { StatusBar } from "./components/StatusBar";
import { Timeline } from "./components/Timeline";
import { TopBar } from "./components/TopBar";
import { UpdateNotice } from "./components/UpdateNotice";
import { Transport } from "./components/Transport";
import { Icon, Toasts, formatClock, useConfirm, useToasts } from "./ui";

const DEFAULT_LANGUAGE = "en";
const TAP_KEYS = new Set([" ", "j", "J"]);

const isTyping = (target: EventTarget | null) =>
  target instanceof HTMLElement && (target.isContentEditable || ["INPUT", "TEXTAREA", "SELECT"].includes(target.tagName));
const ownsKey = (target: EventTarget | null, selector: string) => target instanceof Element && target.closest(selector) !== null;
/** Controls that answer arrow keys themselves. */
const OWNS_ARROWS = "[role=separator], [role=slider]";
/**
 * Controls that answer Space themselves, once reached with the keyboard. A click also focuses a button in the
 * webview, and Space after a click should still play rather than repeat that button. Word chips stay out so
 * Space plays from the word just picked.
 */
const OWNS_SPACE = "button:not(.chip), a, [role=button]";

export function App() {
  const [state, dispatch] = useReducer(editorReducer, newDoc(DEFAULT_LANGUAGE, []), initEditor);
  const [player] = useState(() => new Player());
  const [audio, setAudio] = useState<AudioInfo | null>(null);
  /** The song behind the audio when it came from a link; its title and artists fill empty song info. */
  const [audioTrack, setAudioTrack] = useState<Track | null>(null);
  const [filePath, setFilePath] = useState<string | null>(null);
  const [align, setAlign] = useState<AlignProgress | "starting" | null>(null);
  const [drawer, setDrawer] = useState(() => !hasStoredChoice());
  const [importing, setImporting] = useState(false);
  /** The link dialog, with a link to fetch straight away or null to ask for one. */
  const [linking, setLinking] = useState<{ initial: string | null } | null>(null);
  const [editingInfo, setEditingInfo] = useState(false);
  const [settings, setSettings] = useState(false);
  const [batch, setBatch] = useState(false);
  const [dropped, setDropped] = useState<DroppedPaths | null>(null);
  const [dragging, setDragging] = useState(false);
  const [layout, setLayout] = useLayout();
  const layoutAtDragStart = useRef<Layout>(layout);
  const workspaceRef = useRef<HTMLElement>(null);
  const [toasts, notify, dismiss] = useToasts();
  const [confirmElement, confirm] = useConfirm();
  const models = useModels(notify);

  const { doc, selection, tap } = state;
  const dirty = isDirty(state);
  const language = doc.language || DEFAULT_LANGUAGE;
  const fileName = filePath ? fileNameOf(filePath) : "Untitled.ttml";
  const latest = useRef({ state, dirty, audio, audioTrack });
  latest.current = { state, dirty, audio, audioTrack };

  const aligner = models.models.find((m) => m.id === models.active.aligner);
  const separator = models.models.find((m) => m.id === models.active.separator);
  const hasLyrics = allLines(doc).some((l) => l.words.length + l.background.length > 0);
  const modelBlocker = !aligner?.installed
    ? "Download an aligner model first"
    : separator && !separator.installed
      ? `Download ${separator.name} or choose no separation`
      : null;
  const syncBlocker = !audio ? "Open the song's audio first" : !hasLyrics ? "Import the lyrics first" : modelBlocker;
  const modelsLabel = `${aligner?.name ?? "No aligner"}${separator ? ` + ${separator.name}` : ""}`;

  useEffect(() => {
    document.title = `${dirty ? "• " : ""}${fileName} · Soloveyko`;
  }, [dirty, fileName]);

  useEffect(() => {
    const sub = on("align-progress", (p) => setAlign((running) => (running === null ? null : p)));
    return () => void sub.then((off) => off());
  }, []);

  useEffect(() => {
    const sub = on("align-notice", ({ message }) => notify(message));
    return () => void sub.then((off) => off());
  }, [notify]);

  useEffect(
    () => guardClose(() => confirm("You have unsaved changes. Close without saving?", "Close"), () => latest.current.dirty),
    [confirm],
  );

  const discardOk = useCallback(
    async () => !latest.current.dirty || (await confirm("You have unsaved changes. Discard them?", "Discard")),
    [confirm],
  );

  const loadDoc = (loaded: LyricsDoc, path: string | null) => {
    const track = latest.current.audioTrack;
    const next = track ? withTrackInfo(loaded, track) : loaded;
    dispatch({ type: "load", doc: next.language ? next : { ...next, language } });
    setFilePath(path);
  };

  /** Opens a file, or a link through the link dialog. Audio downloaded from a link is deleted once replaced. */
  const openAudio = async (source: string | null, track: Track | null = null): Promise<boolean> => {
    if (source && isLink(source)) {
      setLinking({ initial: source });
      return true;
    }
    const picked = source ?? (await pickAudioPath());
    if (!picked) return false;
    try {
      const info = await call("load_audio", { path: picked });
      const previous = latest.current.audio?.path;
      setAudio(info);
      setAudioTrack(track);
      latest.current.audioTrack = track;
      player.load(audioSrc(info));
      if (previous && previous !== info.path) void call("release_audio", { path: previous });
      return true;
    } catch (e) {
      notify(`Could not open audio: ${String(e)}`);
      return false;
    }
  };

  const openRemote = async (remote: RemoteAudio) => {
    if (!(await openAudio(remote.path, remote.track))) {
      void call("release_audio", { path: remote.path });
      return;
    }
    const { state, dirty } = latest.current;
    const next = withTrackInfo(state.doc, remote.track);
    if (next !== state.doc) {
      // A blank, untouched document takes the info without becoming an unsaved change.
      const blank = !dirty && !allLines(state.doc).some((l) => l.words.length + l.background.length > 0);
      dispatch(blank ? { type: "load", doc: next } : { type: "setSongInfo", info: next.info, songwriters: next.songwriters, agents: next.agents });
    }
    const note = matchNote(remote);
    if (note) notify(note);
  };

  const openTtml = async () => {
    if (!(await discardOk())) return;
    try {
      const file = await openTextFile(TTML_FILTER);
      if (!file) return;
      loadDoc(parseTtml(file.text), file.path ?? file.name);
    } catch (e) {
      notify(e instanceof Error ? e.message : String(e));
    }
  };

  const openDropped = async (paths: string[]) => {
    const kind = paths.length === 1 ? kindOf(paths[0]!) : null;
    if (batch || kind === null) {
      setBatch(true);
      setDropped((d) => ({ paths, seq: (d?.seq ?? 0) + 1 }));
    } else if (kind === "audio") {
      await openAudio(paths[0]!);
    } else if (await discardOk()) {
      try {
        const path = paths[0]!;
        const next = parseLyrics(await readText(path), language, baseName(path));
        loadDoc(next, kindOf(path) === "lyrics" && /\.(ttml|xml)$/i.test(path) ? path : null);
      } catch (e) {
        notify(`Couldn't read the file: ${String(e)}`);
      }
    }
  };
  const openLaunchPaths = async (paths: string[]) => {
    if (paths.length === 2) {
      const k0 = kindOf(paths[0]!);
      const k1 = kindOf(paths[1]!);
      if ((k0 === "audio" && k1 === "lyrics") || (k0 === "lyrics" && k1 === "audio")) {
        const audioPath = k0 === "audio" ? paths[0]! : paths[1]!;
        const lyricsPath = k0 === "lyrics" ? paths[0]! : paths[1]!;
        await openAudio(audioPath);
        try {
          const next = parseLyrics(await readText(lyricsPath), language, baseName(lyricsPath));
          loadDoc(next, /\.(ttml|xml)$/i.test(lyricsPath) ? lyricsPath : null);
        } catch (e) {
          notify(`Couldn't read the file: ${String(e)}`);
        }
        return;
      }
    }
    await openDropped(paths);
  };
  const latestDrop = useRef(openDropped);
  latestDrop.current = openDropped;
  const latestLaunch = useRef(openLaunchPaths);
  latestLaunch.current = openLaunchPaths;
  useEffect(() => onFilesDropped((paths) => void latestDrop.current(paths), setDragging), []);
  const launchLoaded = useRef(false);
  useEffect(() => {
    if (!inTauri || launchLoaded.current) return;
    launchLoaded.current = true;
    void call("take_launch_paths").then((paths) => {
      if (paths.length > 0) void latestLaunch.current(paths);
    });
  }, []);
  const mcpSynced = useRef(false);
  useEffect(() => {
    if (!inTauri || mcpSynced.current || !readMcpAutoEnable()) return;
    mcpSynced.current = true;
    void call("auto_enable_mcp").then(
      (res) => {
        for (const err of res.errors) notify(`Could not auto-enable ${err.client} MCP: ${err.message}`);
      },
      (e) => notify(`Could not auto-enable MCP: ${String(e)}`),
    );
  }, [notify]);

  const save = useCallback(
    async (saveAs: boolean) => {
      try {
        const written = await saveTextFile(serializeTtml(latest.current.state.doc), fileName, saveAs ? null : filePath);
        if (!written) return;
        setFilePath(written);
        dispatch({ type: "saved" });
      } catch (e) {
        notify(`Could not save: ${String(e)}`);
      }
    },
    [fileName, filePath, notify],
  );

  const runAlign = async (lineIds: string[] | null) => {
    if (syncBlocker || !audio || !aligner) {
      notify(syncBlocker ?? "Nothing to align");
      if (syncBlocker?.startsWith("Download")) setDrawer(true);
      return;
    }
    setAlign("starting");
    try {
      const result = await call("align", {
        request: {
          audio: audio.path,
          lines: alignLines(doc, lineIds),
          alignerId: aligner.id,
          separatorId: models.active.separator,
          range: lineIds ? realignRange(doc, lineIds, audio.duration) : null,
        },
      });
      dispatch({ type: "applyAligned", result });
    } catch (e) {
      if (!/cancel/i.test(String(e))) notify(`Alignment failed: ${String(e)}`);
    } finally {
      setAlign(null);
    }
  };

  const toggleTap = () => {
    if (tap) {
      dispatch({ type: "tapStop", time: player.time });
      return;
    }
    dispatch({ type: "tapStart", from: selection.word });
    player.play();
  };

  useEffect(() => {
    let keyboardFocus = false;
    const spaceIsOwned = (e: KeyboardEvent) => keyboardFocus && ownsKey(e.target, OWNS_SPACE);
    const onPointerDown = () => (keyboardFocus = false);
    const onKeyDown = (e: KeyboardEvent) => {
      if (e.key === "Tab") keyboardFocus = true;
      const mod = e.ctrlKey || e.metaKey;
      const { state } = latest.current;
      if (mod && e.key.toLowerCase() === "s") {
        e.preventDefault();
        void save(e.shiftKey);
        return;
      }
      if (isTyping(e.target) || document.querySelector("dialog[open]")) return;
      if (mod && e.key.toLowerCase() === "z") {
        e.preventDefault();
        dispatch({ type: e.shiftKey ? "redo" : "undo" });
      } else if (mod && e.key.toLowerCase() === "y") {
        e.preventDefault();
        dispatch({ type: "redo" });
      } else if (state.tap && TAP_KEYS.has(e.key)) {
        e.preventDefault();
        if (!e.repeat) dispatch({ type: "tapDown", time: player.time });
      } else if (state.tap && e.key === "Escape") {
        dispatch({ type: "tapStop", time: player.time });
      } else if (e.key === " " && !spaceIsOwned(e)) {
        e.preventDefault();
        player.toggle();
      } else if ((e.key === "ArrowLeft" || e.key === "ArrowRight") && !ownsKey(e.target, OWNS_ARROWS)) {
        e.preventDefault();
        const step = (e.shiftKey ? 0.1 : 0.01) * (e.key === "ArrowLeft" ? -1 : 1);
        dispatch({ type: "nudge", edge: e.altKey ? "end" : "begin", delta: step });
      } else if (e.key === "[" || e.key === "]") {
        dispatch({ type: "selectStep", delta: e.key === "[" ? -1 : 1 });
      }
    };
    const onKeyUp = (e: KeyboardEvent) => {
      if (isTyping(e.target)) return;
      if (e.key === " " && (latest.current.state.tap || !spaceIsOwned(e))) e.preventDefault();
      if (latest.current.state.tap && TAP_KEYS.has(e.key)) dispatch({ type: "tapUp", time: player.time });
    };
    window.addEventListener("keydown", onKeyDown);
    window.addEventListener("keyup", onKeyUp);
    window.addEventListener("pointerdown", onPointerDown, true);
    return () => {
      window.removeEventListener("keydown", onKeyDown);
      window.removeEventListener("keyup", onKeyUp);
      window.removeEventListener("pointerdown", onPointerDown, true);
    };
  }, [player, save]);

  const words = allLines(doc).flatMap((l) => [...l.words, ...l.background]);
  const timedCount = words.filter((w) => w.begin !== null && w.end !== null).length;
  const lowCount = Object.values(state.confidence).filter((c) => c < LOW_CONFIDENCE).length;
  const overlapCount = allLines(doc).flatMap((l) => [...overlapping(l.words), ...overlapping(l.background)]).filter(Boolean).length;

  return (
    <div className="app" style={{ "--timeline-h": `${timelineHeight(layout.waveHeight, layout.lanes)}px` } as React.CSSProperties}>
      <TopBar
        language={language}
        canSync={!syncBlocker}
        syncHint={syncBlocker ?? "Align every line to the audio"}
        aligning={align !== null}
        onNew={async () => (await discardOk()) && loadDoc(newDoc(language, []), null)}
        onOpenAudio={() => void openAudio(null)}
        onOpenLink={() => setLinking({ initial: null })}
        onImport={() => setImporting(true)}
        onOpenTtml={() => void openTtml()}
        onSave={() => void save(false)}
        onExport={() => void save(true)}
        onSongInfo={() => setEditingInfo(true)}
        onLanguage={(code) => dispatch({ type: "setLanguage", language: code })}
        onBatch={inTauri ? () => setBatch(true) : null}
        onModels={() => setDrawer((d) => !d)}
        onSettings={() => setSettings(true)}
        onSync={() => void runAlign(null)}
      />
      <main
        className="workspace"
        ref={workspaceRef}
        style={{ gridTemplateColumns: `minmax(0, ${layout.lyricsShare}fr) auto minmax(0, ${1 - layout.lyricsShare}fr)` }}
      >
        <section className="pane lyrics-pane" aria-label="Lyrics">
          <LyricsList doc={doc} selection={selection} confidence={state.confidence} tap={tap} dispatch={dispatch} onSeek={player.seek} />
        </section>
        <Splitter
          axis="x"
          label="Resize the lyrics and preview panels"
          value={[layout.lyricsShare * 100, SHARE_RANGE[0] * 100, SHARE_RANGE[1] * 100]}
          onDrag={(delta, phase) => {
            if (phase === "start") layoutAtDragStart.current = layout;
            const width = workspaceRef.current?.clientWidth || 1;
            setLayout({ ...layout, lyricsShare: layoutAtDragStart.current.lyricsShare + delta / width });
          }}
          onKeyStep={(delta) => setLayout({ ...layout, lyricsShare: layout.lyricsShare + delta / (workspaceRef.current?.clientWidth || 1) })}
          onReset={() => setLayout({ ...layout, lyricsShare: DEFAULT_LAYOUT.lyricsShare })}
        />
        <section className="pane karaoke-pane" aria-label="Preview">
          <Karaoke doc={doc} player={player} />
        </section>
      </main>
      <Splitter
        axis="y"
        label={`Resize the ${layout.view}`}
        value={[layout.waveHeight, ...waveRange(layout.lanes, window.innerHeight)]}
        onDrag={(delta, phase) => {
          if (phase === "start") layoutAtDragStart.current = layout;
          setLayout({ ...layout, waveHeight: layoutAtDragStart.current.waveHeight - delta });
        }}
        onKeyStep={(delta) => setLayout({ ...layout, waveHeight: layout.waveHeight - delta })}
        onReset={() => setLayout({ ...layout, waveHeight: DEFAULT_LAYOUT.waveHeight })}
      />
      <section className="editor-bottom">
        <Transport
          player={player}
          duration={audio?.duration ?? 0}
          doc={doc}
          selection={selection}
          tapping={tap !== null}
          hasAudio={audio !== null}
          canUndo={state.past.length > 0}
          canRedo={state.future.length > 0}
          canRealign={selection.lines.length > 0 && align === null}
          dispatch={dispatch}
          onTap={toggleTap}
          onRealign={() => void runAlign(selection.lines)}
          onError={notify}
        />
        {audio ? (
          <Timeline
            audio={audio}
            player={player}
            doc={doc}
            selection={selection}
            confidence={state.confidence}
            lanes={layout.lanes}
            view={layout.view}
            dispatch={dispatch}
            onLanes={(lanes) => setLayout({ ...layout, lanes })}
            onView={(view) => setLayout({ ...layout, view })}
          />
        ) : (
          <div className="timeline-empty">
            <button onClick={() => void openAudio(null)}>
              <Icon name="audio" />
              Open the song's audio
            </button>
            <button onClick={() => setLinking({ initial: null })}>
              <Icon name="download" />
              Open a Spotify or YouTube link
            </button>
            {DEMO_AUDIO_PATH && (
              <button className="ghost" onClick={() => void openAudio(DEMO_AUDIO_PATH)}>
                Load demo audio (mock)
              </button>
            )}
          </div>
        )}
      </section>
      <StatusBar
        fileName={fileName}
        dirty={dirty}
        align={align}
        onCancelAlign={() => void call("cancel_align")}
        modelsLabel={modelsLabel}
        audioLabel={audio ? `${fileNameOf(audio.path)} · ${formatClock(audio.duration)}` : "No audio"}
        wordStats={`${timedCount}/${words.length} words timed${lowCount ? ` · ${lowCount} to check` : ""}${overlapCount ? ` · ${overlapCount} out of order` : ""}`}
      />
      {drawer && <ModelsPanel models={models} onClose={() => setDrawer(false)} confirm={confirm} />}
      {settings && <SettingsDialog onClose={() => setSettings(false)} onError={notify} />}
      {editingInfo && (
        <SongInfoDialog
          doc={doc}
          audioName={audio ? fileNameOf(audio.path) : null}
          onClose={() => setEditingInfo(false)}
          onSave={(info, songwriters, agents) => dispatch({ type: "setSongInfo", info, songwriters, agents })}
        />
      )}
      {linking && (
        <LinkDialog initial={linking.initial} onFetched={openRemote} onClose={() => setLinking(null)} onError={notify} />
      )}
      {importing && (
        <ImportDialog
          language={language}
          onClose={() => setImporting(false)}
          onError={notify}
          onImport={async (next) => {
            if (!(await discardOk())) return;
            setImporting(false);
            loadDoc(next, null);
          }}
        />
      )}
      <BatchDialog
        visible={batch}
        dropped={dropped}
        dragging={dragging}
        language={language}
        alignerId={aligner?.id ?? null}
        separatorId={models.active.separator}
        blocker={modelBlocker}
        modelsLabel={modelsLabel}
        onClose={() => setBatch(false)}
        onError={notify}
        onOpen={async (audioPath, ttml, next) => {
          if (!(await discardOk())) return;
          setBatch(false);
          loadDoc(next, ttml);
          await openAudio(audioPath);
        }}
      />
      {dragging && !batch && <div className="drop-hint">Drop one audio or lyrics file to open it, or several to sync them in a batch</div>}
      <UpdateNotice onError={notify} />
      <Toasts toasts={toasts} dismiss={dismiss} />
      {confirmElement}
    </div>
  );
}
