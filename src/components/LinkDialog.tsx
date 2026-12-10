import { useEffect, useRef, useState } from "react";
import type { FetchProgress, RemoteAudio, Video } from "../api";
import { call, on } from "../backend";
import { FETCH_LABEL, isLink } from "../links";
import { Icon, Modal, Progress } from "../ui";

interface Props {
  /** A link to fetch straight away, e.g. reopening a song a batch synced from a link. */
  initial: string | null;
  onFetched: (remote: RemoteAudio) => Promise<void>;
  onClose: () => void;
  onError: (message: string) => void;
}

const minutes = (t: number) => `${Math.floor(t / 60)}:${String(Math.round(t % 60)).padStart(2, "0")}`;

type Busy = { kind: "searching" } | { kind: "fetching"; source: string; progress: FetchProgress | null } | null;

export function LinkDialog({ initial, onFetched, onClose, onError }: Props) {
  const [text, setText] = useState(initial ?? "");
  const [results, setResults] = useState<Video[] | null>(null);
  const [busy, setBusy] = useState<Busy>(null);
  const started = useRef(false);
  const query = text.trim();
  const link = isLink(query);

  useEffect(() => {
    const sub = on("fetch-progress", (progress) => setBusy((b) => (b?.kind === "fetching" ? { ...b, progress } : b)));
    return () => void sub.then((off) => off());
  }, []);

  const fetch = async (source: string) => {
    if (busy) return;
    setBusy({ kind: "fetching", source, progress: null });
    try {
      await onFetched(await call("fetch_audio", { source }));
      onClose();
    } catch (e) {
      if (!/cancel/i.test(String(e))) onError(String(e));
      setBusy(null);
    }
  };

  const search = async () => {
    setBusy({ kind: "searching" });
    try {
      setResults(await call("search_youtube", { query }));
    } catch (e) {
      if (!/cancel/i.test(String(e))) onError(String(e));
    }
    setBusy(null);
  };

  const submit = () => {
    if (!query || busy) return;
    if (link) void fetch(query);
    else void search();
  };

  useEffect(() => {
    if (initial && !started.current) {
      started.current = true;
      void fetch(initial);
    }
  });

  const cancel = () => {
    if (busy) void call("cancel_fetch");
    onClose();
  };

  const progress = busy?.kind === "fetching" ? busy.progress : null;
  const announcement = busy
    ? busy.kind === "searching"
      ? "Searching YouTube…"
      : progress
        ? FETCH_LABEL[progress.stage]
        : "Starting…"
    : results === null
      ? ""
      : results.length === 0
        ? "YouTube found nothing for that."
        : `${results.length} YouTube result${results.length === 1 ? "" : "s"}`;
  return (
    <Modal
      title="Open a song from a link"
      onClose={cancel}
      footer={
        <>
          <span className="align-status">
            <span className={busy ? undefined : "sr-only"} role="status">
              {announcement}
            </span>
            {busy?.kind === "fetching" && <Progress small label="Download progress" value={progress?.progress ?? 0} />}
          </span>
          <span className="spacer" />
          <button onClick={cancel}>Cancel</button>
          <button className="primary" disabled={!query} aria-disabled={busy !== null} onClick={submit}>
            <Icon name={link || !query ? "download" : "search"} />
            {link || !query ? "Open" : "Search"}
          </button>
        </>
      }
    >
      <p className="muted">
        Paste a Spotify track link or any link yt-dlp can download, or type a song to search YouTube. For Spotify, the app finds the YouTube upload with
        the same length. The download is deleted when you open other audio or close the app.
      </p>
      <input
        className="link-input"
        value={text}
        onChange={(e) => setText(e.target.value)}
        onKeyDown={(e) => e.key === "Enter" && submit()}
        placeholder="Spotify or YouTube link, or artist and title"
        aria-label="Song link or search"
        readOnly={busy !== null}
        aria-busy={busy !== null}
        autoFocus
        spellCheck={false}
      />
      {results !== null &&
        (results.length === 0 ? (
          <p className="muted">YouTube found nothing for that.</p>
        ) : (
          <ul className="search-results" aria-label="YouTube results">
            {results.map((v) => (
              <li key={v.url}>
                <button
                  className={busy?.kind === "fetching" && busy.source === v.url ? "search-result chosen" : "search-result"}
                  aria-disabled={busy !== null}
                  onClick={() => void fetch(v.url)}
                  title={v.url}
                >
                  {v.thumbnail ? <img src={v.thumbnail} alt="" loading="lazy" referrerPolicy="no-referrer" /> : <span className="thumb-blank" />}
                  <span className="search-result-text">
                    <span className="search-result-title">{v.title}</span>
                    <span className="muted">
                      {v.channel || "YouTube"} · {minutes(v.duration)}
                    </span>
                  </span>
                </button>
              </li>
            ))}
          </ul>
        ))}
    </Modal>
  );
}
