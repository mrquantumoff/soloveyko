import { useEffect, useRef, useState } from "react";
import type { FetchProgress, RemoteAudio } from "../api";
import { call, on } from "../backend";
import { FETCH_LABEL, isLink } from "../links";
import { Icon, Modal } from "../ui";

interface Props {
  /** A link to fetch straight away, e.g. reopening a song a batch synced from a link. */
  initial: string | null;
  onFetched: (remote: RemoteAudio) => Promise<void>;
  onClose: () => void;
  onError: (message: string) => void;
}

export function LinkDialog({ initial, onFetched, onClose, onError }: Props) {
  const [link, setLink] = useState(initial ?? "");
  const [progress, setProgress] = useState<FetchProgress | "starting" | null>(null);
  const started = useRef(false);

  useEffect(() => {
    const sub = on("fetch-progress", (p) => setProgress((running) => (running === null ? null : p)));
    return () => void sub.then((off) => off());
  }, []);

  const fetch = async (source: string) => {
    setProgress("starting");
    try {
      await onFetched(await call("fetch_audio", { source }));
      onClose();
    } catch (e) {
      if (!/cancel/i.test(String(e))) onError(String(e));
      setProgress(null);
    }
  };

  useEffect(() => {
    if (initial && !started.current) {
      started.current = true;
      void fetch(initial);
    }
  });

  const cancel = () => {
    if (progress) void call("cancel_fetch");
    onClose();
  };

  return (
    <Modal
      title="Open a song from a link"
      onClose={cancel}
      footer={
        <>
          {progress && (
            <span className="align-status">
              <span>{progress === "starting" ? "Starting…" : FETCH_LABEL[progress.stage]}</span>
              <span className="progress small">
                <span className="progress-bar" style={{ width: `${progress === "starting" ? 0 : progress.progress * 100}%` }} />
              </span>
            </span>
          )}
          <span className="spacer" />
          <button onClick={cancel}>Cancel</button>
          <button className="primary" disabled={!isLink(link) || progress !== null} onClick={() => void fetch(link.trim())}>
            <Icon name="download" />
            Open
          </button>
        </>
      }
    >
      <p className="muted">
        Paste a Spotify track link, or a YouTube or other link that yt-dlp can download. For Spotify, the app finds the YouTube upload with the same
        length. The download is deleted when you open other audio or close the app.
      </p>
      <input
        className="link-input"
        value={link}
        onChange={(e) => setLink(e.target.value)}
        onKeyDown={(e) => e.key === "Enter" && isLink(link) && progress === null && void fetch(link.trim())}
        placeholder="https://open.spotify.com/track/…"
        aria-label="Song link"
        disabled={progress !== null}
        autoFocus
        spellCheck={false}
      />
    </Modal>
  );
}
