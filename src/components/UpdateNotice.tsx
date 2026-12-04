import { useEffect, useState } from "react";
import type { UpdateInfo, UpdateProgress } from "../api";
import { call, on } from "../backend";
import { Icon } from "../ui";

const CHECK_DELAY_MS = 4000;

/** Offers a newer public release once per launch and installs it on request. */
export function UpdateNotice({ onError }: { onError: (message: string) => void }) {
  const [update, setUpdate] = useState<UpdateInfo | null>(null);
  const [progress, setProgress] = useState<UpdateProgress | "starting" | null>(null);

  useEffect(() => {
    const timer = setTimeout(() => {
      call("check_update")
        .then(setUpdate)
        .catch((e) => console.warn("Update check failed:", e));
    }, CHECK_DELAY_MS);
    return () => clearTimeout(timer);
  }, []);

  useEffect(() => {
    const sub = on("update-progress", setProgress);
    return () => void sub.then((off) => off());
  }, []);

  if (!update) return null;

  const install = async () => {
    setProgress("starting");
    try {
      await call("install_update");
    } catch (e) {
      setProgress(null);
      setUpdate(null);
      onError(`Couldn't install the update: ${String(e)}`);
    }
  };

  const pct = progress && progress !== "starting" && progress.total ? Math.round((progress.downloaded / progress.total) * 100) : null;
  return (
    <div className="update-notice" role="status">
      <Icon name="download" />
      <span>
        {progress ? (pct === null ? "Downloading the update…" : `Downloading the update… ${pct}%`) : `Soloveyko ${update.version} is available (you have ${update.currentVersion}).`}
      </span>
      {!progress && (
        <>
          <button className="primary" onClick={() => void install()}>
            Install and restart
          </button>
          <button className="icon-btn" onClick={() => setUpdate(null)} aria-label="Not now" title="Not now">
            <Icon name="close" size={14} />
          </button>
        </>
      )}
    </div>
  );
}
