import type { AlignProgress, AlignStage } from "../api";

export const STAGE_LABEL: Record<AlignStage, string> = {
  "loading-model": "Loading model",
  decoding: "Decoding audio",
  separating: "Separating vocals",
  analyzing: "Analyzing",
  aligning: "Aligning words",
};

interface Props {
  fileName: string;
  dirty: boolean;
  align: AlignProgress | "starting" | null;
  onCancelAlign: () => void;
  modelsLabel: string;
  audioLabel: string;
  wordStats: string;
}

export function StatusBar(p: Props) {
  return (
    <footer className="statusbar">
      <span className={`doc-name ${p.dirty ? "dirty" : ""}`} title={p.dirty ? "Unsaved changes" : "Saved"}>
        {p.fileName}
        {p.dirty && <span className="dirty-dot" aria-label="Unsaved changes" />}
      </span>
      <span className="muted">{p.wordStats}</span>
      {p.align && (
        <span className="align-status">
          <span>{p.align === "starting" ? "Starting…" : STAGE_LABEL[p.align.stage]}</span>
          <span className="progress small">
            <span className="progress-bar" style={{ width: `${p.align === "starting" ? 0 : p.align.progress * 100}%` }} />
          </span>
          <button className="text-btn" onClick={p.onCancelAlign}>
            Cancel
          </button>
        </span>
      )}
      <span className="spacer" />
      <span className="muted">{p.modelsLabel}</span>
      <span className="muted">{p.audioLabel}</span>
    </footer>
  );
}
