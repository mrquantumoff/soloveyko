import { useState, type Dispatch } from "react";
import type { LyricsDoc } from "../lyrics/model";
import { wordAt } from "../editor/doc";
import type { Action, Selection } from "../editor/state";
import { usePlaybackRate, usePlayerTime, usePlaying, useVolume, type Player } from "../player";
import { Icon, formatClock } from "../ui";

interface Props {
  player: Player;
  duration: number;
  doc: LyricsDoc;
  selection: Selection;
  tapping: boolean;
  hasAudio: boolean;
  canUndo: boolean;
  canRedo: boolean;
  canRealign: boolean;
  dispatch: Dispatch<Action>;
  onTap: () => void;
  onRealign: () => void;
  onError: (message: string) => void;
}

function Clock({ player, duration }: { player: Player; duration: number }) {
  const t = usePlayerTime(player);
  return (
    <span className="clock">
      {formatClock(t)} <span className="muted">/ {formatClock(duration)}</span>
    </span>
  );
}

interface NumberFieldProps {
  value: number | null;
  step: number;
  min?: number;
  /** Shown when the typed text isn't a number at or above `min`; the field then goes back to `value`. */
  invalid: string;
  label?: string;
  onChange: (n: number) => void;
  onError: (message: string) => void;
}

/** A number input that commits on blur or Enter, and says why when it can't. */
function NumberField({ value, step, min, invalid, label, onChange, onError }: NumberFieldProps) {
  return (
    <input
      key={value ?? "none"}
      type="number"
      step={step}
      min={min}
      defaultValue={value ?? ""}
      disabled={value === null}
      aria-label={label}
      onKeyDown={(e) => e.key === "Enter" && e.currentTarget.blur()}
      onBlur={(e) => {
        const n = e.target.valueAsNumber;
        if (Number.isFinite(n) && (min === undefined || n >= min)) {
          if (n !== value) onChange(n);
          return;
        }
        e.target.value = value === null ? "" : String(value);
        onError(invalid);
      }}
    />
  );
}

function TimeField({ label, value, onChange, onError }: { label: string; value: number | null; onChange: (t: number) => void; onError: (message: string) => void }) {
  return (
    <label className="time-field">
      <span>{label}</span>
      <NumberField value={value} step={0.01} min={0} invalid={`${label} must be a time in seconds, 0 or more.`} onChange={onChange} onError={onError} />
    </label>
  );
}

const RATES = [0.25, 0.5, 0.75, 0.9, 1, 1.25, 1.5, 2];

function Speed({ player }: { player: Player }) {
  const rate = usePlaybackRate(player);
  return (
    <select className="speed" value={rate} onChange={(e) => player.setRate(Number(e.target.value))} aria-label="Playback speed" title="Playback speed; pitch stays the same">
      {RATES.map((r) => (
        <option key={r} value={r}>
          {r}×
        </option>
      ))}
    </select>
  );
}

function Volume({ player }: { player: Player }) {
  const volume = useVolume(player);
  return (
    <label className="volume" title={`Volume ${Math.round(volume * 100)}%`}>
      <span className="unit">Vol</span>
      <input type="range" min={0} max={1} step={0.01} value={volume} onChange={(e) => player.setVolume(Number(e.target.value))} aria-label="Volume" />
    </label>
  );
}

export function Transport(p: Props) {
  const playing = usePlaying(p.player);
  const [gapMs, setGapMs] = useState(300);
  const [offsetMs, setOffsetMs] = useState(0);
  const ref = p.selection.word;
  const word = ref ? wordAt(p.doc, ref) : undefined;
  const scope = p.selection.lines.length > 0 ? p.selection.lines : null;

  return (
    <div className="transport">
      <button className="icon-btn play" onClick={p.player.toggle} disabled={!p.hasAudio} aria-label={playing ? "Pause" : "Play"} title="Play/pause (Space)">
        <Icon name={playing ? "pause" : "play"} size={18} />
      </button>
      <Clock player={p.player} duration={p.duration} />
      <Speed player={p.player} />
      <Volume player={p.player} />
      <span className="divider" />
      <button className={p.tapping ? "active" : ""} onClick={p.onTap} disabled={!p.hasAudio && !p.tapping} title="Tap sync: press Space or J on each word; hold for sustained words. Esc stops.">
        <Icon name="tap" />
        {p.tapping ? "Stop tapping" : "Tap sync"}
      </button>
      <button onClick={p.onRealign} disabled={!p.canRealign} title="Re-run alignment on the selected lines only">
        <Icon name="realign" />
        Re-align {p.selection.lines.length > 1 ? `${p.selection.lines.length} lines` : "line"}
      </button>
      <span className="divider" />
      <div className="inspector" role="group" aria-label="Selected word">
        <span className={word ? "inspector-word" : "inspector-word none"}>{word ? word.text : "No word selected"}</span>
        <TimeField label="Begin" value={word?.begin ?? null} onChange={(t) => ref && p.dispatch({ type: "setTime", ref, edge: "begin", time: t })} onError={p.onError} />
        <TimeField label="End" value={word?.end ?? null} onChange={(t) => ref && p.dispatch({ type: "setTime", ref, edge: "end", time: t })} onError={p.onError} />
      </div>
      <span className="spacer" />
      <div className="tool">
        <NumberField value={offsetMs} step={10} label="Offset in milliseconds" invalid="The offset must be a number of milliseconds." onChange={setOffsetMs} onError={p.onError} />
        <span className="unit">ms</span>
        <button onClick={() => p.dispatch({ type: "offset", delta: offsetMs / 1000, lines: null })} disabled={offsetMs === 0} title="Shift every timing in the song">
          Offset all
        </button>
        {scope && (
          <button onClick={() => p.dispatch({ type: "offset", delta: offsetMs / 1000, lines: scope })} disabled={offsetMs === 0} title="Shift only the selected lines">
            Selected lines
          </button>
        )}
      </div>
      <div className="tool">
        <NumberField value={gapMs} step={50} min={0} label="Largest gap to fill in milliseconds" invalid="The gap must be a number of milliseconds, 0 or more." onChange={setGapMs} onError={p.onError} />
        <span className="unit">ms</span>
        <button onClick={() => p.dispatch({ type: "fillGaps", maxGap: gapMs / 1000 })} title="Extend each word to the next word's start when the gap is shorter than this">
          Fill gaps
        </button>
      </div>
      <span className="divider" />
      <button className="icon-btn" onClick={() => p.dispatch({ type: "undo" })} disabled={!p.canUndo} title="Undo (Ctrl+Z)" aria-label="Undo">
        <Icon name="undo" />
      </button>
      <button className="icon-btn" onClick={() => p.dispatch({ type: "redo" })} disabled={!p.canRedo} title="Redo (Ctrl+Shift+Z)" aria-label="Redo">
        <Icon name="redo" />
      </button>
    </div>
  );
}
