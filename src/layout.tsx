import { useEffect, useRef, useState } from "react";

/** Heights of the timeline's word lanes and the gap between them, in CSS pixels. */
export interface Lanes {
  main: number;
  bg: number;
  gap: number;
}

export type TimelineView = "waveform" | "spectrogram";

/** Panel and timeline sizes the user set, kept across sessions. */
export interface Layout {
  /** Share of the workspace width taken by the lyrics list. */
  lyricsShare: number;
  /** Height of the timeline in CSS pixels. */
  timelineHeight: number;
  lanes: Lanes;
  view: TimelineView;
}

const STORAGE_KEY = "soloveyko.layout";
export const DEFAULT_LANES: Lanes = { main: 36, bg: 26, gap: 10 };
export const LANE_RANGE: Record<keyof Lanes, readonly [number, number]> = { main: [20, 80], bg: [14, 60], gap: [0, 48] };
export const DEFAULT_LAYOUT: Layout = { lyricsShare: 0.55, timelineHeight: 300, lanes: DEFAULT_LANES, view: "waveform" };
const SHARE_RANGE = [0.2, 0.8] as const;
const MIN_TIMELINE = 120;
/** Room kept for the top bar, transport, status bar and a usable lyrics pane. */
const RESERVED_HEIGHT = 320;

const clamp = (v: number, lo: number, hi: number) => Math.min(hi, Math.max(lo, v));

export function clampLayout(layout: Layout, windowHeight: number): Layout {
  return {
    lyricsShare: clamp(layout.lyricsShare, ...SHARE_RANGE),
    timelineHeight: Math.round(clamp(layout.timelineHeight, MIN_TIMELINE, Math.max(MIN_TIMELINE, windowHeight - RESERVED_HEIGHT))),
    lanes: {
      main: Math.round(clamp(layout.lanes.main, ...LANE_RANGE.main)),
      bg: Math.round(clamp(layout.lanes.bg, ...LANE_RANGE.bg)),
      gap: Math.round(clamp(layout.lanes.gap, ...LANE_RANGE.gap)),
    },
    view: layout.view === "spectrogram" ? "spectrogram" : "waveform",
  };
}

function readStored(): Layout {
  try {
    const raw = localStorage.getItem(STORAGE_KEY);
    if (!raw) return DEFAULT_LAYOUT;
    const stored = JSON.parse(raw) as Partial<Layout>;
    return { ...DEFAULT_LAYOUT, ...stored, lanes: { ...DEFAULT_LANES, ...stored.lanes } };
  } catch {
    return DEFAULT_LAYOUT;
  }
}

export function useLayout(): [Layout, (next: Layout) => void] {
  const [layout, setLayout] = useState(() => clampLayout(readStored(), window.innerHeight));
  useEffect(() => {
    try {
      localStorage.setItem(STORAGE_KEY, JSON.stringify(layout));
    } catch {
      // Storage can be unavailable; the sizes then last for this session only.
    }
  }, [layout]);
  useEffect(() => {
    const onResize = () => setLayout((l) => clampLayout(l, window.innerHeight));
    window.addEventListener("resize", onResize);
    return () => window.removeEventListener("resize", onResize);
  }, []);
  return [layout, (next) => setLayout(clampLayout(next, window.innerHeight))];
}

interface SplitterProps {
  /** "x" resizes widths (a vertical bar), "y" resizes heights. */
  axis: "x" | "y";
  label: string;
  /** Called with the pointer's distance from where the drag started, in CSS pixels. */
  onDrag: (delta: number, phase: "start" | "move") => void;
  onReset: () => void;
  onKeyStep: (delta: number) => void;
}

export function Splitter({ axis, label, onDrag, onReset, onKeyStep }: SplitterProps) {
  const start = useRef<number | null>(null);
  const pos = (e: React.PointerEvent) => (axis === "x" ? e.clientX : e.clientY);
  const keys = axis === "x" ? ["ArrowLeft", "ArrowRight"] : ["ArrowUp", "ArrowDown"];
  return (
    <div
      role="separator"
      tabIndex={0}
      aria-label={label}
      aria-orientation={axis === "x" ? "vertical" : "horizontal"}
      className={`splitter ${axis}`}
      title="Drag to resize. Double-click to reset."
      onPointerDown={(e) => {
        if (e.button !== 0) return;
        e.preventDefault();
        e.currentTarget.setPointerCapture(e.pointerId);
        start.current = pos(e);
        onDrag(0, "start");
      }}
      onPointerMove={(e) => {
        if (start.current !== null) onDrag(pos(e) - start.current, "move");
      }}
      onPointerUp={() => (start.current = null)}
      onPointerCancel={() => (start.current = null)}
      onDoubleClick={onReset}
      onKeyDown={(e) => {
        const i = keys.indexOf(e.key);
        if (i < 0) return;
        e.preventDefault();
        onKeyStep((i === 0 ? -1 : 1) * (e.shiftKey ? 80 : 20));
      }}
    />
  );
}
