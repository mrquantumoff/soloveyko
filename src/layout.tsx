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
  /** Height of the waveform or spectrogram in CSS pixels; the timeline grows around it. */
  waveHeight: number;
  lanes: Lanes;
  view: TimelineView;
}

const STORAGE_KEY = "soloveyko.layout";
export const DEFAULT_LANES: Lanes = { main: 36, bg: 26, gap: 10 };
export const LANE_RANGE: Record<keyof Lanes, readonly [number, number]> = { main: [20, 80], bg: [14, 60], gap: [0, 48] };
export const DEFAULT_LAYOUT: Layout = { lyricsShare: 0.55, waveHeight: 160, lanes: DEFAULT_LANES, view: "waveform" };
export const SHARE_RANGE = [0.2, 0.8] as const;
const MIN_WAVE = 40;
/** Room kept for the top bar, transport, status bar and a usable lyrics pane. */
const RESERVED_HEIGHT = 320;

/** The timeline canvas, top down: ruler, waveform, line spans, main words, the gap, adlibs, then room for the scrollbar. */
export const RULER = 18;
export const WAVE_TOP = RULER + 4;
export const LANE_GAP = 4;
export const LINE_ROW = 18;
export const BOTTOM_PAD = 16;
/** The canvas is this much shorter than the timeline element. */
export const CANVAS_INSET = 2;

/** Height of the timeline element holding a `wave`-tall waveform above `lanes`. */
export function timelineHeight(wave: number, lanes: Lanes): number {
  return CANVAS_INSET + WAVE_TOP + wave + LANE_GAP + LINE_ROW + LANE_GAP + lanes.main + lanes.gap + lanes.bg + BOTTOM_PAD;
}

/** Waveform heights that leave the rest of the window usable. */
export function waveRange(lanes: Lanes, windowHeight: number): readonly [number, number] {
  return [MIN_WAVE, Math.max(MIN_WAVE, windowHeight - RESERVED_HEIGHT - timelineHeight(0, lanes))];
}

const clamp = (v: number, lo: number, hi: number) => Math.min(hi, Math.max(lo, v));

/** Where each row under the waveform sits in a `height`-tall canvas, built up from the bottom. */
export function laneRows(height: number, lanes: Lanes): Record<"line" | "main" | "bg", { top: number; height: number }> {
  const bg = height - BOTTOM_PAD - lanes.bg;
  const main = bg - lanes.gap - lanes.main;
  const line = main - LANE_GAP - LINE_ROW;
  return { line: { top: line, height: LINE_ROW }, main: { top: main, height: lanes.main }, bg: { top: bg, height: lanes.bg } };
}

export type LaneEdge = keyof Lanes;
/** How close to a lane handle, in CSS pixels, the pointer must be to grab it. */
export const HANDLE_PX = 4;

/**
 * Each handle sits on the top edge of the lane it sizes. The timeline is anchored to the bottom of
 * the window, so a lane grows upwards and its top edge, the handle, moves with the pointer.
 */
export function laneHandles(height: number, lanes: Lanes): [LaneEdge, number][] {
  const rows = laneRows(height, lanes);
  return [
    ["main", rows.line.top - LANE_GAP / 2],
    ["gap", rows.main.top + rows.main.height],
    ["bg", rows.bg.top],
  ];
}

export function laneHandleAt(y: number, height: number, lanes: Lanes): LaneEdge | null {
  // With little or no gap the gap and adlib handles meet: the gap's takes the side above the gap, the adlib's the side below.
  const split = lanes.gap < 2 * HANDLE_PX ? HANDLE_PX / 2 : 0;
  const nudge: Record<LaneEdge, number> = { main: 0, gap: -split, bg: split };
  let best: LaneEdge | null = null;
  let dist = HANDLE_PX;
  for (const [edge, hy] of laneHandles(height, lanes)) {
    const d = Math.abs(y - hy - nudge[edge]);
    if (d <= dist) [best, dist] = [edge, d];
  }
  return best;
}

/** `lanes` after dragging `edge`'s handle `dy` pixels down from where it was when that lane was `start` tall. */
export function dragLane(lanes: Lanes, edge: LaneEdge, start: number, dy: number): Lanes {
  return { ...lanes, [edge]: Math.round(clamp(start - dy, ...LANE_RANGE[edge])) };
}

export function clampLayout(layout: Layout, windowHeight: number): Layout {
  const lanes = {
    main: Math.round(clamp(layout.lanes.main, ...LANE_RANGE.main)),
    bg: Math.round(clamp(layout.lanes.bg, ...LANE_RANGE.bg)),
    gap: Math.round(clamp(layout.lanes.gap, ...LANE_RANGE.gap)),
  };
  return {
    lyricsShare: clamp(layout.lyricsShare, ...SHARE_RANGE),
    waveHeight: Math.round(clamp(layout.waveHeight, ...waveRange(lanes, windowHeight))),
    lanes,
    view: layout.view === "spectrogram" ? "spectrogram" : "waveform",
  };
}

function readStored(): Layout {
  try {
    const raw = localStorage.getItem(STORAGE_KEY);
    if (!raw) return DEFAULT_LAYOUT;
    const stored = JSON.parse(raw) as Partial<Layout> & { timelineHeight?: number };
    const lanes = { ...DEFAULT_LANES, ...stored.lanes };
    // Before 0.3 the whole timeline's height was stored; keep the waveform the size it was.
    const waveHeight = stored.waveHeight ?? (stored.timelineHeight ? stored.timelineHeight - timelineHeight(0, lanes) : DEFAULT_LAYOUT.waveHeight);
    return { lyricsShare: stored.lyricsShare ?? DEFAULT_LAYOUT.lyricsShare, waveHeight, lanes, view: stored.view ?? DEFAULT_LAYOUT.view };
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
  /** Size an arrow key moves by, in CSS pixels; Shift moves four times as far. */
  step?: number;
  /** The size this splitter controls, for assistive tech: current, smallest, largest. */
  value?: readonly [now: number, min: number, max: number];
  className?: string;
  style?: React.CSSProperties;
}

export function Splitter({ axis, label, onDrag, onReset, onKeyStep, step = 20, value, className = "", style }: SplitterProps) {
  const start = useRef<number | null>(null);
  const pos = (e: React.PointerEvent) => (axis === "x" ? e.clientX : e.clientY);
  const keys = axis === "x" ? ["ArrowLeft", "ArrowRight"] : ["ArrowUp", "ArrowDown"];
  return (
    <div
      role="separator"
      tabIndex={0}
      aria-label={label}
      aria-orientation={axis === "x" ? "vertical" : "horizontal"}
      aria-valuenow={value && Math.round(value[0])}
      aria-valuemin={value && Math.round(value[1])}
      aria-valuemax={value && Math.round(value[2])}
      className={`splitter ${axis} ${className}`}
      style={style}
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
        onKeyStep((i === 0 ? -1 : 1) * (e.shiftKey ? step * 4 : step));
      }}
    />
  );
}
