import { useCallback, useEffect, useLayoutEffect, useRef, useState, type Dispatch } from "react";
import type { AudioInfo } from "../api";
import type { Line, LyricsDoc, Seconds } from "../lyrics/model";
import { overlapping } from "../lyrics/ops";
import { LANES, allLines, laneWords, refKey, sameRef, wordAt, type Lane, type WordRef } from "../editor/doc";
import { LOW_CONFIDENCE, dragGesture, type Action, type Confidence, type Selection } from "../editor/state";
import { CANVAS_INSET, DEFAULT_LANES, LANE_GAP, LANE_RANGE, RULER, Splitter, WAVE_TOP, dragLane, laneHandleAt, laneHandles, laneRows, type LaneEdge, type Lanes, type TimelineView } from "../layout";
import { usePlayerTime, type Player } from "../player";
import { drawSpectrogram, loadSpectrogram, type SpectrogramImage } from "../spectrogram";
import { Icon } from "../ui";

interface Props {
  audio: AudioInfo;
  player: Player;
  doc: LyricsDoc;
  selection: Selection;
  confidence: Confidence;
  lanes: Lanes;
  view: TimelineView;
  dispatch: Dispatch<Action>;
  onLanes: (lanes: Lanes) => void;
  onView: (view: TimelineView) => void;
}

interface Box {
  x: number;
  y: number;
  w: number;
  h: number;
}

interface Hit extends Box {
  ref: WordRef;
}

interface LineHit extends Box {
  lineId: string;
}

type Drag =
  | ({ kind: "word"; ref: WordRef; mode: WordPart; begin: Seconds; end: Seconds } & Grab)
  /** Moves several words or lines together; `move` turns a time delta into the edit. */
  | ({ kind: "group"; move: (total: Seconds, step: Seconds, gesture: string) => Action; anchor: Seconds; minBegin: Seconds; applied: Seconds } & Grab)
  /** A selection box: times across, canvas pixels down. */
  | { kind: "box"; from: Seconds; to: Seconds; top: number; bottom: number; additive: boolean; moved: boolean }
  | { kind: "scrub" }
  /** Dragging a lane handle: the lane under it grows or shrinks so the handle follows the pointer. */
  | { kind: "resize"; edge: LaneEdge; startY: number; start: number };

/**
 * Where a word or line drag took hold. Nothing changes until the pointer travels CLICK_PX, so a click
 * never retimes what it selects.
 */
interface Grab {
  gesture: string;
  /** The document when the drag started; neighbours that give way are drawn from here, and so are snap targets. */
  doc: LyricsDoc;
  startX: number;
  startT: Seconds;
  moved: boolean;
  /** Set once the pointer is a snap distance from where it started; see `snapTargets`. */
  unstuck: boolean;
}

type WordPart = "begin" | "end" | "body";

/** Lane handles keyboard users can move; each sits on the top edge of the lane it sizes. */
const LANE_EDGES: [LaneEdge, string][] = [
  ["main", "Resize the main words lane"],
  ["gap", "Resize the gap between word lanes"],
  ["bg", "Resize the backing vocals lane"],
];

const SEEK_KEYS: Record<string, (t: Seconds, duration: Seconds, big: boolean) => Seconds> = {
  ArrowLeft: (t, _, big) => t - (big ? 5 : 1),
  ArrowRight: (t, _, big) => t + (big ? 5 : 1),
  ArrowDown: (t, _, big) => t - (big ? 5 : 1),
  ArrowUp: (t, _, big) => t + (big ? 5 : 1),
  PageDown: (t) => t - 10,
  PageUp: (t) => t + 10,
  Home: () => 0,
  End: (_, duration) => duration,
};

/** m:ss, so a focused slider isn't re-announced on every frame of playback. */
const wholeClock = (t: Seconds) => `${Math.floor(t / 60)}:${String(Math.floor(t % 60)).padStart(2, "0")}`;

/** The ruler as a slider, so the playhead can be moved without a pointer. */
function PlayheadSlider({ player, duration }: { player: Player; duration: Seconds }) {
  const t = usePlayerTime(player);
  return (
    <div
      role="slider"
      tabIndex={0}
      className="tl-playhead"
      style={{ height: RULER }}
      aria-label="Playhead"
      aria-valuemin={0}
      aria-valuemax={Math.round(duration)}
      aria-valuenow={Math.round(t)}
      aria-valuetext={`${wholeClock(t)} of ${wholeClock(duration)}`}
      onKeyDown={(e) => {
        const seek = SEEK_KEYS[e.key];
        if (!seek) return;
        e.preventDefault();
        player.seek(Math.min(duration, Math.max(0, seek(player.time, duration, e.shiftKey))));
      }}
    />
  );
}

/** Rows under the waveform: line spans, then main words, then backing vocals. */
type Row = Lane | "line";

const EDGE_PX = 6;
/** Words narrower than this are moved from inside and stretched from just outside their ends. */
const NARROW_PX = 8;
const HIT_MARGIN_PX = 3;
/** The shortest a word can be stretched or squeezed to by dragging an end. */
const MIN_WORD: Seconds = 0.02;
const CLICK_PX = 3;
const SNAP_PX = 8;
const MAX_PPS = 800;
const DEFAULT_PPS = 90;
const TICK_STEPS = [0.1, 0.25, 0.5, 1, 2, 5, 10, 15, 30, 60, 120];
const PALETTE = [
  "tl-bg",
  "tl-select-band",
  "tl-wave",
  "tl-wave-played",
  "tl-ruler",
  "tl-tick",
  "tl-word",
  "tl-word-active",
  "tl-word-low",
  "tl-word-bad",
  "tl-word-handle",
  "tl-word-handle-sel",
  "tl-word-edge",
  "tl-line",
  "tl-line-selected",
  "accent",
  "accent-contrast",
  "text",
  "text-muted",
  "playhead",
  "font-mono",
  "font-ui",
] as const;

let gestureCount = 0;

const overlaps = (a0: number, a1: number, b0: number, b1: number) => a0 < b1 && a1 > b0;

interface Track {
  begin: Seconds;
  end: Seconds;
  /** Which half of the row the span takes when it overlaps a neighbour, else null for the whole row. */
  half: 0 | 1 | null;
}

/**
 * Spans of `lines` in one row, keyed by line id. Lines overlap when one singer starts before another
 * finishes; an overlapping pair splits the row in two so neither hides the other.
 */
function rowTracks(lines: Line[], times: (line: Line) => Seconds[]): Map<string, Track> {
  const spans = lines.flatMap((line) => {
    const ts = times(line);
    return ts.length > 0 ? [{ id: line.id, begin: Math.min(...ts), end: Math.max(...ts) }] : [];
  });
  const out = new Map<string, Track>();
  let half: 0 | 1 = 0;
  spans.forEach(({ id, begin, end }, k) => {
    const overlapsPrev = k > 0 && begin < spans[k - 1]!.end;
    const overlapsNext = k + 1 < spans.length && spans[k + 1]!.begin < end;
    half = overlapsPrev ? (half === 0 ? 1 : 0) : 0;
    out.set(id, { begin, end, half: overlapsPrev || overlapsNext ? half : null });
  });
  return out;
}

/** The part of a `top`/`height` row a track takes. */
function trackBox(row: { top: number; height: number }, half: 0 | 1 | null): { top: number; height: number } {
  if (half === null) return row;
  const h = row.height / 2 - 1;
  return { top: row.top + half * (h + 2), height: h };
}

const timesOf = (words: { begin: Seconds | null; end: Seconds | null }[]) =>
  words.flatMap((wd) => (wd.begin !== null && wd.end !== null ? [wd.begin, wd.end] : []));
const wordTimes = (line: Line) => timesOf([...line.words, ...line.background]);

function snapTime(t: Seconds, candidates: Seconds[], tolerance: Seconds): Seconds | null {
  let best: Seconds | null = null;
  for (const c of candidates) if (Math.abs(c - t) <= tolerance && (best === null || Math.abs(c - t) < Math.abs(best - t))) best = c;
  return best;
}

function tickLabel(t: Seconds, step: number): string {
  const m = Math.floor(t / 60);
  const s = t - m * 60;
  const digits = step < 1 ? (step < 0.5 ? 2 : 1) : 0;
  return `${m}:${s.toFixed(digits).padStart(digits ? 3 + digits : 2, "0")}`;
}

export function Timeline(props: Props) {
  const { audio, player, selection } = props;
  const scrollRef = useRef<HTMLDivElement>(null);
  const canvasRef = useRef<HTMLCanvasElement>(null);
  const live = useRef(props);
  const hits = useRef<Hit[]>([]);
  const lineHits = useRef<LineHit[]>([]);
  const drag = useRef<Drag | null>(null);
  const [pps, setPps] = useState(DEFAULT_PPS);
  const ppsRef = useRef(pps);
  const [width, setWidth] = useState(0);
  const [spectrogram, setSpectrogram] = useState<{ path: string; image: SpectrogramImage | null; error: string | null } | null>(null);
  const spectrogramRef = useRef<SpectrogramImage | null>(null);
  const hoverEdge = useRef<LaneEdge | null>(null);

  const draw = useCallback(() => {
    const canvas = canvasRef.current;
    const scroller = scrollRef.current;
    if (!canvas || !scroller) return;
    const { audio, doc, selection, confidence, player, lanes, view } = live.current;
    const dpr = window.devicePixelRatio || 1;
    const w = scroller.clientWidth;
    const h = canvas.clientHeight;
    if (canvas.width !== Math.round(w * dpr) || canvas.height !== Math.round(h * dpr)) {
      canvas.width = Math.round(w * dpr);
      canvas.height = Math.round(h * dpr);
    }
    const ctx = canvas.getContext("2d");
    if (!ctx) return;
    const css = getComputedStyle(canvas);
    const palette = Object.fromEntries(PALETTE.map((name) => [name, css.getPropertyValue(`--${name}`).trim()])) as Record<(typeof PALETTE)[number], string>;
    const scale = ppsRef.current;
    const t0 = scroller.scrollLeft / scale;
    const t1 = t0 + w / scale;
    const x = (t: Seconds) => (t - t0) * scale;
    const now = player.time;

    ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
    ctx.clearRect(0, 0, w, h);
    ctx.fillStyle = palette["tl-bg"];
    ctx.fillRect(0, 0, w, h);

    const rows = laneRows(h, lanes);
    const waveTop = WAVE_TOP;
    const waveBottom = Math.max(waveTop, rows.line.top - LANE_GAP);
    const spec = view === "spectrogram" ? spectrogramRef.current : null;
    if (spec) drawSpectrogram(ctx, spec, t0, t1, x, waveTop, waveBottom - waveTop);
    const mid = (waveTop + waveBottom) / 2;
    const amp = (waveBottom - waveTop) / 2;

    ctx.fillStyle = palette["tl-select-band"];
    for (const line of allLines(doc)) {
      if (!selection.lines.includes(line.id)) continue;
      const times = wordTimes(line);
      if (times.length > 0) ctx.fillRect(x(Math.min(...times)), RULER, (Math.max(...times) - Math.min(...times)) * scale, h - RULER);
    }

    const played = palette["tl-wave-played"];
    const unplayed = palette["tl-wave"];
    for (let px = 0; px < w && !spec; px++) {
      const ta = t0 + px / scale;
      const a = Math.floor(ta * audio.peaksPerSecond);
      const b = Math.max(a + 1, Math.floor((ta + 1 / scale) * audio.peaksPerSecond));
      let peak = 0;
      for (let i = a; i < b && i < audio.peaks.length; i++) peak = Math.max(peak, audio.peaks[i] ?? 0);
      if (peak <= 0) continue;
      ctx.fillStyle = ta < now ? played : unplayed;
      ctx.fillRect(px, mid - peak * amp, 1, Math.max(1, peak * amp * 2));
    }

    const step = TICK_STEPS.find((s) => s * scale >= 70) ?? 300;
    ctx.fillStyle = palette["tl-ruler"];
    ctx.fillRect(0, 0, w, RULER);
    ctx.font = `10px ${palette["font-mono"] || "monospace"}`;
    ctx.textBaseline = "middle";
    for (let t = Math.floor(t0 / step) * step; t <= t1; t += step) {
      ctx.fillStyle = palette["tl-tick"];
      ctx.fillRect(Math.round(x(t)), RULER - 6, 1, 6);
      ctx.fillStyle = palette["text-muted"];
      ctx.fillText(tickLabel(t, step), x(t) + 3, RULER / 2);
    }

    const nextLineHits: LineHit[] = [];
    const lines = allLines(doc);
    const tracks = {
      line: rowTracks(lines, wordTimes),
      main: rowTracks(lines, (l) => timesOf(l.words)),
      bg: rowTracks(lines, (l) => timesOf(l.background)),
    } satisfies Record<Row, Map<string, Track>>;
    lines.forEach((line, i) => {
      const span = tracks.line.get(line.id);
      if (!span || span.end < t0 || span.begin > t1) return;
      const { top: by, height: bh } = trackBox(rows.line, span.half);
      const bx = x(span.begin);
      const bw = Math.max(3, (span.end - span.begin) * scale);
      ctx.fillStyle = selection.lines.includes(line.id) ? palette["tl-line-selected"] : palette["tl-line"];
      ctx.beginPath();
      ctx.roundRect(bx, by, bw, bh, 3);
      ctx.fill();
      if (bw > 18) {
        ctx.save();
        ctx.beginPath();
        ctx.rect(bx + 4, by, bw - 8, bh);
        ctx.clip();
        ctx.font = `${span.half === null ? 10 : 8}px ${palette["font-ui"] || "sans-serif"}`;
        ctx.fillStyle = palette["text-muted"];
        ctx.fillText(`${i + 1}  ${line.words.map((wd) => wd.text).join(" ")}`, bx + 5, by + bh / 2 + 1);
        ctx.restore();
      }
      nextLineHits.push({ lineId: line.id, x: bx, y: by, w: bw, h: bh });
    });
    lineHits.current = nextLineHits;

    const nextHits: Hit[] = [];
    const picked = new Set(selection.words.map(refKey));
    ctx.textBaseline = "middle";
    for (const line of lines) {
      const lineSelected = selection.lines.includes(line.id);
      for (const lane of LANES) {
        const { top, height: lh } = trackBox(rows[lane], tracks[lane].get(line.id)?.half ?? null);
        ctx.font = `${lh >= 32 ? 13 : lh >= 20 ? 11 : 9}px ${palette["font-ui"] || "sans-serif"}`;
        const words = laneWords(line, lane);
        const bad = overlapping(words);
        words.forEach((word, index) => {
          if (word.begin === null || word.end === null || word.end < t0 || word.begin > t1) return;
          const ref = { lineId: line.id, lane, index };
          const bx = x(word.begin);
          const bw = Math.max(3, (word.end - word.begin) * scale);
          const selected = sameRef(ref, selection.word) || picked.has(refKey(ref));
          const low = (confidence[refKey(ref)] ?? 0) < LOW_CONFIDENCE;
          ctx.fillStyle = selected ? palette["accent"] : bad[index] ? palette["tl-word-bad"] : low ? palette["tl-word-low"] : lineSelected ? palette["tl-word-active"] : palette["tl-word"];
          ctx.beginPath();
          ctx.roundRect(bx, top, bw, lh, 3);
          ctx.fill();
          if (!selected) {
            ctx.strokeStyle = palette["tl-word-edge"];
            ctx.lineWidth = 1;
            ctx.beginPath();
            ctx.roundRect(bx + 0.5, top + 0.5, bw - 1, lh - 1, 3);
            ctx.stroke();
          }
          ctx.fillStyle = selected ? palette["tl-word-handle-sel"] : palette["tl-word-handle"];
          ctx.fillRect(bx, top + 3, 2, lh - 6);
          ctx.fillRect(bx + bw - 2, top + 3, 2, lh - 6);
          if (bw > 14) {
            ctx.save();
            ctx.beginPath();
            ctx.rect(bx + 4, top, bw - 8, lh);
            ctx.clip();
            ctx.fillStyle = selected ? palette["accent-contrast"] : palette["text"];
            ctx.fillText(word.text, bx + 5, top + lh / 2 + 1);
            ctx.restore();
          }
          nextHits.push({ ref, x: bx, y: top, w: bw, h: lh });
        });
      }
    }
    hits.current = nextHits;

    ctx.fillStyle = palette["text-muted"];
    ctx.font = `600 10px ${palette["font-ui"] || "sans-serif"}`;
    ctx.fillText("BG", 4, rows.bg.top + rows.bg.height / 2);

    const box = drag.current?.kind === "box" && drag.current.moved ? drag.current : null;
    if (box) {
      const bx = x(Math.min(box.from, box.to));
      const by = Math.min(box.top, box.bottom);
      const [bw, bh] = [Math.abs(box.to - box.from) * scale, Math.abs(box.bottom - box.top)];
      ctx.fillStyle = palette["tl-select-band"];
      ctx.fillRect(bx, by, bw, bh);
      ctx.strokeStyle = palette["accent"];
      ctx.lineWidth = 1;
      ctx.strokeRect(bx + 0.5, by + 0.5, bw, bh);
    }

    const edge = drag.current?.kind === "resize" ? drag.current.edge : hoverEdge.current;
    const edgeY = laneHandles(h, lanes).find(([e]) => e === edge)?.[1];
    if (edgeY !== undefined) {
      ctx.fillStyle = palette["accent"];
      ctx.fillRect(0, Math.round(edgeY) - 1, w, 2);
    }

    const px = x(now);
    if (px >= 0 && px <= w) {
      ctx.fillStyle = palette["playhead"];
      ctx.fillRect(Math.round(px), 0, 1.5, h);
      ctx.beginPath();
      ctx.moveTo(px - 5, 0);
      ctx.lineTo(px + 6, 0);
      ctx.lineTo(px + 0.5, 7);
      ctx.fill();
    }
  }, []);

  // Lanes are laid out up from the canvas bottom, so a handle's distance from the bottom doesn't depend on the canvas height.
  const handleBottoms = Object.fromEntries(laneHandles(0, props.lanes).map(([edge, y]) => [edge, CANVAS_INSET - y - 1])) as Record<LaneEdge, number>;
  const minPps = width > 0 && audio.duration > 0 ? width / audio.duration : 1;
  const scale = Math.max(pps, minPps);

  useLayoutEffect(() => {
    live.current = props;
    ppsRef.current = scale;
    draw();
  });

  useEffect(() => {
    const scroller = scrollRef.current;
    if (!scroller) return;
    const observer = new ResizeObserver(() => {
      setWidth(scroller.clientWidth);
      draw();
    });
    observer.observe(scroller);
    const scheme = matchMedia("(prefers-color-scheme: dark)");
    scheme.addEventListener("change", draw);
    return () => {
      observer.disconnect();
      scheme.removeEventListener("change", draw);
    };
  }, [draw]);

  const wantSpectrogram = props.view === "spectrogram";
  const spectrogramLoads = useRef(new Map<string, Promise<SpectrogramImage>>());
  useEffect(() => {
    if (!wantSpectrogram) return;
    const path = audio.path;
    let load = spectrogramLoads.current.get(path);
    if (!load) {
      load = loadSpectrogram(path);
      spectrogramLoads.current.set(path, load);
      load.catch(() => spectrogramLoads.current.delete(path));
    }
    let current = true;
    setSpectrogram((s) => (s?.path === path && s.image ? s : { path, image: null, error: null }));
    load.then(
      (image) => current && setSpectrogram({ path, image, error: null }),
      (e: unknown) => current && setSpectrogram({ path, image: null, error: String(e) }),
    );
    return () => {
      current = false;
    };
  }, [wantSpectrogram, audio.path]);
  spectrogramRef.current = spectrogram?.path === audio.path ? spectrogram.image : null;

  const zoomTo = useCallback(
    (next: number, anchorX?: number) => {
      const scroller = scrollRef.current;
      if (!scroller) return;
      const clamped = Math.min(MAX_PPS, Math.max(minPps, next));
      const ax = anchorX ?? scroller.clientWidth / 2;
      const anchorT = (scroller.scrollLeft + ax) / ppsRef.current;
      ppsRef.current = clamped;
      setPps(clamped);
      requestAnimationFrame(() => {
        scroller.scrollLeft = anchorT * clamped - ax;
        draw();
      });
    },
    [minPps, draw],
  );

  useEffect(() => {
    const scroller = scrollRef.current;
    if (!scroller) return;
    const onWheel = (e: WheelEvent) => {
      e.preventDefault();
      if (e.ctrlKey || e.metaKey) {
        zoomTo(ppsRef.current * Math.exp(-e.deltaY * 0.002), e.clientX - scroller.getBoundingClientRect().left);
      } else {
        scroller.scrollLeft += Math.abs(e.deltaX) > Math.abs(e.deltaY) ? e.deltaX : e.deltaY;
      }
    };
    scroller.addEventListener("wheel", onWheel, { passive: false });
    return () => scroller.removeEventListener("wheel", onWheel);
  }, [zoomTo]);

  useEffect(
    () =>
      player.subscribe(() => {
        const scroller = scrollRef.current;
        if (scroller && player.playing && !drag.current) {
          const px = player.time * ppsRef.current - scroller.scrollLeft;
          if (px > scroller.clientWidth * 0.85 || px < 0) scroller.scrollLeft = player.time * ppsRef.current - scroller.clientWidth * 0.2;
        }
        draw();
      }),
    [player, draw],
  );

  const selectedWord = selection.word;
  useEffect(() => {
    const scroller = scrollRef.current;
    const word = selectedWord && wordAt(live.current.doc, selectedWord);
    if (!scroller || !word || word.begin === null) return;
    const px = word.begin * ppsRef.current - scroller.scrollLeft;
    if (px < 0 || px > scroller.clientWidth - 40) scroller.scrollLeft = word.begin * ppsRef.current - scroller.clientWidth * 0.3;
  }, [selectedWord]);

  const timeAt = (clientX: number): Seconds => {
    const scroller = scrollRef.current!;
    return (clientX - scroller.getBoundingClientRect().left + scroller.scrollLeft) / ppsRef.current;
  };

  const local = (e: React.MouseEvent) => {
    const rect = canvasRef.current!.getBoundingClientRect();
    return { px: e.clientX - rect.left, py: e.clientY - rect.top };
  };

  const hitAt = (e: React.PointerEvent) => {
    const { px, py } = local(e);
    const inRow = (hb: Hit) => py >= hb.y && py <= hb.y + hb.h;
    // A word's own box beats a neighbour's margin, so where two words touch the pointer takes the one it is over.
    const hit =
      hits.current.findLast((hb) => inRow(hb) && px >= hb.x && px <= hb.x + hb.w) ??
      hits.current.findLast((hb) => inRow(hb) && px >= hb.x - HIT_MARGIN_PX && px <= hb.x + hb.w + HIT_MARGIN_PX);
    if (!hit) return null;
    const zone = hit.w < NARROW_PX ? 0 : Math.min(EDGE_PX, hit.w / 4);
    const mode: WordPart = px < hit.x + zone ? "begin" : px > hit.x + hit.w - zone ? "end" : "body";
    return { hit, mode };
  };

  const lineHitAt = (e: React.PointerEvent) => {
    const { px, py } = local(e);
    return lineHits.current.find((hb) => px >= hb.x && px <= hb.x + hb.w && py >= hb.y && py <= hb.y + hb.h) ?? null;
  };

  const snapCandidates = (ref: WordRef, doc: LyricsDoc): Seconds[] => {
    const line = allLines(doc).find((l) => l.id === ref.lineId);
    const own = line ? laneWords(line, ref.lane) : [];
    const neighbours = [own[ref.index - 1], own[ref.index + 1]].flatMap((wd) => (wd ? [wd.begin, wd.end] : []));
    return [...neighbours.filter((t) => t !== null), player.time];
  };

  const grab = (e: React.PointerEvent): Grab => ({ gesture: dragGesture(++gestureCount), doc: live.current.doc, startX: e.clientX, startT: timeAt(e.clientX), moved: false, unstuck: false });

  const startGroup = (e: React.PointerEvent, anchor: Seconds, times: Seconds[], move: (total: Seconds, step: Seconds, gesture: string) => Action) => {
    drag.current = { kind: "group", move, ...grab(e), anchor, minBegin: Math.min(...times), applied: 0 };
  };

  const linesDrag = (e: React.PointerEvent, lines: string[], anchor: Seconds) => {
    const times = allLines(live.current.doc)
      .filter((l) => lines.includes(l.id))
      .flatMap(wordTimes);
    startGroup(e, anchor, times, (_, step, gesture) => ({ type: "offset", delta: step, lines, gesture }));
  };

  const onWordDown = (e: React.PointerEvent, hit: Hit, mode: WordPart) => {
    const { doc, selection } = live.current;
    const ref = hit.ref;
    if (e.ctrlKey || e.metaKey || e.shiftKey) {
      const has = selection.words.some((r) => sameRef(r, ref));
      const words = has ? selection.words.filter((r) => !sameRef(r, ref)) : [...selection.words, ref];
      props.dispatch({ type: "selectWords", words, lines: [...new Set(words.map((r) => r.lineId))] });
      drag.current = null;
      return;
    }
    const word = wordAt(doc, ref)!;
    const inWords = selection.words.length > 1 && selection.words.some((r) => sameRef(r, ref));
    const inLines = selection.lines.length > 1 && selection.lines.includes(ref.lineId);
    if (mode === "body" && (inWords || inLines || e.altKey)) {
      props.dispatch({ type: "select", word: ref, keepLines: inWords || inLines });
      if (inWords) {
        const refs = selection.words;
        const times = refs.flatMap((r) => wordAt(doc, r)?.begin ?? []);
        startGroup(e, word.begin!, times, (total, _, gesture) => ({ type: "moveWords", refs, delta: total, gesture }));
      } else {
        linesDrag(e, inLines ? selection.lines : [ref.lineId], word.begin!);
      }
      return;
    }
    props.dispatch({ type: "select", word: ref });
    drag.current = { kind: "word", ref, mode, ...grab(e), begin: word.begin!, end: word.end! };
  };

  const onLineDown = (e: React.PointerEvent, hit: LineHit) => {
    const { selection } = live.current;
    if (e.ctrlKey || e.metaKey || e.shiftKey) {
      props.dispatch({ type: "selectLines", lines: extendSelection(hit.lineId, e.shiftKey) });
      drag.current = null;
      return;
    }
    const lines = selection.lines.length > 1 && selection.lines.includes(hit.lineId) ? selection.lines : [hit.lineId];
    if (lines.length === 1) props.dispatch({ type: "selectWords", words: [], lines });
    const line = allLines(live.current.doc).find((l) => l.id === hit.lineId)!;
    linesDrag(e, lines, Math.min(...wordTimes(line)));
  };

  const onPointerDown = (e: React.PointerEvent<HTMLCanvasElement>) => {
    if (e.button !== 0) return;
    e.currentTarget.setPointerCapture(e.pointerId);
    const { py } = local(e);
    if (py < RULER) {
      drag.current = { kind: "scrub" };
      player.seek(timeAt(e.clientX));
      return;
    }
    const edge = laneHandleAt(py, e.currentTarget.clientHeight, live.current.lanes);
    if (edge) {
      drag.current = { kind: "resize", edge, startY: e.clientY, start: live.current.lanes[edge] };
      return;
    }
    const found = hitAt(e);
    const line = found ? null : lineHitAt(e);
    if (found) onWordDown(e, found.hit, found.mode);
    else if (line) onLineDown(e, line);
    const d = drag.current;
    if (d?.kind === "group" || (d?.kind === "word" && d.mode === "body")) e.currentTarget.style.cursor = "grabbing";
    if (found || line) return;
    const t = timeAt(e.clientX);
    drag.current = { kind: "box", from: t, to: t, top: py, bottom: py, additive: e.shiftKey || e.ctrlKey || e.metaKey, moved: false };
  };

  /** Ctrl toggles one line in the selection; Shift selects every line from the first selected one. */
  const extendSelection = (lineId: string, range: boolean): string[] => {
    const current = live.current.selection.lines;
    if (range && current.length > 0) {
      const ids = allLines(live.current.doc).map((l) => l.id);
      const a = ids.indexOf(current[0]!);
      const b = ids.indexOf(lineId);
      return ids.slice(Math.min(a, b), Math.max(a, b) + 1);
    }
    return current.includes(lineId) ? current.filter((id) => id !== lineId) : [...current, lineId];
  };

  /** Lights the lane handle and sets the cursor for what a press here would grab. */
  const hover = (e: React.PointerEvent<HTMLCanvasElement>) => {
    const style = e.currentTarget.style;
    const edge = laneHandleAt(local(e).py, e.currentTarget.clientHeight, live.current.lanes);
    if (edge !== hoverEdge.current) {
      hoverEdge.current = edge;
      draw();
    }
    const found = edge ? null : hitAt(e);
    if (edge) style.cursor = "row-resize";
    else if (found) style.cursor = found.mode === "body" ? "grab" : "ew-resize";
    else style.cursor = lineHitAt(e) ? "grab" : local(e).py < RULER ? "text" : "crosshair";
  };

  /**
   * Snap targets for a drag. Targets the dragged edges rest on, such as a touching neighbour, stay
   * off until the pointer has moved a snap distance away, so a drag starts moving at once.
   */
  const snapTargets = (d: Grab, candidates: Seconds[], resting: Seconds[], delta: Seconds): Seconds[] => {
    d.unstuck ||= Math.abs(delta) * ppsRef.current >= SNAP_PX;
    return d.unstuck ? candidates : candidates.filter((c) => !resting.some((r) => Math.abs(r - c) < 1e-6));
  };

  const onPointerMove = (e: React.PointerEvent<HTMLCanvasElement>) => {
    const d = drag.current;
    if (!d) return hover(e);
    if (d.kind === "resize") {
      const { lanes, onLanes } = live.current;
      onLanes(dragLane(lanes, d.edge, d.start, e.clientY - d.startY));
      return;
    }
    if (d.kind === "scrub") {
      player.seek(timeAt(e.clientX));
      return;
    }
    if (d.kind === "box") {
      d.to = timeAt(e.clientX);
      d.bottom = local(e).py;
      d.moved ||= Math.abs(d.to - d.from) * ppsRef.current > CLICK_PX || Math.abs(d.bottom - d.top) > CLICK_PX;
      draw();
      return;
    }
    if (!d.moved) {
      if (Math.abs(e.clientX - d.startX) <= CLICK_PX) return;
      d.moved = true;
    }
    if (d.kind === "group") {
      let delta = Math.max(-d.minBegin, timeAt(e.clientX) - d.startT);
      const targets = snapTargets(d, e.shiftKey ? [] : [player.time], [d.anchor], delta);
      const snapped = snapTime(d.anchor + delta, targets, SNAP_PX / ppsRef.current);
      if (snapped !== null) delta = Math.max(-d.minBegin, snapped - d.anchor);
      if (delta !== d.applied) props.dispatch(d.move(delta, delta - d.applied, d.gesture));
      d.applied = delta;
      return;
    }
    const delta = timeAt(e.clientX) - d.startT;
    const tolerance = SNAP_PX / ppsRef.current;
    const resting = d.mode === "body" ? [d.begin, d.end] : [d[d.mode]];
    const candidates = snapTargets(d, e.shiftKey ? [] : snapCandidates(d.ref, d.doc), resting, delta);
    if (d.mode === "body") {
      let begin = d.begin + delta;
      const len = d.end - d.begin;
      const sb = snapTime(begin, candidates, tolerance);
      const se = snapTime(begin + len, candidates, tolerance);
      if (sb !== null && (se === null || Math.abs(sb - begin) <= Math.abs(se - begin - len))) begin = sb;
      else if (se !== null) begin = se - len;
      props.dispatch({ type: "moveWord", ref: d.ref, begin, gesture: d.gesture });
    } else {
      const raw = (d.mode === "begin" ? d.begin : d.end) + delta;
      const snapped = snapTime(raw, candidates, tolerance) ?? raw;
      const time = d.mode === "begin" ? Math.min(snapped, Math.max(d.begin, d.end - MIN_WORD)) : Math.max(snapped, Math.min(d.end, d.begin + MIN_WORD));
      props.dispatch({ type: "setTime", ref: d.ref, edge: d.mode, time, gesture: d.gesture });
    }
  };

  /** Words and line spans the box touches. A box drawn only over the waveform takes every row in its time range. */
  const boxSelection = (d: Extract<Drag, { kind: "box" }>): { words: WordRef[]; lines: string[] } => {
    const rows = laneRows(canvasRef.current!.clientHeight, live.current.lanes);
    const [from, to] = [Math.min(d.from, d.to), Math.max(d.from, d.to)];
    const [top, bottom] = [Math.min(d.top, d.bottom), Math.max(d.top, d.bottom)];
    const touches = (row: Row) => bottom < rows.line.top || overlaps(top, bottom, rows[row].top, rows[row].top + rows[row].height);
    const words: WordRef[] = [];
    const lines = new Set<string>();
    for (const line of allLines(live.current.doc)) {
      const times = wordTimes(line);
      if (touches("line") && times.length > 0 && overlaps(from, to, Math.min(...times), Math.max(...times))) lines.add(line.id);
      for (const lane of LANES) {
        if (!touches(lane)) continue;
        laneWords(line, lane).forEach((word, index) => {
          if (word.begin === null || word.end === null || !overlaps(from, to, word.begin, word.end)) return;
          words.push({ lineId: line.id, lane, index });
          lines.add(line.id);
        });
      }
    }
    return { words, lines: [...lines] };
  };

  /** Double-clicking a lane handle puts the lane back to its default size. */
  const onDoubleClick = (e: React.MouseEvent<HTMLCanvasElement>) => {
    const { lanes, onLanes } = live.current;
    const edge = laneHandleAt(local(e).py, e.currentTarget.clientHeight, lanes);
    if (edge) onLanes({ ...lanes, [edge]: DEFAULT_LANES[edge] });
  };

  const onPointerLeave = () => {
    if (hoverEdge.current === null) return;
    hoverEdge.current = null;
    draw();
  };

  const onPointerUp = (e: React.PointerEvent<HTMLCanvasElement>) => {
    const d = drag.current;
    drag.current = null;
    hover(e);
    if (d?.kind === "resize") draw();
    if (d?.kind !== "box") return;
    if (!d.moved) {
      player.seek(d.from);
      if (!d.additive) props.dispatch({ type: "selectWords", words: [], lines: [] });
      return;
    }
    const picked = boxSelection(d);
    const { selection } = live.current;
    const words = d.additive ? [...selection.words, ...picked.words.filter((r) => !selection.words.some((s) => sameRef(s, r)))] : picked.words;
    const lines = d.additive ? [...new Set([...selection.lines, ...picked.lines])] : picked.lines;
    props.dispatch({ type: "selectWords", words, lines });
    draw();
  };

  return (
    <div className="timeline">
      <div className="timeline-scroll" ref={scrollRef} onScroll={draw}>
        <div className="timeline-content" style={{ width: Math.max(width, audio.duration * scale) }}>
          <canvas
            ref={canvasRef}
            className="timeline-canvas"
            style={{ width }}
            onPointerDown={onPointerDown}
            onPointerMove={onPointerMove}
            onPointerUp={onPointerUp}
            onPointerCancel={onPointerUp}
            onPointerLeave={onPointerLeave}
            onDoubleClick={onDoubleClick}
          />
        </div>
      </div>
      <div className="tl-keys">
        <PlayheadSlider player={player} duration={audio.duration} />
        {LANE_EDGES.map(([edge, label]) => (
          <Splitter
            key={edge}
            axis="y"
            className="tl-edge"
            label={label}
            step={2}
            value={[props.lanes[edge], ...LANE_RANGE[edge]]}
            onDrag={() => {}}
            onReset={() => props.onLanes({ ...live.current.lanes, [edge]: DEFAULT_LANES[edge] })}
            onKeyStep={(delta) => {
              const { lanes } = live.current;
              props.onLanes(dragLane(lanes, edge, lanes[edge], delta));
            }}
            style={{ bottom: handleBottoms[edge] }}
          />
        ))}
      </div>
      <div className="timeline-zoom">
        <button className="icon-btn" onClick={() => zoomTo(scale / 1.5)} aria-label="Zoom out" title="Zoom out (Ctrl+wheel)">
          <Icon name="zoomOut" />
        </button>
        <button className="icon-btn" onClick={() => zoomTo(scale * 1.5)} aria-label="Zoom in" title="Zoom in (Ctrl+wheel)">
          <Icon name="zoomIn" />
        </button>
        <button className="text-btn" onClick={() => zoomTo(minPps)} title="Fit whole song">
          Fit
        </button>
        <span className="tl-sep" />
        <button
          className={`text-btn ${props.view === "spectrogram" ? "active" : ""}`}
          onClick={() => props.onView(props.view === "spectrogram" ? "waveform" : "spectrogram")}
          title="Show the spectrogram instead of the waveform"
          aria-pressed={props.view === "spectrogram"}
        >
          Spectrogram
        </button>
      </div>
      {props.view === "spectrogram" && spectrogram && !spectrogram.image && (
        <div className="timeline-note" role="status">{spectrogram.error ?? "Computing spectrogram…"}</div>
      )}
    </div>
  );
}
