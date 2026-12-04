import { useCallback, useEffect, useLayoutEffect, useRef, useState, type Dispatch } from "react";
import type { AudioInfo } from "../api";
import type { LyricsDoc, Seconds } from "../lyrics/model";
import { LANES, allLines, laneWords, refKey, sameRef, wordAt, type Lane, type WordRef } from "../editor/doc";
import { LOW_CONFIDENCE, type Action, type Confidence, type Selection } from "../editor/state";
import type { Player } from "../player";
import { Icon } from "../ui";

interface Props {
  audio: AudioInfo;
  player: Player;
  doc: LyricsDoc;
  selection: Selection;
  confidence: Confidence;
  dispatch: Dispatch<Action>;
}

interface Hit {
  ref: WordRef;
  x: number;
  y: number;
  w: number;
  h: number;
}

type Drag =
  | { kind: "word"; ref: WordRef; mode: "begin" | "end" | "body"; gesture: string; startT: Seconds; begin: Seconds; end: Seconds }
  | { kind: "lines"; lines: string[]; gesture: string; startT: Seconds; anchor: Seconds; minBegin: Seconds; applied: Seconds }
  | { kind: "marquee"; from: Seconds; to: Seconds }
  | { kind: "scrub" };

const RULER = 18;
const LANE_GAP = 4;
const EDGE_PX = 6;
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
  "tl-word-handle",
  "tl-word-handle-sel",
  "accent",
  "accent-contrast",
  "text",
  "text-muted",
  "playhead",
  "font-mono",
  "font-ui",
] as const;

let gestureCount = 0;

/** Word lanes grow with the timeline so a taller timeline gives roomier words. */
const laneHeights = (height: number): Record<Lane, number> => ({
  main: Math.round(Math.min(44, Math.max(24, height * 0.14))),
  bg: Math.round(Math.min(32, Math.max(18, height * 0.1))),
});

function laneTop(height: number, lane: Lane): number {
  const lh = laneHeights(height);
  return lane === "bg" ? height - lh.bg - LANE_GAP : height - lh.bg - lh.main - 2 * LANE_GAP;
}

const wordTimes = (line: { words: { begin: Seconds | null; end: Seconds | null }[]; background: { begin: Seconds | null; end: Seconds | null }[] }) =>
  [...line.words, ...line.background].flatMap((wd) => (wd.begin !== null && wd.end !== null ? [wd.begin, wd.end] : []));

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
  const drag = useRef<Drag | null>(null);
  const [pps, setPps] = useState(DEFAULT_PPS);
  const ppsRef = useRef(pps);
  const [width, setWidth] = useState(0);

  const draw = useCallback(() => {
    const canvas = canvasRef.current;
    const scroller = scrollRef.current;
    if (!canvas || !scroller) return;
    const { audio, doc, selection, confidence, player } = live.current;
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

    const waveTop = RULER + 4;
    const waveBottom = laneTop(h, "main") - LANE_GAP;
    const mid = (waveTop + waveBottom) / 2;
    const amp = (waveBottom - waveTop) / 2;

    ctx.fillStyle = palette["tl-select-band"];
    for (const line of allLines(doc)) {
      if (!selection.lines.includes(line.id)) continue;
      const times = wordTimes(line);
      if (times.length > 0) ctx.fillRect(x(Math.min(...times)), RULER, (Math.max(...times) - Math.min(...times)) * scale, h - RULER);
    }
    const band = drag.current?.kind === "marquee" ? drag.current : null;
    if (band) {
      ctx.fillStyle = palette["tl-select-band"];
      ctx.fillRect(x(Math.min(band.from, band.to)), RULER, Math.abs(band.to - band.from) * scale, h - RULER);
      ctx.fillStyle = palette["accent"];
      ctx.fillRect(x(band.from), RULER, 1, h - RULER);
      ctx.fillRect(x(band.to), RULER, 1, h - RULER);
    }

    const played = palette["tl-wave-played"];
    const unplayed = palette["tl-wave"];
    for (let px = 0; px < w; px++) {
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

    const nextHits: Hit[] = [];
    const lanes = laneHeights(h);
    ctx.font = `${lanes.main >= 32 ? 13 : 11}px ${palette["font-ui"] || "sans-serif"}`;
    for (const line of allLines(doc)) {
      const lineSelected = selection.lines.includes(line.id);
      for (const lane of LANES) {
        const top = laneTop(h, lane);
        const lh = lanes[lane];
        laneWords(line, lane).forEach((word, index) => {
          if (word.begin === null || word.end === null || word.end < t0 || word.begin > t1) return;
          const ref = { lineId: line.id, lane, index };
          const bx = x(word.begin);
          const bw = Math.max(3, (word.end - word.begin) * scale);
          const selected = sameRef(ref, selection.word);
          const low = (confidence[refKey(ref)] ?? 0) < LOW_CONFIDENCE;
          ctx.fillStyle = selected ? palette["accent"] : low ? palette["tl-word-low"] : lineSelected ? palette["tl-word-active"] : palette["tl-word"];
          ctx.beginPath();
          ctx.roundRect(bx, top, bw, lh, 3);
          ctx.fill();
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
    ctx.font = `9px ${palette["font-ui"] || "sans-serif"}`;
    ctx.fillText("BG", 4, laneTop(h, "bg") + lanes.bg / 2);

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

  const hitAt = (e: React.PointerEvent) => {
    const rect = canvasRef.current!.getBoundingClientRect();
    const px = e.clientX - rect.left;
    const py = e.clientY - rect.top;
    const hit = hits.current.findLast((hb) => px >= hb.x - 2 && px <= hb.x + hb.w + 2 && py >= hb.y && py <= hb.y + hb.h);
    if (!hit) return null;
    const mode: "begin" | "end" | "body" = hit.w < 14 ? "body" : px - hit.x < EDGE_PX ? "begin" : hit.x + hit.w - px < EDGE_PX ? "end" : "body";
    return { hit, mode };
  };

  const snapCandidates = (ref: WordRef): Seconds[] => {
    const { doc } = live.current;
    const line = allLines(doc).find((l) => l.id === ref.lineId);
    const own = line ? laneWords(line, ref.lane) : [];
    const neighbours = [own[ref.index - 1], own[ref.index + 1]].flatMap((wd) => (wd ? [wd.begin, wd.end] : []));
    return [...neighbours.filter((t) => t !== null), player.time];
  };

  const onPointerDown = (e: React.PointerEvent<HTMLCanvasElement>) => {
    if (e.button !== 0) return;
    e.currentTarget.setPointerCapture(e.pointerId);
    const found = hitAt(e);
    const { doc, selection } = live.current;
    if (found && (e.ctrlKey || e.metaKey || e.shiftKey)) {
      props.dispatch({ type: "selectLines", lines: extendSelection(found.hit.ref.lineId, e.shiftKey) });
      return;
    }
    const lineId = found?.hit.ref.lineId;
    const inGroup = lineId !== undefined && selection.lines.length > 1 && selection.lines.includes(lineId);
    if (found && lineId && found.mode === "body" && (inGroup || e.altKey)) {
      const lines = inGroup ? selection.lines : [lineId];
      const word = wordAt(doc, found.hit.ref)!;
      const begins = allLines(doc)
        .filter((l) => lines.includes(l.id))
        .flatMap(wordTimes);
      props.dispatch({ type: "select", word: found.hit.ref, keepLines: inGroup });
      drag.current = {
        kind: "lines",
        lines,
        gesture: `drag:${++gestureCount}`,
        startT: timeAt(e.clientX),
        anchor: word.begin!,
        minBegin: Math.min(...begins),
        applied: 0,
      };
    } else if (found) {
      const word = wordAt(doc, found.hit.ref)!;
      props.dispatch({ type: "select", word: found.hit.ref });
      drag.current = {
        kind: "word",
        ref: found.hit.ref,
        mode: found.mode,
        gesture: `drag:${++gestureCount}`,
        startT: timeAt(e.clientX),
        begin: word.begin!,
        end: word.end!,
      };
    } else if (e.shiftKey) {
      const t = timeAt(e.clientX);
      drag.current = { kind: "marquee", from: t, to: t };
    } else {
      drag.current = { kind: "scrub" };
      player.seek(timeAt(e.clientX));
    }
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

  const onPointerMove = (e: React.PointerEvent<HTMLCanvasElement>) => {
    const d = drag.current;
    if (!d) {
      const found = hitAt(e);
      e.currentTarget.style.cursor = !found ? "text" : found.mode === "body" ? "grab" : "ew-resize";
      return;
    }
    if (d.kind === "scrub") {
      player.seek(timeAt(e.clientX));
      return;
    }
    if (d.kind === "marquee") {
      d.to = timeAt(e.clientX);
      draw();
      return;
    }
    if (d.kind === "lines") {
      let delta = Math.max(-d.minBegin, timeAt(e.clientX) - d.startT);
      const snapped = e.shiftKey ? null : snapTime(d.anchor + delta, [player.time], SNAP_PX / ppsRef.current);
      if (snapped !== null) delta = Math.max(-d.minBegin, snapped - d.anchor);
      if (delta !== d.applied) props.dispatch({ type: "offset", delta: delta - d.applied, lines: d.lines, gesture: d.gesture });
      d.applied = delta;
      return;
    }
    const delta = timeAt(e.clientX) - d.startT;
    const tolerance = SNAP_PX / ppsRef.current;
    const candidates = e.shiftKey ? [] : snapCandidates(d.ref);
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
      const time = snapTime(raw, candidates, tolerance) ?? raw;
      props.dispatch({ type: "setTime", ref: d.ref, edge: d.mode, time, gesture: d.gesture });
    }
  };

  const onPointerUp = () => {
    const d = drag.current;
    drag.current = null;
    if (d?.kind !== "marquee") return;
    const [from, to] = [Math.min(d.from, d.to), Math.max(d.from, d.to)];
    const lines = allLines(live.current.doc)
      .filter((l) => {
        const times = wordTimes(l);
        return times.length > 0 && Math.min(...times) < to && Math.max(...times) > from;
      })
      .map((l) => l.id);
    props.dispatch({ type: "selectLines", lines });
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
          />
        </div>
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
      </div>
    </div>
  );
}
