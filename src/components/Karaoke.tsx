import { Fragment, memo, useEffect, useMemo, useRef, type CSSProperties } from "react";
import type { LyricsDoc, Seconds, Word } from "../lyrics/model";
import { allLines } from "../editor/doc";
import { usePlayerTime, usePlaying, type Player } from "../player";
import { buildRows, rowState, scrollTarget, type Row, type RowState } from "./karaokeRows";

/** Lyrics are drawn slightly ahead of the audio so a word lights as it is heard, not after. */
const LEAD = 0.1;
/** A word held this long is sung letter by letter. */
const HELD = 1;
/** Held letters finish wiping this long before the word ends. */
const HELD_TAIL = 0.25;
const DOTS_TAIL = 0.55;
const INTERLUDE_CLOSE = 0.5;
const USER_SCROLL_PAUSE = 750;
const SEEK_JUMP = 1;
const SCROLL_NUDGE = 30;

const clamp01 = (x: number) => Math.min(1, Math.max(0, x));
const smooth = (x: number) => x * x * (3 - 2 * x);
const progress = (t: Seconds, begin: Seconds, end: Seconds) => (end > begin ? clamp01((t - begin) / (end - begin)) : t >= begin ? 1 : 0);

/** Eased keyframes: each segment eases in and out, so the motion never jumps at a key. */
function curve(keys: [number, number][]) {
  return (p: number) => {
    const i = keys.findIndex(([x]) => x >= p);
    if (i <= 0) return keys[i === 0 ? 0 : keys.length - 1][1];
    const [x0, y0] = keys[i - 1];
    const [x1, y1] = keys[i];
    return y0 + (y1 - y0) * smooth((p - x0) / (x1 - x0));
  };
}

const wordScale = curve([
  [0, 0.95],
  [0.7, 1.05],
  [1, 1],
]);
const wordLift = curve([
  [0, 0.01],
  [0.9, -1 / 60],
  [1, 0],
]);
const wordGlow = curve([
  [0, 0],
  [0.15, 1],
  [0.6, 1],
  [1, 0],
]);

const glow = (strength: number, blur: number, alpha: number) =>
  strength > 0.01 ? `drop-shadow(0 0 ${(blur * strength).toFixed(2)}px rgba(255, 255, 255, ${(alpha * strength).toFixed(3)}))` : "none";

const pose = (p: number, scale: number, lift: number, filter: string): CSSProperties =>
  ({
    "--p": p,
    transform: `translateY(${lift.toFixed(4)}em) scale(${scale.toFixed(4)})`,
    filter,
  }) as CSSProperties;

/** Untimed words light with their row; a word with no end lights at its start. */
function wordProgress(begin: Seconds | null, end: Seconds | null, rowBegin: Seconds | null, t: Seconds): number {
  if (begin === null) return rowBegin !== null && t >= rowBegin ? 1 : 0;
  return end === null ? (t >= begin ? 1 : 0) : progress(t, begin, end);
}

const wordPose = (p: number) => pose(p, wordScale(p), wordLift(p), glow(wordGlow(p), 5, 0.35));

const isHeld = (w: Word): w is Word & { begin: Seconds; end: Seconds } => w.begin !== null && w.end !== null && w.end - w.begin >= HELD;

const segmenter = new Intl.Segmenter();
const graphemes = (text: string) => Array.from(segmenter.segment(text), (s) => s.segment);

/** Each letter wipes in its own slice; the letter being sung swells, and its neighbours swell less the further away they are. */
function HeldWord({ word, begin, end, t }: { word: Word; begin: Seconds; end: Seconds; t: Seconds }) {
  const letters = graphemes(word.text);
  const slice = (end - begin - HELD_TAIL) / letters.length;
  const cursor = (t - begin) / slice;
  const strength = smooth(clamp01((t - begin) / 0.15)) * (1 - smooth(clamp01((t - end + HELD_TAIL) / HELD_TAIL)));
  return letters.map((letter, i) => {
    const p = clamp01(cursor - i);
    const d = Math.abs(cursor - (i + 0.5));
    const swell = strength / (1 + d ** 2.8);
    const scale = 0.95 + 0.05 * smooth(p) + 0.2 * swell;
    const lift = 0.01 * (1 - smooth(p)) - (2 / 56) * swell;
    return (
      <span key={i} className="k-unit" style={pose(p, scale, lift, glow(strength / (1 + 0.9 * d), 10, 0.6))}>
        {letter}
      </span>
    );
  });
}

/** Syllables wipe on their own timing but move together, so a word's syllables never drift apart. Held syllables move letter by letter instead. */
function SungWord({ syllables, rowBegin, t }: { syllables: Word[]; rowBegin: Seconds | null; t: Seconds }) {
  const wipe = (w: Word) => wordProgress(w.begin, w.end, rowBegin, t);
  if (syllables.some(isHeld)) {
    return (
      <span className="k-word">
        {syllables.map((w, i) =>
          isHeld(w) ? (
            <HeldWord key={i} word={w} begin={w.begin} end={w.end} t={t} />
          ) : (
            <span key={i} className="k-unit" style={wordPose(wipe(w))}>
              {w.text}
            </span>
          ),
        )}
      </span>
    );
  }
  const begin = syllables.find((w) => w.begin !== null)?.begin ?? null;
  const end = syllables.findLast((w) => w.end !== null)?.end ?? null;
  const p = wordProgress(begin, end, rowBegin, t);
  return (
    <span className="k-word" style={wordPose(p)}>
      {syllables.map((w, i) => (
        <span key={i} className="k-unit" style={{ "--p": wipe(w) } as CSSProperties}>
          {w.text}
        </span>
      ))}
    </span>
  );
}

/** Syllables joined without a space form one word, which must never break across lines. */
function groupWords(words: Word[]): Word[][] {
  const groups: Word[][] = [];
  let current: Word[] = [];
  for (const w of words) {
    current.push(w);
    if (w.spaceAfter) {
      groups.push(current);
      current = [];
    }
  }
  if (current.length > 0) groups.push(current);
  return groups;
}

const LyricRow = memo(function LyricRow({
  row,
  state,
  t,
  onSeek,
}: {
  row: Extract<Row, { kind: "main" | "bg" }>;
  state: RowState;
  t: Seconds;
  onSeek: (t: Seconds) => void;
}) {
  const groups = groupWords(row.words);
  return (
    <div
      data-row={row.key}
      className={`k-line k-${row.kind} k-${state} k-${row.side}`}
      role={row.begin === null ? undefined : "button"}
      tabIndex={row.begin === null ? undefined : 0}
      onClick={() => {
        if (row.begin !== null) onSeek(row.begin);
      }}
      onKeyDown={(e) => {
        if (row.begin === null || (e.key !== "Enter" && e.key !== " ")) return;
        e.preventDefault();
        onSeek(row.begin);
      }}
    >
      {groups.map((group, i) => (
        <Fragment key={i}>
          <SungWord syllables={group} rowBegin={row.begin} t={t} />
          {i < groups.length - 1 && group[group.length - 1].spaceAfter ? " " : ""}
        </Fragment>
      ))}
    </div>
  );
});

const Interlude = memo(function Interlude({ row, state, t }: { row: Extract<Row, { kind: "interlude" }>; state: RowState; t: Seconds }) {
  const third = (row.end - row.begin - DOTS_TAIL) / 3;
  const open = state === "active" && t < row.end - INTERLUDE_CLOSE;
  return (
    <div data-row={row.key} className={`k-interlude k-${state} k-${row.side} ${open ? "k-open" : ""}`}>
      {[0, 1, 2].map((i) => {
        const q = smooth(progress(t, row.begin + i * third, row.begin + (i + 1) * third));
        return (
          <span
            key={i}
            className="k-dot"
            style={{
              transform: `scale(${0.75 + 0.3 * q})`,
              opacity: 0.35 + 0.65 * q,
            }}
          />
        );
      })}
    </div>
  );
});

/** Centres the chosen row in the scrolling pane, giving way to the user for a moment after they scroll it themselves. */
function useAutoScroll(root: React.RefObject<HTMLDivElement | null>, target: string | null, t: Seconds) {
  const applied = useRef<string | null>(null);
  const lastT = useRef(-Infinity);
  const pausedUntil = useRef(0);

  useEffect(() => {
    const jumped = Math.abs(t - lastT.current) > SEEK_JUMP;
    lastT.current = t;
    if (target === null || target === applied.current || performance.now() < pausedUntil.current) return;
    const pane = root.current?.closest(".pane");
    const el = root.current?.querySelector(`[data-row="${CSS.escape(target)}"]`);
    if (!pane || !el) return;
    applied.current = target;
    const box = el.getBoundingClientRect();
    const view = pane.getBoundingClientRect();
    const offset = box.top + box.height / 2 - (view.top + view.height / 2) + SCROLL_NUDGE;
    pane.scrollTo({
      top: pane.scrollTop + offset,
      behavior: jumped ? "instant" : "smooth",
    });
  });

  return () => (pausedUntil.current = performance.now() + USER_SCROLL_PAUSE);
}

export function Karaoke({ doc, player }: { doc: LyricsDoc; player: Player }) {
  const time = usePlayerTime(player);
  const playing = usePlaying(player);
  const t = playing ? time + LEAD : time;
  const rows = useMemo(() => buildRows(allLines(doc)), [doc]);
  const states = rows.map((row) => rowState(row, t));
  const root = useRef<HTMLDivElement>(null);
  const pauseAutoScroll = useAutoScroll(root, scrollTarget(rows, states), t);

  if (rows.length === 0) return <div className="karaoke empty">The karaoke preview appears here once there are lyrics.</div>;
  const duet = rows.some((r) => r.side === "right");
  return (
    <div ref={root} className={`karaoke ${duet ? "k-duet" : ""}`} onWheel={pauseAutoScroll} onTouchStart={pauseAutoScroll}>
      <div className="k-pad" />
      <div className="k-rows">
        {rows.map((row, i) => {
          const state = states[i];
          // Rows that aren't playing get a fixed time so their memoised render is reused every frame.
          const rowT = state === "active" ? t : state === "past" ? Infinity : -Infinity;
          return row.kind === "interlude" ? (
            <Interlude key={row.key} row={row} state={state} t={rowT} />
          ) : (
            <LyricRow key={row.key} row={row} state={state} t={rowT} onSeek={player.seek} />
          );
        })}
      </div>
      <div className="k-pad" />
    </div>
  );
}
