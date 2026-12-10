import type { Seconds, Word } from "../lyrics/model";

/** The shortest a neighbour is squeezed to before a timing edit pushes it along instead. */
export const SQUEEZE_FLOOR: Seconds = 0.05;

export interface Span {
  begin: Seconds;
  end: Seconds;
}

const ms = (t: Seconds): Seconds => Math.round(t * 1000) / 1000;
const timed = (w: Word | undefined): w is Word & Span => w !== undefined && w.begin !== null && w.end !== null;

/**
 * The earliest `index` can begin when every timed word before it, back to the previous moving word or
 * the start of the song, is squeezed to SQUEEZE_FLOOR and packed against it.
 */
export function earliestBegin(words: Word[], index: number, moving: ReadonlySet<number>): Seconds {
  let packed = 0;
  for (let j = index - 1; j >= 0; j--) {
    const w = words[j];
    if (!timed(w)) continue;
    if (moving.has(j)) return ms(w.end + packed);
    packed += SQUEEZE_FLOOR;
  }
  return ms(packed);
}

/**
 * Gives the `moved` words of one lane their new spans and makes the neighbours they run into give way:
 * a neighbour shrinks down to SQUEEZE_FLOOR, then moves, so words never overlap or pass each other.
 * Each chain stops at the first word that doesn't collide. Mutates `words`; returns whether anything changed.
 */
export function giveWay(words: Word[], moved: ReadonlyMap<number, Span>): boolean {
  let changed = false;
  const set = (w: Word, begin: Seconds, end: Seconds) => {
    if (w.begin === begin && w.end === end) return;
    w.begin = begin;
    w.end = end;
    changed = true;
  };
  for (const [i, span] of moved) set(words[i]!, ms(span.begin), ms(span.end));
  for (const i of moved.keys()) {
    let edge = words[i]!.end!;
    for (let j = i + 1; j < words.length; j++) {
      const w = words[j];
      if (!timed(w)) continue;
      if (moved.has(j) || w.begin >= edge) break;
      set(w, edge, ms(Math.max(w.end, edge + SQUEEZE_FLOOR)));
      edge = w.end;
    }
    edge = words[i]!.begin!;
    for (let j = i - 1; j >= 0; j--) {
      const w = words[j];
      if (!timed(w)) continue;
      if (moved.has(j) || w.end <= edge) break;
      set(w, ms(Math.max(0, Math.min(w.begin, edge - SQUEEZE_FLOOR))), edge);
      edge = w.begin;
    }
  }
  return changed;
}
