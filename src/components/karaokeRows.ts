import type { Line, Seconds, Word } from "../lyrics/model";

export type Side = "left" | "right";
export type RowState = "past" | "active" | "future";

export type Row =
  | { kind: "main" | "bg"; key: string; line: Line; words: Word[]; side: Side; begin: Seconds | null; end: Seconds | null }
  | { kind: "interlude"; key: string; side: Side; begin: Seconds; end: Seconds };

/** A pause at least this long between lead lines shows the interlude dots. */
export const INTERLUDE_GAP = 3;

/** Apple Music duets put even-numbered singers (`v2`, `v4`, ...) on the right. */
export function sideOf(agent: string): Side {
  const match = /^v(\d{1,3})$/.exec(agent);
  return match && Number(match[1]) % 2 === 0 ? "right" : "left";
}

function spanOf(words: Word[], line: Line): { begin: Seconds | null; end: Seconds | null } {
  const begins = words.flatMap((w) => (w.begin === null ? [] : [w.begin]));
  const ends = words.flatMap((w) => (w.end === null ? [] : [w.end]));
  const begin = begins.length > 0 ? Math.min(...begins) : line.begin;
  const end = ends.length > 0 ? Math.max(...ends) : line.end;
  return { begin, end: end ?? begin };
}

/** Each line gives a row for its lead words and one for its backing vocals, each timed on its own words, with interludes in the long gaps. */
export function buildRows(lines: Line[]): Row[] {
  const rows: Row[] = [];
  let latestEnd: Seconds | null = null;
  for (const line of lines) {
    const side = sideOf(line.agent);
    if (line.words.length > 0) {
      const { begin, end } = spanOf(line.words, line);
      const gapStart = latestEnd ?? 0;
      if (begin !== null && begin - gapStart >= INTERLUDE_GAP) {
        rows.push({ kind: "interlude", key: `${line.id}/gap`, side, begin: gapStart, end: begin });
      }
      rows.push({ kind: "main", key: line.id, line, words: line.words, side, begin, end });
      if (end !== null) latestEnd = Math.max(latestEnd ?? end, end);
    }
    if (line.background.length > 0) {
      rows.push({ kind: "bg", key: `${line.id}/bg`, line, words: line.background, side, ...spanOf(line.background, line) });
    }
  }
  return rows;
}

export function rowState(row: Row, t: Seconds): RowState {
  if (row.begin === null || t < row.begin) return "future";
  return row.end !== null && t < row.end ? "active" : "past";
}

/** Key of the row to keep centred, or null when nothing is active. A line and its backing row count as one place; when lines further apart overlap, follow the latest. */
export function scrollTarget(rows: Row[], states: RowState[]): string | null {
  const active = states.flatMap((s, i) => (s === "active" ? [i] : []));
  if (active.length === 0) return null;
  const first = active[0];
  const last = active[active.length - 1];
  return rows[last - first <= 1 ? first : last].key;
}
