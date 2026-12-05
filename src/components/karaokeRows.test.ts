import { describe, expect, it } from "vitest";
import type { Line, Word } from "../lyrics/model";
import { buildRows, rowState, scrollTarget, sideOf, type Row } from "./karaokeRows";

const w = (begin: number, end: number): Word => ({ text: "x", begin, end, spaceAfter: true });

let n = 0;
const line = (words: Word[], opts: Partial<Line> = {}): Line => ({
  id: `L${++n}`,
  agent: "v1",
  words,
  background: [],
  begin: null,
  end: null,
  ...opts,
});

const summary = (rows: Row[]) => rows.map((r) => [r.kind, r.begin, r.end]);
const activeAt = (rows: Row[], t: number) => rows.filter((r) => rowState(r, t) === "active").map((r) => r.key);

describe("buildRows", () => {
  it("keeps overlapping lines active together, with no tail after a line ends", () => {
    const a = line([w(1, 2), w(2, 5)]);
    const b = line([w(3, 4), w(4, 6)], { agent: "v2" });
    const rows = buildRows([a, b]);
    expect(activeAt(rows, 3)).toEqual([a.id, b.id]);
    expect(activeAt(rows, 5)).toEqual([b.id]);
    expect(rowState(rows[0], 5)).toBe("past");
    expect(rowState(rows[1], 2.9)).toBe("future");
  });

  it("gives backing vocals their own row and span, outside the lead row's span", () => {
    const l = line([w(1, 2)], { background: [w(2.5, 4)] });
    const rows = buildRows([l]);
    expect(summary(rows)).toEqual([
      ["main", 1, 2],
      ["bg", 2.5, 4],
    ]);
    expect(activeAt(rows, 3)).toEqual([`${l.id}/bg`]);
  });

  it("gives a backing-only line just a backing row", () => {
    expect(summary(buildRows([line([], { background: [w(1, 2)] })]))).toEqual([["bg", 1, 2]]);
  });

  it("falls back to the line's own times when words are untimed", () => {
    const untimed: Word = { text: "x", begin: null, end: null, spaceAfter: true };
    expect(summary(buildRows([line([untimed], { begin: 1, end: 2 })]))).toEqual([["main", 1, 2]]);
  });

  it("puts even-numbered singers and their backing rows on the right", () => {
    const rows = buildRows([line([w(1, 2)], { agent: "v2", background: [w(2, 3)] }), line([w(3, 4)], { agent: "v3" })]);
    expect(rows.map((r) => r.side)).toEqual(["right", "right", "left"]);
  });

  it("puts odd and non-numbered singers on the left", () => {
    expect(["v1", "v4", "v1000", "chorus", "v2x"].map(sideOf)).toEqual(["left", "right", "left", "left", "left"]);
  });

  it("adds an interlude before a lead line that starts 3 s after every earlier lead line ends", () => {
    const rows = buildRows([line([w(0, 2)]), line([w(1, 6)]), line([w(8, 9)]), line([w(12, 13)], { agent: "v2" })]);
    expect(summary(rows)).toEqual([
      ["main", 0, 2],
      ["main", 1, 6],
      ["main", 8, 9],
      ["interlude", 9, 12],
      ["main", 12, 13],
    ]);
    expect(rows[3].side).toBe("right");
  });

  it("ignores backing rows when measuring the gap", () => {
    const rows = buildRows([line([w(0, 1)], { background: [w(1, 3.5)] }), line([w(4, 5)])]);
    expect(rows.map((r) => r.kind)).toEqual(["main", "bg", "interlude", "main"]);
  });

  it("adds an interlude at the top when the first lead line starts at 3 s or later", () => {
    expect(summary(buildRows([line([w(3, 4)])]))[0]).toEqual(["interlude", 0, 3]);
    expect(buildRows([line([w(2.9, 4)])]).map((r) => r.kind)).toEqual(["main"]);
  });
});

describe("scrollTarget", () => {
  const rows = buildRows([line([w(1, 3)], { background: [w(1.5, 3)] }), line([w(2, 4)]), line([w(5, 6)])]);
  const at = (t: number) =>
    scrollTarget(
      rows,
      rows.map((r) => rowState(r, t)),
    );

  it("follows the first row when only a line and its backing row are active", () => {
    expect(at(1.6)).toBe(rows[0].key);
  });

  it("follows the latest row when rows further apart overlap", () => {
    expect(at(2.5)).toBe(rows[2].key);
  });

  it("has no target when nothing is active", () => {
    expect(at(4.5)).toBeNull();
  });
});
