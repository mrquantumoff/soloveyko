import { describe, expect, it } from "vitest";
import type { Word } from "../lyrics/model";
import { snapOverlaps } from "../lyrics/ops";
import { SQUEEZE_FLOOR, earliestBegin, giveWay } from "./giveWay";

const words = (...spans: ([number, number] | null)[]): Word[] =>
  spans.map((s, i) => ({ text: `w${i}`, begin: s?.[0] ?? null, end: s?.[1] ?? null }) as Word);
const spans = (ws: Word[]) => ws.map((w) => (w.begin === null ? null : [w.begin, w.end]));

describe("giveWay", () => {
  it("skips untimed words and keeps their places", () => {
    const ws = words([0, 1], null, [1, 2]);
    giveWay(ws, new Map([[0, { begin: 0.5, end: 1.5 }]]));
    expect(spans(ws)).toEqual([[0.5, 1.5], null, [1.5, 2]]);
  });

  it("stops each chain at the first word that doesn't collide", () => {
    const ws = words([0, 1], [1, 2], [5, 6], [5.5, 7]);
    giveWay(ws, new Map([[0, { begin: 0.5, end: 1.5 }]]));
    expect(spans(ws)).toEqual([[0.5, 1.5], [1.5, 2], [5, 6], [5.5, 7]]);
  });

  it("reports when nothing moved", () => {
    expect(giveWay(words([0, 1], [1, 2]), new Map([[1, { begin: 1, end: 2 }]]))).toBe(false);
  });

  it("never leaves an overlap or a word out of order, wherever a word is dropped", () => {
    for (let index = 0; index < 4; index++) {
      for (let begin = 0; begin <= 6; begin += 0.37) {
        const ws = words([0.5, 1], [1, 2], [2.2, 3], [3, 4]);
        const len = ws[index]!.end! - ws[index]!.begin!;
        const from = Math.max(begin, earliestBegin(ws, index, new Set([index])));
        giveWay(ws, new Map([[index, { begin: from, end: from + len }]]));
        expect(snapOverlaps(ws.map((w) => ({ ...w })))).toBe(false);
        ws.forEach((w) => expect(w.end! - w.begin!).toBeGreaterThanOrEqual(Math.min(len, SQUEEZE_FLOOR) - 1e-9));
        expect(ws.map((w) => w.text)).toEqual(["w0", "w1", "w2", "w3"]);
        expect(ws.every((w, i) => i === 0 || w.begin! >= ws[i - 1]!.end! - 1e-9)).toBe(true);
      }
    }
  });
});
