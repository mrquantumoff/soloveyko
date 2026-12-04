import { describe, expect, it } from "vitest";
import type { Line, Word } from "./model";
import { cloneDoc, docTiming, lineBegin, lineEnd } from "./ops";
import { parseLrc } from "./lrc";
import { parsePlainLyrics } from "./plain";

const w = (begin: number | null, end: number | null): Word => ({ text: "x", begin, end, spaceAfter: false });
const line = (words: Word[], background: Word[] = [], begin: number | null = null, end: number | null = null): Line => ({
  id: "L1",
  agent: "v1",
  words,
  background,
  begin,
  end,
});

describe("lineBegin / lineEnd", () => {
  it("take min and max over words and background", () => {
    const l = line([w(2, 3), w(3, 4)], [w(1, 1.5), w(4, 5)]);
    expect(lineBegin(l)).toBe(1);
    expect(lineEnd(l)).toBe(5);
  });

  it("fall back to explicit times when words are untimed", () => {
    const l = line([w(null, null)], [], 7, 9);
    expect([lineBegin(l), lineEnd(l)]).toEqual([7, 9]);
  });

  it("prefer word times over stale explicit times", () => {
    expect(lineBegin(line([w(2, 3)], [], 99, 100))).toBe(2);
  });

  it("return null for a line with nothing", () => {
    expect(lineBegin(line([]))).toBeNull();
    expect(lineEnd(line([w(null, null)]))).toBeNull();
  });
});

describe("docTiming", () => {
  it("is Word when every non-empty line is fully timed, ignoring empty lines", () => {
    const doc = parseLrc("[00:01.00]<00:01.00>a <00:02.00>");
    doc.sections[0]!.lines.push(line([]));
    expect(docTiming(doc)).toBe("Word");
  });

  it("is Line when lines are timed but a word is not", () => {
    const doc = parseLrc("[00:01.00]a\n[00:02.00]b");
    expect(docTiming(doc)).toBe("Line");
  });

  it("is not Word if background is untimed (falls to Line)", () => {
    const doc = parseLrc("[00:01.00]<00:01.00>a <00:02.00>");
    doc.sections[0]!.lines[0]!.background = [w(null, null)];
    expect(docTiming(doc)).toBe("Line");
  });

  it("is None for plain lyrics and for empty documents", () => {
    expect(docTiming(parsePlainLyrics("a\nb"))).toBe("None");
    expect(docTiming(parsePlainLyrics(""))).toBe("None");
  });

  it("is None when only some lines have times", () => {
    const doc = parseLrc("[00:01.00]a\n[00:02.00]b");
    const second = doc.sections[0]!.lines[1]!;
    second.begin = null;
    second.end = null;
    expect(docTiming(doc)).toBe("None");
  });
});

describe("cloneDoc", () => {
  it("deep copies", () => {
    const doc = parsePlainLyrics("a b\n(c)");
    const copy = cloneDoc(doc);
    expect(copy).toEqual(doc);
    copy.sections[0]!.lines[0]!.words[0]!.text = "changed";
    expect(doc.sections[0]!.lines[0]!.words[0]!.text).toBe("a");
  });
});
