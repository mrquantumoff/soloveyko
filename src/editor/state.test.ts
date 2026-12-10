import { describe, expect, it } from "vitest";
import type { LyricsDoc } from "../lyrics/model";
import { parsePlainLyrics } from "../lyrics/plain";
import { serializeTtml } from "../lyrics/ttml";
import { allLines, realignRange, type WordRef } from "./doc";
import { HISTORY_LIMIT, dragGesture, editorReducer, initEditor, isDirty, type Action, type EditorState } from "./state";

const main = (lineId: string, index: number): WordRef => ({ lineId, lane: "main", index });

/** Each line's words get consecutive one-second slots starting at the given time. */
function timed(text: string, starts: number[]): LyricsDoc {
  const doc = parsePlainLyrics(text, "en");
  allLines(doc).forEach((line, i) => {
    let t = starts[i]!;
    for (const w of [...line.words, ...line.background]) {
      w.begin = t;
      w.end = t + 1;
      t += 1;
    }
  });
  return doc;
}

const run = (state: EditorState, ...actions: Action[]): EditorState => actions.reduce(editorReducer, state);

const times = (state: EditorState, lineId: string, lane: "words" | "background" = "words") =>
  allLines(state.doc)
    .find((l) => l.id === lineId)!
    [lane].map((w) => [w.begin, w.end]);

const texts = (state: EditorState) => allLines(state.doc).map((l) => l.words.map((w) => w.text).join(" "));

describe("tap sync", () => {
  const start = (from: WordRef | null = null) => run(initEditor(parsePlainLyrics("one two\nthree", "en")), { type: "tapStart", from });

  it("stamps each press as the next word's begin and the previous word's end", () => {
    const s = run(start(), { type: "tapDown", time: 1 }, { type: "tapUp", time: 1.05 }, { type: "tapDown", time: 1.6 }, { type: "tapUp", time: 1.65 });
    expect(times(s, "L1")).toEqual([
      [1, 1.6],
      [1.6, null],
    ]);
    expect(s.selection.word).toEqual(main("L1", 1));
  });

  it("sets the end on release when the key was held, and keeps it on the next press", () => {
    const s = run(start(), { type: "tapDown", time: 1 }, { type: "tapUp", time: 2.5 }, { type: "tapDown", time: 4 });
    expect(times(s, "L1")).toEqual([
      [1, 2.5],
      [4, null],
    ]);
  });

  it("caps the previous word's end when the next press comes much later", () => {
    const s = run(start(), { type: "tapDown", time: 1 }, { type: "tapUp", time: 1.1 }, { type: "tapDown", time: 20 });
    expect(times(s, "L1")[0]).toEqual([1, 4]);
  });

  it("continues across lines and finishes the last word on stop", () => {
    const s = run(
      start(main("L1", 1)),
      { type: "tapDown", time: 2 },
      { type: "tapUp", time: 2.1 },
      { type: "tapDown", time: 3 },
      { type: "tapUp", time: 3.1 },
      { type: "tapStop", time: 3.8 },
    );
    expect(times(s, "L1")[1]).toEqual([2, 3]);
    expect(times(s, "L2")).toEqual([[3, 3.8]]);
    expect(s.tap).toBeNull();
  });

  it("undoes one press at a time", () => {
    const s = run(start(), { type: "tapDown", time: 1 }, { type: "tapUp", time: 1.1 }, { type: "tapDown", time: 2 }, { type: "tapUp", time: 2.1 }, { type: "undo" });
    expect(times(s, "L1")).toEqual([
      [1, null],
      [null, null],
    ]);
  });
});

describe("timing edits", () => {
  const base = () => initEditor(timed("a b c", [10]));

  it("nudges the selected word's begin or end", () => {
    const s = run(base(), { type: "select", word: main("L1", 1) }, { type: "nudge", edge: "begin", delta: 0.01 }, { type: "nudge", edge: "end", delta: -0.1 });
    expect(times(s, "L1")[1]).toEqual([11.01, 11.9]);
  });

  it("clamps dragged edges so begin never passes end and nothing goes negative", () => {
    const s = run(
      base(),
      { type: "setTime", ref: main("L1", 0), edge: "begin", time: 10.5 },
      { type: "setTime", ref: main("L1", 1), edge: "begin", time: 99 },
      { type: "setTime", ref: main("L1", 2), edge: "end", time: 1 },
    );
    expect(times(s, "L1")).toEqual([
      [10.5, 11],
      [12, 12],
      [12, 12],
    ]);
    const neg = run(base(), { type: "setTime", ref: main("L1", 0), edge: "begin", time: -5 });
    expect(times(neg, "L1")[0]).toEqual([0, 11]);
    expect(times(run(neg, { type: "moveWord", ref: main("L1", 2), begin: -3 }), "L1")).toEqual([
      [0, 0.05],
      [0.05, 0.1],
      [0.1, 1.1],
    ]);
  });

  it("folds one drag gesture into a single undo step", () => {
    const s = run(
      base(),
      { type: "setTime", ref: main("L1", 0), edge: "end", time: 10.6, gesture: "g1" },
      { type: "setTime", ref: main("L1", 0), edge: "end", time: 10.7, gesture: "g1" },
      { type: "setTime", ref: main("L1", 0), edge: "end", time: 10.8, gesture: "g1" },
    );
    expect(s.past).toHaveLength(1);
    expect(times(run(s, { type: "undo" }), "L1")[0]).toEqual([10, 11]);
  });

  it("drags selected lines together as one undo step, keeping the selection", () => {
    const doc = timed("a b\nc d\ne f", [10, 20, 30]);
    const ids = allLines(doc).map((l) => l.id);
    const picked = run(initEditor(doc), { type: "selectLines", lines: [ids[0]!, ids[1]!] }, { type: "select", word: main(ids[1]!, 0), keepLines: true });
    expect(picked.selection.lines).toEqual([ids[0], ids[1]]);
    const s = run(picked, { type: "offset", delta: 0.5, lines: picked.selection.lines, gesture: "g2" }, { type: "offset", delta: 0.25, lines: picked.selection.lines, gesture: "g2" });
    expect(s.past).toHaveLength(1);
    expect([times(s, ids[0]!)[0], times(s, ids[1]!)[0], times(s, ids[2]!)[0]]).toEqual([
      [10.75, 11.75],
      [20.75, 21.75],
      [30, 31],
    ]);
    expect(times(run(s, { type: "undo" }), ids[1]!)[0]).toEqual([20, 21]);
  });

  it("fills gaps shorter than the threshold only", () => {
    const doc = timed("a b c", [0]);
    const [a, b, c] = doc.sections[0]!.lines[0]!.words;
    a!.end = 0.8;
    b!.begin = 1;
    b!.end = 1.2;
    c!.begin = 3;
    c!.end = 4;
    const s = run(initEditor(doc), { type: "fillGaps", maxGap: 0.5 });
    expect(times(s, "L1").map(([, end]) => end)).toEqual([1, 1.2, 4]);
  });

  it("offsets selected lines or the whole doc, never below zero", () => {
    const s = run(initEditor(timed("a\nb", [1, 5])), { type: "offset", delta: -2, lines: ["L2"] });
    expect(times(s, "L1")).toEqual([[1, 2]]);
    expect(times(s, "L2")).toEqual([[3, 4]]);
    expect(times(run(s, { type: "offset", delta: -2, lines: null }), "L1")).toEqual([[0, 0]]);
  });
});

describe("applying alignment", () => {
  it("writes word times and confidence, and leaves null words untimed", () => {
    const s = run(initEditor(parsePlainLyrics("hello big world (ooh)", "en")), {
      type: "applyAligned",
      result: [
        {
          id: "L1",
          words: [{ start: 1, end: 1.5, confidence: -0.5 }, null, { start: 2, end: 2.4, confidence: -4.2 }],
          background: [{ start: 2.4, end: 3, confidence: -1 }],
        },
      ],
    });
    expect(times(s, "L1")).toEqual([
      [1, 1.5],
      [null, null],
      [2, 2.4],
    ]);
    expect(times(s, "L1", "background")).toEqual([[2.4, 3]]);
    expect(s.confidence).toEqual({ "L1/main/0": -0.5, "L1/main/2": -4.2, "L1/bg/0": -1 });
    expect(serializeTtml(s.doc)).not.toContain("confidence");
  });

  it("skips lines whose word count no longer matches the request", () => {
    const s = run(initEditor(parsePlainLyrics("a b\nc", "en")), {
      type: "applyAligned",
      result: [
        { id: "L1", words: [{ start: 1, end: 2, confidence: 0 }], background: [] },
        { id: "L2", words: [{ start: 3, end: 4, confidence: 0 }], background: [] },
      ],
    });
    expect(times(s, "L1")).toEqual([
      [null, null],
      [null, null],
    ]);
    expect(times(s, "L2")).toEqual([[3, 4]]);
  });
});

describe("manual timing", () => {
  it("clears a word's low-confidence flag once the user times it by hand", () => {
    const aligned = run(initEditor(parsePlainLyrics("a b", "en")), {
      type: "applyAligned",
      result: [{ id: "L1", words: [{ start: 0, end: 1, confidence: -5 }, { start: 1, end: 2, confidence: -6 }], background: [] }],
    });
    const dragged = run(aligned, { type: "setTime", ref: main("L1", 0), edge: "end", time: 0.9 });
    expect(dragged.confidence).toEqual({ "L1/main/1": -6 });
    const tapped = run(aligned, { type: "tapStart", from: main("L1", 1) }, { type: "tapDown", time: 1.2 });
    expect(tapped.confidence).toEqual({ "L1/main/0": -5 });
  });
});

describe("line editing", () => {
  it("re-tokenizes a line and keeps timings of unchanged and corrected words", () => {
    const s = run(initEditor(timed("the quick brwn fox", [0])), { type: "editLine", lineId: "L1", text: "the very quick brown fox (yeah)" });
    expect(texts(s)).toEqual(["the very quick brown fox"]);
    expect(times(s, "L1")).toEqual([
      [0, 1],
      [null, null],
      [1, 2],
      [2, 3],
      [3, 4],
    ]);
    expect(allLines(s.doc)[0]!.background.map((w) => w.text)).toEqual(["(yeah)"]);
  });

  it("moves confidence with re-tokenized words", () => {
    const aligned = run(initEditor(parsePlainLyrics("a b", "en")), {
      type: "applyAligned",
      result: [{ id: "L1", words: [{ start: 0, end: 1, confidence: -1 }, { start: 1, end: 2, confidence: -5 }], background: [] }],
    });
    const s = run(aligned, { type: "editLine", lineId: "L1", text: "new a b" });
    expect(s.confidence).toEqual({ "L1/main/1": -1, "L1/main/2": -5 });
    expect(run(s, { type: "undo" }).confidence).toEqual({ "L1/main/0": -1, "L1/main/1": -5 });
  });

  it("splits a line at a word, taking later backing vocals along", () => {
    const s = run(initEditor(timed("a b c (x y)", [0])), { type: "splitLine", lineId: "L1", at: 2 });
    expect(texts(s)).toEqual(["a b", "c"]);
    const [first, second] = allLines(s.doc);
    expect(second!.id).not.toBe(first!.id);
    expect(first!.background.map((w) => w.text)).toEqual([]);
    expect(second!.background.map((w) => w.text)).toEqual(["(x", "y)"]);
    expect(second!.words[0]!.begin).toBe(2);
  });

  it("merges a line with the next one, across sections", () => {
    const s = run(initEditor(timed("a b\n\nc", [0, 5])), { type: "mergeNext", lineId: "L1" });
    expect(texts(s)).toEqual(["a b c"]);
    expect(s.doc.sections).toHaveLength(1);
    expect(times(s, "L1")[2]).toEqual([5, 6]);
    expect(allLines(s.doc)[0]!.words[1]!.spaceAfter).toBe(true);
  });

  it("gives inserted and split lines ids no other line has, even after imports with gaps", () => {
    const doc = parsePlainLyrics("a b\nc\nd", "en");
    allLines(doc)[0]!.id = "L4";
    let s = run(initEditor(doc), { type: "insertLine", after: "L4" }, { type: "splitLine", lineId: "L4", at: 1 });
    const ids = allLines(s.doc).map((l) => l.id);
    expect(new Set(ids).size).toBe(ids.length);
    s = run(s, { type: "deleteLine", lineId: ids[1]! });
    expect(allLines(s.doc)).toHaveLength(4);
  });

  it("makes duplicate line ids from a loaded file unique", () => {
    const doc = parsePlainLyrics("a\nb", "en");
    for (const l of allLines(doc)) l.id = "dup";
    const ids = allLines(initEditor(doc).doc).map((l) => l.id);
    expect(new Set(ids).size).toBe(2);
  });
});

describe("structural sharing", () => {
  it("keeps untouched lines identical so their rows can skip re-rendering", () => {
    const base = initEditor(timed("a b\nc d", [0, 5]));
    const s = run(base, { type: "setTime", ref: main("L2", 0), edge: "end", time: 5.5 });
    expect(allLines(s.doc)[0]).toBe(allLines(base.doc)[0]);
    expect(allLines(s.doc)[1]).not.toBe(allLines(base.doc)[1]);
    expect(s.confidence).toBe(base.confidence);
  });
});

describe("history", () => {
  it("undoes and redoes, and an edit after undo drops the redo branch", () => {
    const base = initEditor(timed("a", [1]));
    const edited = run(base, { type: "offset", delta: 1, lines: null }, { type: "offset", delta: 1, lines: null });
    const undone = run(edited, { type: "undo" });
    expect(times(undone, "L1")).toEqual([[2, 3]]);
    expect(times(run(undone, { type: "redo" }), "L1")).toEqual([[3, 4]]);
    expect(run(undone, { type: "offset", delta: 5, lines: null }, { type: "redo" }).future).toHaveLength(0);
  });

  it("is dirty after an edit and clean again after undoing back to the saved doc", () => {
    const base = initEditor(timed("a", [1]));
    const edited = run(base, { type: "offset", delta: 1, lines: null });
    expect(isDirty(base)).toBe(false);
    expect(isDirty(edited)).toBe(true);
    expect(isDirty(run(edited, { type: "undo" }))).toBe(false);
    expect(isDirty(run(edited, { type: "saved" }))).toBe(false);
    const nudgedAfterSave = run(
      base,
      { type: "select", word: main("L1", 0) },
      { type: "nudge", edge: "begin", delta: 0.01 },
      { type: "saved" },
      { type: "nudge", edge: "begin", delta: 0.01 },
      { type: "undo" },
    );
    expect(isDirty(nudgedAfterSave)).toBe(false);
  });

  it("caps the undo stack", () => {
    let s = initEditor(timed("a", [0]));
    for (let i = 0; i < HISTORY_LIMIT + 20; i++) s = editorReducer(s, { type: "offset", delta: 1, lines: null });
    expect(s.past).toHaveLength(HISTORY_LIMIT);
  });
});

describe("re-align range", () => {
  it("spans from the previous line's end to the next line's begin", () => {
    const doc = timed("a b\nc d\ne f", [0, 5, 10]);
    expect(realignRange(doc, ["L2"], 60)).toEqual({ from: 2, to: 10 });
    expect(realignRange(doc, ["L1"], 60)).toEqual({ from: 0, to: 5 });
    expect(realignRange(doc, ["L3"], 60)).toEqual({ from: 7, to: 60 });
  });

  it("widens past neighbours the selection already overlaps", () => {
    const doc = timed("a\nb\nc", [0, 0.5, 10]);
    expect(realignRange(doc, ["L2"], 60)).toEqual({ from: 0, to: 10 });
    expect(realignRange(timed("a\nb", [0, 0.8]), ["L1"], 60)).toEqual({ from: 0, to: 1.5 });
  });
});

describe("selected words and line spans", () => {
  const lineSpan = (state: EditorState, id: string) => {
    const line = allLines(state.doc).find((l) => l.id === id)!;
    return [line.begin, line.end];
  };

  it("keeps each line spanning its first word's begin to its last word's end", () => {
    const doc = timed("one two three", [10]);
    allLines(doc)[0]!.begin = 2;
    allLines(doc)[0]!.end = 40;
    let s = initEditor(doc);
    expect(lineSpan(s, "L1")).toEqual([10, 13]);
    expect(isDirty(s)).toBe(false);
    s = run(s, { type: "setTime", ref: main("L1", 2), edge: "end", time: 15 });
    expect(lineSpan(s, "L1")).toEqual([10, 15]);
    s = run(s, { type: "moveWord", ref: main("L1", 0), begin: 8 });
    expect(lineSpan(s, "L1")).toEqual([8, 15]);
  });

  it("moves only the selected words, in one undo step, never before zero", () => {
    const refs = [main("L1", 1), main("L2", 0)];
    let s = run(initEditor(timed("a b c\nd e", [1, 5])), { type: "selectWords", words: refs, lines: ["L1", "L2"] });
    expect(s.selection.words).toEqual(refs);
    s = run(s, { type: "moveWords", refs, delta: 0.5, gesture: dragGesture(1) }, { type: "moveWords", refs, delta: 0.75, gesture: dragGesture(1) });
    expect(times(s, "L1")).toEqual([
      [1, 2],
      [2.75, 3.75],
      [3.75, 4],
    ]);
    expect(times(s, "L2")).toEqual([
      [5.75, 6.75],
      [6.75, 7],
    ]);
    expect(lineSpan(s, "L2")).toEqual([5.75, 7]);
    expect(times(run(s, { type: "undo" }), "L2")[0]).toEqual([5, 6]);
    s = run(s, { type: "moveWords", refs, delta: -100 });
    expect(times(s, "L1").slice(0, 2)).toEqual([
      [0, 0.05],
      [0.05, 1.05],
    ]);
  });

  it("keeps the word selection when a selected word is grabbed", () => {
    const refs = [main("L1", 0), main("L1", 2)];
    let s = run(initEditor(timed("a b c", [1])), { type: "selectWords", words: refs, lines: ["L1"] });
    s = run(s, { type: "select", word: refs[1]!, keepLines: true });
    expect(s.selection).toEqual({ word: refs[1], words: refs, lines: ["L1"] });
    s = run(s, { type: "select", word: main("L1", 1) });
    expect(s.selection.words).toEqual([main("L1", 1)]);
  });
});

describe("overlapping words", () => {
  it("snap together when a document loads", () => {
    const doc = timed("a b", [0]);
    allLines(doc)[0]!.words[0]!.end = 1.5;
    expect(times(initEditor(doc), "L1")).toEqual([[0, 1.5], [1.5, 2]]);
  });

  it("snap together after alignment, main and backing lanes apart", () => {
    const s = run(initEditor(timed("a b (c d)", [0])), {
      type: "applyAligned",
      result: [
        {
          id: "L1",
          words: [{ start: 0, end: 0.6, confidence: 0 }, { start: 0.5, end: 1, confidence: 0 }],
          background: [{ start: 0.2, end: 0.9, confidence: 0 }, { start: 0.8, end: 1.2, confidence: 0 }],
        },
      ],
    });
    expect(times(s, "L1")).toEqual([[0, 0.6], [0.6, 1]]);
    expect(times(s, "L1", "background")).toEqual([[0.2, 0.9], [0.9, 1.2]]);
  });

});

describe("neighbours give way", () => {
  const abc = () => initEditor(timed("a b c", [0]));

  it("to a dragged word, which keeps its length, in one undo step", () => {
    const gesture = dragGesture(1);
    let s = run(abc(), { type: "moveWord", ref: main("L1", 2), begin: 1.4, gesture });
    expect(times(s, "L1")).toEqual([[0, 1], [1, 1.4], [1.4, 2.4]]);
    s = run(s, { type: "moveWord", ref: main("L1", 2), begin: 1.5, gesture });
    expect(times(s, "L1")).toEqual([[0, 1], [1, 1.5], [1.5, 2.5]]);
    expect(s.past).toHaveLength(1);
    expect(times(run(s, { type: "undo" }), "L1")).toEqual([[0, 1], [1, 2], [2, 3]]);
  });

  it("and come back when the drag moves away again", () => {
    const gesture = dragGesture(2);
    const s = run(abc(), { type: "moveWord", ref: main("L1", 2), begin: 1.2, gesture }, { type: "moveWord", ref: main("L1", 2), begin: 2.3, gesture });
    expect(times(s, "L1")).toEqual([[0, 1], [1, 2], [2.3, 3.3]]);
  });

  it("by shrinking to the floor, then being pushed along, never passed", () => {
    const right = run(abc(), { type: "moveWord", ref: main("L1", 0), begin: 2.5, gesture: dragGesture(3) });
    expect(times(right, "L1")).toEqual([[2.5, 3.5], [3.5, 3.55], [3.55, 3.6]]);
  });

  it("when a word's start is stretched back into the previous word", () => {
    const dragged = run(abc(), { type: "setTime", ref: main("L1", 1), edge: "begin", time: 0.6, gesture: dragGesture(4) });
    expect(times(dragged, "L1")).toEqual([[0, 0.6], [0.6, 2], [2, 3]]);
    const typed = run(abc(), { type: "setTime", ref: main("L1", 1), edge: "begin", time: 0.6 });
    expect(times(typed, "L1")).toEqual([[0, 0.6], [0.6, 2], [2, 3]]);
  });

  it("when the keyboard nudges a start earlier", () => {
    const s = run(abc(), { type: "select", word: main("L1", 1) }, { type: "nudge", edge: "begin", delta: -0.1 }, { type: "nudge", edge: "begin", delta: -0.1 });
    expect(times(s, "L1")).toEqual([[0, 0.8], [0.8, 2], [2, 3]]);
  });

  it("to selected words dragged together", () => {
    const s = run(abc(), { type: "moveWords", refs: [main("L1", 0), main("L1", 1)], delta: 0.5, gesture: dragGesture(5) });
    expect(times(s, "L1")).toEqual([[0.5, 1.5], [1.5, 2.5], [2.5, 3]]);
  });
});
