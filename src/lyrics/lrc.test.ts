import { describe, expect, it } from "vitest";
import { parseLrc } from "./lrc";

const texts = (words: { text: string }[]) => words.map((w) => w.text);

describe("parseLrc line-synced", () => {
  const doc = parseLrc("[ar:Nobody]\n[ti:Nonsense]\n[00:12.50]Hello there\n[00:15.00]General Kenobi\n[00:20.5]last one\n");

  it("sets begin from the tag and end from the next line", () => {
    const lines = doc.sections[0]!.lines;
    expect(lines.map((l) => [l.begin, l.end])).toEqual([
      [12.5, 15],
      [15, 20.5],
      [20.5, null],
    ]);
    expect(texts(lines[0]!.words)).toEqual(["Hello", "there"]);
    expect(lines[0]!.words.every((w) => w.begin === null)).toBe(true);
    expect(doc.timing).toBe("Line");
    expect(lines.map((l) => l.id)).toEqual(["L1", "L2", "L3"]);
  });

  it("supports several tags per line, sorts by time, and treats empty lines as end markers", () => {
    const d = parseLrc("[01:00.00]\n[00:30.00][01:10.00]again\n[00:10.00]first");
    const lines = d.sections[0]!.lines;
    expect(lines.map((l) => [texts(l.words).join(" "), l.begin, l.end])).toEqual([
      ["first", 10, 30],
      ["again", 30, 60],
      ["again", 70, null],
    ]);
  });

  it("parses fractions of 1 to 3 digits, minutes over 59 and mm:ss without fraction", () => {
    const d = parseLrc("[00:01.5]a\n[00:02.25]b\n[00:03.125]c\n[100:00]d");
    expect(d.sections[0]!.lines.map((l) => l.begin)).toEqual([1.5, 2.25, 3.125, 6000]);
  });

  it("applies the offset tag (positive shifts earlier)", () => {
    const d = parseLrc("[offset:500]\n[00:10.00]a");
    expect(d.sections[0]!.lines[0]!.begin).toBe(9.5);
  });

  it("moves parenthesised adlibs to the background, like plain lyrics", () => {
    const [line, adlibOnly] = parseLrc("[00:01.00]Blatt, the knees, yeah (woah)\n[00:03.00](Let's go)").sections[0]!.lines;
    expect(texts(line!.words)).toEqual(["Blatt,", "the", "knees,", "yeah"]);
    expect(texts(line!.background)).toEqual(["(woah)"]);
    expect([line!.begin, line!.end]).toEqual([1, 3]);
    expect(adlibOnly!.words).toEqual([]);
    expect(texts(adlibOnly!.background)).toEqual(["(Let's", "go)"]);
  });

  it("returns an empty document for text with no lyrics", () => {
    const d = parseLrc("[ar:x]\njust some text");
    expect(d.sections).toEqual([]);
    expect(d.timing).toBe("None");
  });

  it("splits CJK in line-synced text", () => {
    const d = parseLrc("[00:01.00]你好 ok");
    expect(texts(d.sections[0]!.lines[0]!.words)).toEqual(["你", "好", "ok"]);
  });
});

describe("parseLrc enhanced word-synced", () => {
  it("uses each tag as the word begin and the next tag as its end", () => {
    const d = parseLrc("[00:12.00]<00:12.00>Hello <00:12.50>big <00:13.00>world <00:14.00>\n[00:15.00]<00:15.00>Next");
    const [one, two] = d.sections[0]!.lines;
    expect(texts(one!.words)).toEqual(["Hello", "big", "world"]);
    expect(one!.words.map((w) => [w.begin, w.end, w.spaceAfter])).toEqual([
      [12, 12.5, true],
      [12.5, 13, true],
      [13, 14, false],
    ]);
    expect([one!.begin, one!.end]).toEqual([null, null]);
    expect(d.timing).toBe("Word");
    expect(two!.words[0]).toMatchObject({ text: "Next", begin: 15, end: 16 });
  });

  it("ends an unclosed last word at the next line's begin", () => {
    const d = parseLrc("[00:01.00]<00:01.00>a <00:01.40>b\n[00:03.00]<00:03.00>c <00:03.50>");
    const [one] = d.sections[0]!.lines;
    expect(one!.words.map((w) => w.end)).toEqual([1.4, 3]);
  });

  it("makes adjacent tags without whitespace into syllables", () => {
    const d = parseLrc("[00:01.00]<00:01.00>won<00:01.30>der <00:01.80>");
    const words = d.sections[0]!.lines[0]!.words;
    expect(texts(words)).toEqual(["won", "der"]);
    expect(words.map((w) => w.spaceAfter)).toEqual([false, false]);
  });

  it("mixes with line-synced lines and reports Line timing", () => {
    const d = parseLrc("[00:01.00]<00:01.00>a <00:02.00>\n[00:03.00]plain");
    expect(d.timing).toBe("Line");
  });
});
