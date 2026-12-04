import { describe, expect, it } from "vitest";
import { parsePlainLyrics, toPlainText } from "./plain";

const texts = (words: { text: string }[]) => words.map((w) => w.text);

describe("parsePlainLyrics", () => {
  it("makes one line per non-empty line and a section per blank-line group", () => {
    const doc = parsePlainLyrics("one two\nthree\n\n\nfour", "en");
    expect(doc.sections.map((s) => s.lines.length)).toEqual([2, 1]);
    expect(doc.language).toBe("en");
    expect(doc.timing).toBe("None");
    expect(doc.agents).toEqual([{ id: "v1", type: "person", name: null }]);
    expect(doc.sections.flatMap((s) => s.lines).map((l) => [l.id, l.agent])).toEqual([
      ["L1", "v1"],
      ["L2", "v1"],
      ["L3", "v1"],
    ]);
  });

  it("splits on whitespace and sets spaceAfter between words only", () => {
    const line = parsePlainLyrics("  la   la\tlo ").sections[0]!.lines[0]!;
    expect(texts(line.words)).toEqual(["la", "la", "lo"]);
    expect(line.words.map((w) => w.spaceAfter)).toEqual([true, true, false]);
    expect(line.words.every((w) => w.begin === null && w.end === null)).toBe(true);
  });

  it("handles CRLF input", () => {
    expect(parsePlainLyrics("a\r\nb\r\n\r\nc").sections.map((s) => s.lines.length)).toEqual([2, 1]);
  });

  describe("section headers", () => {
    it.each([
      ["[Chorus]", "Chorus"],
      ["[Verse 2: Somebody]", "Verse"],
      ["[verse 12]", "Verse"],
      ["[Pre-Chorus]", "PreChorus"],
      ["[pre chorus 2]", "PreChorus"],
      ["[Bridge]", "Bridge"],
      ["[Intro]", "Intro"],
      ["[OUTRO]", "Outro"],
      ["[Hook]", "Hook"],
      ["[Guitar Solo]", null],
    ])("%s -> %s", (header, expected) => {
      const doc = parsePlainLyrics(`${header}\nla la`);
      expect(doc.sections).toHaveLength(1);
      expect(doc.sections[0]!.songPart).toBe(expected);
      expect(doc.sections[0]!.lines).toHaveLength(1);
    });

    it("starts a new section without needing a blank line, and tolerates a blank line after the header", () => {
      const doc = parsePlainLyrics("[Verse]\na\nb\n[Chorus]\n\nc\n\nd");
      expect(doc.sections.map((s) => [s.songPart, s.lines.length])).toEqual([
        ["Verse", 2],
        ["Chorus", 1],
        [null, 1],
      ]);
    });

    it("does not treat bracketed text inside a line as a header", () => {
      const doc = parsePlainLyrics("a [b] c");
      expect(texts(doc.sections[0]!.lines[0]!.words)).toEqual(["a", "[b]", "c"]);
    });
  });

  describe("background parentheses", () => {
    it("moves trailing parens to background, parentheses kept on the first and last word", () => {
      const line = parsePlainLyrics("main words (oh yeah)").sections[0]!.lines[0]!;
      expect(texts(line.words)).toEqual(["main", "words"]);
      expect(texts(line.background)).toEqual(["(oh", "yeah)"]);
      expect(line.words[1]!.spaceAfter).toBe(false);
    });

    it("handles embedded parens", () => {
      const line = parsePlainLyrics("before (mid) after").sections[0]!.lines[0]!;
      expect(texts(line.words)).toEqual(["before", "after"]);
      expect(texts(line.background)).toEqual(["(mid)"]);
    });

    it("joins several groups and supports lines that are only background", () => {
      const line = parsePlainLyrics("a (b) c (d e)").sections[0]!.lines[0]!;
      expect(texts(line.background)).toEqual(["(b)", "(d", "e)"]);
      const only = parsePlainLyrics("(just echo)").sections[0]!.lines[0]!;
      expect(only.words).toEqual([]);
      expect(texts(only.background)).toEqual(["(just", "echo)"]);
    });

    it("leaves unbalanced parentheses and empty groups alone", () => {
      expect(texts(parsePlainLyrics("smile :(").sections[0]!.lines[0]!.words)).toEqual(["smile", ":("]);
      const empty = parsePlainLyrics("a ( ) b").sections[0]!.lines[0]!;
      expect(texts(empty.words)).toEqual(["a", "b"]);
      expect(empty.background).toEqual([]);
    });
  });

  describe("CJK and Thai", () => {
    it("makes each character its own word with spaceAfter only at a space", () => {
      const line = parsePlainLyrics("你好世界 hello 世界").sections[0]!.lines[0]!;
      expect(texts(line.words)).toEqual(["你", "好", "世", "界", "hello", "世", "界"]);
      expect(line.words.map((w) => w.spaceAfter)).toEqual([false, false, false, true, true, false, false]);
    });

    it("splits kana, keeping the long-vowel mark and attached punctuation with its character", () => {
      const line = parsePlainLyrics("らーめん、「すし」").sections[0]!.lines[0]!;
      expect(texts(line.words)).toEqual(["ら", "ー", "め", "ん、", "「す", "し」"]);
    });

    it("keeps Thai combining marks with their consonant", () => {
      const words = parsePlainLyrics("ที่รัก").sections[0]!.lines[0]!.words;
      expect(texts(words)).toEqual(["ที่", "รั", "ก"]);
    });

    it("keeps Latin runs inside CJK text as one word", () => {
      const words = parsePlainLyrics("我爱abc你").sections[0]!.lines[0]!.words;
      expect(texts(words)).toEqual(["我", "爱", "abc", "你"]);
    });
  });
});

describe("toPlainText", () => {
  it("renders headers, blank-line separated sections and trailing background", () => {
    const text = "[Verse]\nfirst line (echo)\nsecond line\n\n[Chorus]\nla la\n\nplain";
    expect(toPlainText(parsePlainLyrics(text))).toBe(text);
  });

  it("wraps background that lacks parentheses", () => {
    const doc = parsePlainLyrics("a (b)");
    doc.sections[0]!.lines[0]!.background[0]!.text = "b";
    expect(toPlainText(doc)).toBe("a (b)");
  });

  it("is the inverse of parsing for CJK and mixed text", () => {
    const text = "你好世界 hello 世界\n\n[Bridge]\n(only echo)";
    const doc = parsePlainLyrics(text);
    expect(toPlainText(doc)).toBe(text);
    expect(parsePlainLyrics(toPlainText(doc))).toEqual(doc);
  });

  it("returns an empty string for no lyrics", () => {
    expect(toPlainText(parsePlainLyrics(""))).toBe("");
  });
});
