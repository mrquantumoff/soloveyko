import { describe, expect, it } from "vitest";
import { APPLE_FIXTURE } from "./fixture";
import type { LyricsDoc } from "./model";
import { formatTime, parseTime, parseTtml, serializeTtml } from "./ttml";

const texts = (words: { text: string }[]) => words.map((w) => w.text);

describe("parseTime", () => {
  it.each([
    ["12.345", 12.345],
    ["12", 12],
    ["1:02.345", 62.345],
    ["01:02:03.456", 3723.456],
    ["12.3s", 12.3],
    ["1500ms", 1.5],
    ["2m", 120],
    ["1h", 3600],
    ["  0:07.621 ", 7.621],
    ["02:51.030", 171.03],
  ])("parses %s", (input, expected) => {
    expect(parseTime(input)).toBe(expected);
  });

  it.each(["", "abc", "1:", "1:2:3:4", "-5", "12x"])("rejects %j", (input) => {
    expect(parseTime(input)).toBeNull();
  });
});

describe("formatTime", () => {
  it.each([
    [0, "0.000"],
    [12.345, "12.345"],
    [59.9996, "1:00.000"],
    [62.345, "1:02.345"],
    [3723.456, "1:02:03.456"],
    [-1, "0.000"],
  ])("formats %s", (input, expected) => {
    expect(formatTime(input)).toBe(expected);
  });

  it("round-trips through parseTime", () => {
    for (const t of [0.001, 7.621, 61.1, 599.999, 4000.25]) expect(parseTime(formatTime(t))).toBe(t);
  });
});

describe("parseTtml on an Apple-style fixture", () => {
  const doc = parseTtml(APPLE_FIXTURE);

  it("reads document metadata", () => {
    expect(doc.language).toBe("en");
    expect(doc.timing).toBe("Word");
    expect(doc.agents).toEqual([
      { id: "v1", type: "person", name: null },
      { id: "v2", type: "person", name: "Pim & Pam" },
    ]);
    expect(doc.songwriters).toEqual(["Ada Nonsense", "Bo Gibberish"]);
  });

  it("keeps the translation block verbatim but not the songwriters", () => {
    expect(doc.extraMetadata).toContain("<translations>");
    expect(doc.extraMetadata).toContain("Hallo Quatsch");
    expect(doc.extraMetadata).not.toContain("songwriter");
  });

  it("reads sections and song parts", () => {
    expect(doc.sections.map((s) => s.songPart)).toEqual(["Verse", "Chorus", "Outro"]);
    expect(doc.sections.map((s) => s.lines.length)).toEqual([2, 1, 1]);
  });

  it("treats adjacent spans as syllables and spaced spans as words", () => {
    const line = doc.sections[0]!.lines[0]!;
    expect(line.id).toBe("L1");
    expect(texts(line.words)).toEqual(["Flib", "bo", "ra", "zing"]);
    expect(line.words.map((w) => w.spaceAfter)).toEqual([true, false, false, false]);
    expect(line.words[1]).toMatchObject({ begin: 1, end: 1.5 });
    expect(line.begin).toBeNull();
  });

  it("keeps bg text exactly as written, parentheses included", () => {
    const line = doc.sections[0]!.lines[1]!;
    expect(line.agent).toBe("v2");
    expect(texts(line.background)).toEqual(["(ooh", "la)"]);
    expect(line.words[2]!.spaceAfter).toBe(true);
    expect(line.background[0]!.spaceAfter).toBe(true);
    expect(line.background[1]!.spaceAfter).toBe(false);
  });

  it("handles backing vocals written before the main words", () => {
    const line = doc.sections[1]!.lines[0]!;
    expect(texts(line.background)).toEqual(["(hey)"]);
    expect(texts(line.words)).toEqual(["Zorp", "zorp"]);
  });

  it("parses hour-less minute timestamps", () => {
    expect(doc.sections[2]!.lines[0]!.words[0]).toMatchObject({ begin: 65, end: 65.5 });
  });
});

describe("round trip", () => {
  const doc = parseTtml(APPLE_FIXTURE);
  const xml = serializeTtml(doc);

  it("parse, serialize, parse yields an equal document", () => {
    expect(parseTtml(xml)).toEqual(doc);
  });

  it("reaches a fixed point after one serialization", () => {
    expect(serializeTtml(parseTtml(xml))).toBe(xml);
  });

  it("emits compact output with computed times and Apple time format", () => {
    expect(xml).not.toContain("\n");
    expect(xml).toContain('<body dur="1:05.500">');
    expect(xml).toContain('<div begin="0.500" end="6.250" itunes:songPart="Verse">');
    expect(xml).toContain('<p begin="3.000" end="6.250" itunes:key="L2" ttm:agent="v2">');
  });

  it("preserves whitespace semantics between spans", () => {
    expect(xml).toContain(
      '<span begin="0.500" end="1.000">Flib</span> <span begin="1.000" end="1.500">bo</span><span begin="1.500" end="2.000">ra</span>',
    );
    expect(xml).toContain('<span begin="5.000" end="5.500">(ooh</span> <span begin="5.500" end="6.250">la)</span></span></p>');
  });

  it("writes bg first only when it starts first", () => {
    expect(xml).toContain('<p begin="6.500" end="9.000" itunes:key="L3" ttm:agent="v1"><span ttm:role="x-bg">');
    expect(xml).toContain('</span></span> <span begin="7.000" end="8.000">Zorp</span>');
  });

  it("recomputes timing after an edit instead of trusting stale attributes", () => {
    const edited: LyricsDoc = structuredClone(doc);
    edited.sections[0]!.lines[0]!.words[0]!.begin = 0.25;
    expect(serializeTtml(edited)).toContain('<p begin="0.250" end="3.000" itunes:key="L1"');
    expect(serializeTtml(edited)).toContain('<div begin="0.250" end="6.250"');
  });
});

describe("other inputs", () => {
  const shell = (body: string, head = "<head><metadata/></head>", timing = "Line") =>
    `<tt xmlns="http://www.w3.org/ns/ttml" xmlns:itunes="http://music.apple.com/lyric-ttml-internal" xmlns:ttm="http://www.w3.org/ns/ttml#metadata" itunes:timing="${timing}" xml:lang="fr">${head}<body>${body}</body></tt>`;

  it("splits line-timed text into untimed words and keeps line times", () => {
    const doc = parseTtml(shell('<div><p begin="1.5" end="4s" ttm:agent="v1">Nib nab  nub</p></div>'));
    const line = doc.sections[0]!.lines[0]!;
    expect(doc.timing).toBe("Line");
    expect(texts(line.words)).toEqual(["Nib", "nab", "nub"]);
    expect(line.words.every((w) => w.begin === null && w.end === null)).toBe(true);
    expect([line.begin, line.end]).toEqual([1.5, 4]);
    expect(doc.agents.map((a) => a.id)).toEqual(["v1"]);
  });

  it("serializes line-timed docs without spans", () => {
    const doc = parseTtml(shell('<div><p begin="1.5" end="4s" ttm:agent="v1">Nib nab nub</p></div>'));
    const xml = serializeTtml(doc);
    expect(xml).toContain('itunes:timing="Line"');
    expect(xml).toContain('<p begin="1.500" end="4.000" itunes:key="L1" ttm:agent="v1">Nib nab nub</p>');
    expect(xml).not.toContain("<span");
    expect(parseTtml(xml)).toEqual(doc);
  });

  it("accepts a different prefix for the iTunes namespace and the song-part spelling", () => {
    const xml = shell('<div xx:song-part="Bridge"><p>a</p></div>').replace(/itunes:/g, "xx:").replace("xmlns:itunes", "xmlns:xx");
    expect(parseTtml(xml).sections[0]!.songPart).toBe("Bridge");
  });

  it("escapes XML in words and agent names, and round-trips them", () => {
    const doc = parseTtml(shell("<div><p>Q &amp; A &lt;ok&gt;</p></div>"));
    expect(texts(doc.sections[0]!.lines[0]!.words)).toEqual(["Q", "&", "A", "<ok>"]);
    doc.agents[0]!.name = 'Say "hi" & <bye>';
    const xml = serializeTtml(doc);
    expect(xml).toContain("Q &amp; A &lt;ok&gt;");
    expect(xml).toContain('Say "hi" &amp; &lt;bye&gt;');
    expect(parseTtml(xml)).toEqual(doc);
  });

  it("omits iTunesMetadata when there are no songwriters or extras", () => {
    const doc = parseTtml(shell("<div><p>a</p></div>"));
    expect(serializeTtml(doc)).not.toContain("iTunesMetadata");
  });

  it("creates iTunesMetadata for songwriters alone, and merges into an existing block", () => {
    const doc = parseTtml(shell("<div><p>a</p></div>"));
    doc.songwriters = ["X"];
    expect(serializeTtml(doc)).toContain("<iTunesMetadata");
    expect(parseTtml(serializeTtml(doc)).songwriters).toEqual(["X"]);

    const withTranslation = parseTtml(APPLE_FIXTURE);
    withTranslation.songwriters = ["Only One"];
    const xml = serializeTtml(withTranslation);
    expect(xml.match(/<iTunesMetadata/g)).toHaveLength(1);
    expect(parseTtml(xml).songwriters).toEqual(["Only One"]);
    expect(parseTtml(xml).extraMetadata).toBe(withTranslation.extraMetadata);
  });

  it("omits begin and end when nothing is timed", () => {
    const doc = parseTtml(shell("<div><p>plain words</p></div>", undefined, "None"));
    expect(doc.timing).toBe("None");
    const xml = serializeTtml(doc);
    expect(xml).toContain('<p itunes:key="L1" ttm:agent="v1">plain words</p>');
    expect(xml).toContain("<body>");
  });

  it("rejects malformed and non-TTML input", () => {
    expect(() => parseTtml("<tt><body></tt>")).toThrow(/Invalid TTML/);
    expect(() => parseTtml("<html/>")).toThrow(/Invalid TTML/);
    expect(() => parseTtml("")).toThrow(/Invalid TTML/);
  });
});

describe("song info", () => {
  const xml = `<tt xmlns="http://www.w3.org/ns/ttml" xmlns:ttm="http://www.w3.org/ns/ttml#metadata" xmlns:amll="http://www.example.com/ns/amll"><head><metadata>
    <ttm:title>Ignored when AMLL names it</ttm:title><amll:meta key="musicName" value="Paris Hilton"/>
    <amll:meta key="artists" value="Nettspend"/><amll:meta key="artists" value="Guest"/><amll:meta key="album" value="Bad Ass F*cking Kid"/>
    <amll:meta key="ncmMusicId" value="123"/>
  </metadata></head><body><div><p begin="1" end="2"><span begin="1" end="2">hi</span></p></div></body></tt>`;

  it("reads title, artists and album, keeping unknown AMLL keys verbatim", () => {
    const doc = parseTtml(xml);
    expect(doc.info).toEqual({ title: "Ignored when AMLL names it", artists: ["Nettspend", "Guest"], album: "Bad Ass F*cking Kid", isrc: "" });
    expect(doc.extraMetadata).toContain('key="ncmMusicId"');
  });

  it("writes edited info that reads back the same", () => {
    const doc = parseTtml(xml);
    const edited: LyricsDoc = { ...doc, info: { title: "Paris Hilton", artists: ["Nettspend"], album: "", isrc: "USUM72400001" } };
    const out = serializeTtml(edited);
    expect(out).toContain('<amll:meta key="isrc" value="USUM72400001"/>');
    expect(out).toContain("<ttm:title>Paris Hilton</ttm:title>");
    expect(parseTtml(out).info).toEqual(edited.info);
    expect(serializeTtml({ ...doc, info: { title: "", artists: [], album: "", isrc: "" } })).not.toContain("musicName");
  });
});
