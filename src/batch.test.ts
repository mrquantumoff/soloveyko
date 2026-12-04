import { describe, expect, it } from "vitest";
import { kindOf, matchFiles, nameTokens, outputPath } from "./batch";

const pairs = (audio: string[], lyrics: string[]) => matchFiles(audio, lyrics).map((p) => [p.audio, p.lyrics, p.guessed]);

describe("matchFiles", () => {
  it("pairs identical stems across folders", () => {
    expect(pairs(["/m/Yeat - Hatër [4YsCObFC_Ms].opus", "/m/BORED [hEGR_5kHMV8].mp3"], ["/l/BORED [hEGR_5kHMV8].lrc", "/l/Yeat - Hatër [4YsCObFC_Ms].lrc"])).toEqual([
      ["/m/Yeat - Hatër [4YsCObFC_Ms].opus", "/l/Yeat - Hatër [4YsCObFC_Ms].lrc", false],
      ["/m/BORED [hEGR_5kHMV8].mp3", "/l/BORED [hEGR_5kHMV8].lrc", false],
    ]);
  });

  it("ignores video ids, official tags, track numbers, accents and case", () => {
    expect(pairs(["/m/03 - Playboi Carti - Sky [Official Video] [KnumAWWWgUE].opus"], ["/l/playboi carti - sky.txt"])).toEqual([
      ["/m/03 - Playboi Carti - Sky [Official Video] [KnumAWWWgUE].opus", "/l/playboi carti - sky.txt", false],
    ]);
    expect(pairs(["/m/Mavi - yastıgımda saclar (Official Visualizer).opus"], ["/l/MAVI - YASTIGIMDA SAÇLAR.lrc"])[0]![1]).toBe("/l/MAVI - YASTIGIMDA SAÇLAR.lrc");
  });

  it("keeps Cyrillic names apart instead of reducing them to nothing", () => {
    expect(nameTokens("Клоннекс - Попа Яна.lrc")).toEqual(["клоннекс", "попа", "яна"]);
    expect(pairs(["/m/Клоннекс - Попа Яна.opus", "/m/Клоннекс - Банyak.opus"], ["/l/клоннекс - банyak.txt", "/l/Клоннекс - Попа Яна.txt"]).map((p) => p[1])).toEqual([
      "/l/Клоннекс - Попа Яна.txt",
      "/l/клоннекс - банyak.txt",
    ]);
  });

  it("flags similar-name pairs as guesses and leaves weak ones unmatched", () => {
    expect(pairs(["/m/Nettspend - shine n peace (prod. x).mp3", "/m/Yeat - Money.mp3"], ["/l/shine n peace.txt", "/l/Yeat - Talk.txt"])).toEqual([
      ["/m/Nettspend - shine n peace (prod. x).mp3", "/l/shine n peace.txt", true],
      ["/m/Yeat - Money.mp3", null, false],
    ]);
  });

  it("pairs one to one, preferring plain lyrics over an earlier run's TTML", () => {
    expect(pairs(["/m/a.mp3", "/m/b.mp3"], ["/m/a.ttml", "/m/a.txt"])).toEqual([
      ["/m/a.mp3", "/m/a.txt", false],
      ["/m/b.mp3", null, false],
    ]);
  });
});

describe("helpers", () => {
  it("classifies by extension", () => {
    expect([kindOf("x.OPUS"), kindOf("x.lrc"), kindOf("x.ttml"), kindOf("x.jpg")]).toEqual(["audio", "lyrics", "lyrics", null]);
  });

  it("puts output next to the audio or into a folder", () => {
    expect(outputPath("/m/Song [id].opus", null)).toBe("/m/Song [id].ttml");
    expect(outputPath("/m/Song.mp3", "/out/")).toBe("/out/Song.ttml");
    expect(outputPath("C:\\Music\\Song.flac", null)).toBe("C:\\Music\\Song.ttml");
  });
});
