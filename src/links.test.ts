import { describe, expect, it } from "vitest";
import { isLink, matchNote, splitLinks, withTrackInfo } from "./links";
import { newDoc } from "./lyrics/ops";

const track = { title: "Song", artists: ["Artist"], duration: 200, name: "Artist - Song" };

describe("links", () => {
  it("tells links from paths", () => {
    expect([isLink("https://youtu.be/x"), isLink("spotify:track:abc"), isLink("/home/me/song.mp3"), isLink("C:\\song.mp3")]).toEqual([true, true, false, false]);
  });

  it("splits pasted links and drops duplicates and junk", () => {
    expect(splitLinks("https://a.com/1\n  https://a.com/2 hello\nhttps://a.com/1")).toEqual(["https://a.com/1", "https://a.com/2"]);
  });

  it("describes the YouTube stand-in for a Spotify track", () => {
    const matched = { url: "u", title: "Song (Official Audio)", channel: "Artist - Topic", duration: 201.2, thumbnail: null };
    expect(matchNote({ path: "p", track, matched })).toBe("Using “Song (Official Audio)” from Artist - Topic, 1.2 s longer than on Spotify.");
    expect(matchNote({ path: "p", track, matched: null })).toBeNull();
  });

  it("fills only an empty title and artist list", () => {
    const empty = newDoc("en", []);
    expect(withTrackInfo(empty, track).info).toMatchObject({ title: "Song", artists: ["Artist"] });
    const named = { ...empty, info: { ...empty.info, title: "Mine" } };
    expect(withTrackInfo(named, track).info).toMatchObject({ title: "Mine", artists: ["Artist"] });
  });
});
