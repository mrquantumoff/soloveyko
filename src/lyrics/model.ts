export type Seconds = number;

/** One timed unit. Apple TTML writes each as a `<span>`; a word split into syllables is several units with `spaceAfter: false`. */
export interface Word {
  text: string;
  begin: Seconds | null;
  end: Seconds | null;
  spaceAfter: boolean;
}

export interface Line {
  id: string;
  agent: string;
  words: Word[];
  /** Backing vocals, written as a nested `<span ttm:role="x-bg">`. */
  background: Word[];
  /** Explicit line timing, used when the document is line-timed or words are untimed. */
  begin: Seconds | null;
  end: Seconds | null;
}

export interface Section {
  /** Apple `itunes:songPart`, e.g. "Verse", "Chorus". */
  songPart: string | null;
  lines: Line[];
}

export interface Agent {
  id: string;
  type: "person" | "group" | "other";
  name: string | null;
}

export type Timing = "Word" | "Line" | "None";

/** Song details written as `ttm:title` and AMLL `amll:meta` entries, the keys lyric players read. */
export interface SongInfo {
  title: string;
  artists: string[];
  album: string;
  isrc: string;
}

export const EMPTY_INFO: SongInfo = { title: "", artists: [], album: "", isrc: "" };

export interface LyricsDoc {
  language: string;
  timing: Timing;
  agents: Agent[];
  sections: Section[];
  songwriters: string[];
  info: SongInfo;
  /** Raw XML of `<head><metadata>` children we don't model (translations, transliterations), preserved on round-trip. */
  extraMetadata: string;
}
