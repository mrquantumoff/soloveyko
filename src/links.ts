import type { FetchStage, RemoteAudio, Track } from "./api";
import type { LyricsDoc } from "./lyrics/model";

export const FETCH_LABEL: Record<FetchStage, string> = {
  finding: "Finding the song",
  downloading: "Downloading",
};

/** A song link rather than a file path: Spotify, YouTube or anything else yt-dlp reads. */
export const isLink = (source: string): boolean => /^(https?:\/\/|spotify:track:)/i.test(source.trim());

/** Pasted text split into links, one per line or separated by spaces. */
export const splitLinks = (text: string): string[] => [...new Set(text.split(/\s+/).filter(isLink))];

/** Which YouTube upload stands in for a Spotify track, and how its length compares. */
export function matchNote({ track, matched }: RemoteAudio): string | null {
  if (!matched) return null;
  const delta = track.duration === null ? 0 : matched.duration - track.duration;
  const off = Math.abs(delta) < 0.5 ? "the same length as on Spotify" : `${Math.abs(delta).toFixed(1)} s ${delta > 0 ? "longer" : "shorter"} than on Spotify`;
  return `Using “${matched.title}” from ${matched.channel || "YouTube"}, ${off}.`;
}

/** Fills an empty title and artist list from the link, keeping anything the lyrics already name. */
export function withTrackInfo(doc: LyricsDoc, track: Track): LyricsDoc {
  const info = {
    ...doc.info,
    title: doc.info.title || track.title,
    artists: doc.info.artists.length ? doc.info.artists : track.artists,
  };
  return info.title === doc.info.title && info.artists === doc.info.artists ? doc : { ...doc, info };
}
