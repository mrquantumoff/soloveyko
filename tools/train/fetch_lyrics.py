#!/usr/bin/env python3
"""Fetches extra lyrics for a CiderLossless library: LRCLIB for every song, and word-timed TTML from amll-ttml-db.

    fetch_lyrics.py <work dir>

Writes <work dir>/lrclib/<Apple Music id>.json and <work dir>/amll/<Apple Music id>.ttml. Songs already answered are
skipped, so it can be stopped and run again.
"""
import json, pathlib, re, sys, time, urllib.error, urllib.parse, urllib.request

from songs import candidates, index

RAW = "https://raw.githubusercontent.com/amll-dev/amll-ttml-db/refs/heads/main/"
HEADERS = {"User-Agent": "lyrics-fetch/1.0"}
work = pathlib.Path(sys.argv[1])
songs = index()


def get(url: str) -> bytes | None:
    for wait in (2, 8, 30, None):
        try:
            return urllib.request.urlopen(urllib.request.Request(url, headers=HEADERS), timeout=40).read()
        except urllib.error.HTTPError as e:
            if e.code == 404:
                return None
            if wait is None:
                raise
            if e.code == 429 and (e.headers.get("Retry-After") or "").isdigit():
                wait = max(wait, min(300, int(e.headers["Retry-After"])))
        except (urllib.error.URLError, TimeoutError, ConnectionError):
            if wait is None:
                raise
        time.sleep(wait)


def seconds(path: str) -> float:
    with open(path, "rb") as f:
        info = f.read(42)[18:26]
    bits = int.from_bytes(info, "big")
    return (bits & (1 << 36) - 1) / (bits >> 44)


def lrclib(item) -> str:
    id, song = item
    out = work / "lrclib" / f"{id}.json"
    if out.exists() or not pathlib.Path(song["path"]).exists():
        return "had"
    query = {"track_name": song["title"], "artist_name": song["artist"], "album_name": song["album"], "duration": round(seconds(song["path"]))}
    try:
        body = json.loads(get("https://lrclib.net/api/get?" + urllib.parse.urlencode(query)) or b"null")
        if not body:
            title = re.sub(r"\s*[(\[](feat|with|ft)\b[^)\]]*[)\]]", "", song["title"], flags=re.I)
            artist = re.split(r",| & ", song["artist"])[0]
            found = json.loads(get("https://lrclib.net/api/search?" + urllib.parse.urlencode({"track_name": title, "artist_name": artist})) or b"[]")
            near = [f for f in found if abs((f["duration"] or 0) - query["duration"]) <= 2 and (f["syncedLyrics"] or f["plainLyrics"])]
            body = min(near, key=lambda f: (not f["syncedLyrics"], abs(f["duration"] - query["duration"])), default=None)
    except Exception as e:
        return f"failed {type(e).__name__}"
    out.write_text(json.dumps(body, ensure_ascii=False))
    return ("synced" if body["syncedLyrics"] else "plain") if body else "missing"


def amll() -> int:
    """Songs share an ISRC or an Apple Music id with an entry."""
    keys = {k: id for id, s in songs.items() for k in (id, s.get("isrc")) if k}
    wanted = {}
    for line in get(RAW + "metadata/raw-lyrics-index.jsonl").decode().splitlines():
        entry = json.loads(line)
        meta = dict(entry["metadata"])
        for key in meta.get("appleMusicId", []) + meta.get("isrc", []):
            if key in keys:
                wanted[keys[key]] = entry["rawLyricFile"]
    for id, name in wanted.items():
        out = work / "amll" / f"{id}.ttml"
        if not out.exists():
            out.write_bytes(get(RAW + "raw-lyrics/" + name))
    return len(wanted)


def timed(id: str) -> bool:
    return any(lines[0][0] is not None for lines in candidates(id, songs[id], work).values())


def main():
    print("amll", amll(), flush=True)
    counts: dict[str, int] = {}
    # One request at a time, or LRCLIB turns them away. Songs that need its line times most come first.
    for n, item in enumerate(sorted(songs.items(), key=lambda s: timed(s[0])), 1):
        result = lrclib(item)
        counts[result] = counts.get(result, 0) + 1
        if result != "had":
            time.sleep(0.5)
        if n % 200 == 0:
            print(n, counts, flush=True)
    print("lrclib", counts, flush=True)


if __name__ == "__main__":
    main()
