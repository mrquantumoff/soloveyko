"""Fetch line-synced lyrics from LRCLIB for every audio file in a folder.

    python3 fetch_lrclib.py <audio_dir> [stem=lrclib_id ...]

Writes <audio_dir>/lyrics/<stem>.lrc. Matches by tag/filename artist + title and a duration within
4 s; pass stem=id to pin an entry by its LRCLIB id when the search misses.
"""
import json, os, re, subprocess, sys, urllib.parse, urllib.request

UA = {"User-Agent": "soloveyko-eval/0.1"}
AUDIO = re.compile(r"\.(flac|mp3|m4a|opus|ogg|webm|wav)$", re.I)


def get(url):
    return json.load(urllib.request.urlopen(urllib.request.Request(url, headers=UA)))


def probe(path):
    out = subprocess.check_output(["ffprobe", "-v", "error", "-show_entries", "format=duration:format_tags", "-of", "json", path])
    fmt = json.loads(out)["format"]
    return float(fmt["duration"]), {k.lower(): v for k, v in fmt.get("tags", {}).items()}


def clean_title(title, stem):
    t = re.sub(r"\s*\[[\w-]{11}\]$", "", title or stem)
    t = re.sub(r"\s*[\(\[](official|lyric|audio|visualizer|music video)[^\)\]]*[\)\]]", "", t, flags=re.I)
    return t.split(" - ")[-1].strip()


def main():
    audio_dir = sys.argv[1]
    pins = dict(arg.split("=", 1) for arg in sys.argv[2:])
    out_dir = os.path.join(audio_dir, "lyrics")
    os.makedirs(out_dir, exist_ok=True)
    for name in sorted(os.listdir(audio_dir)):
        if not AUDIO.search(name):
            continue
        stem = os.path.splitext(name)[0]
        out = os.path.join(out_dir, stem + ".lrc")
        if os.path.exists(out):
            continue
        if stem in pins:
            entry = get(f"https://lrclib.net/api/get/{pins[stem]}")
            open(out, "w").write(entry["syncedLyrics"])
            print(f"pinned  {stem} -> {entry['artistName']} | {entry['trackName']}")
            continue
        dur, tags = probe(os.path.join(audio_dir, name))
        title = clean_title(tags.get("title"), stem)
        artist = (tags.get("artist") or "").split(",")[0].strip()
        queries = ([{"track_name": title, "artist_name": artist}] if artist else []) + [{"q": f"{artist} {title}".strip()}]
        cands = []
        for q in queries:
            cands = [c for c in get("https://lrclib.net/api/search?" + urllib.parse.urlencode(q))
                     if c.get("syncedLyrics") and c.get("duration") and abs(c["duration"] - dur) < 4]
            if cands:
                break
        if not cands:
            print(f"missing {stem} ({artist} | {title}, {dur:.0f}s)")
            continue
        best = min(cands, key=lambda c: abs(c["duration"] - dur))
        open(out, "w").write(best["syncedLyrics"])
        print(f"ok      {stem} -> {best['artistName']} | {best['trackName']}")


if __name__ == "__main__":
    main()
