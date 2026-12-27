#!/usr/bin/env python3
"""Fetches the JamendoLyrics songs, with their word times, into a folder run.sh and score_words.py can read.

    fetch_jamendo.py <dir> [songs per language]     (all 79 songs by default)
"""
import csv, json, pathlib, sys, urllib.parse, urllib.request
from concurrent.futures import ThreadPoolExecutor

BASE = "https://huggingface.co/datasets/jamendolyrics/jamendolyrics/resolve/main/"

CODES = {"English": "en", "French": "fr", "German": "de", "Spanish": "es"}


def get(path: str) -> bytes:
    with urllib.request.urlopen(BASE + urllib.parse.quote(path), timeout=60) as r:
        return r.read()


def stamp(t: float) -> str:
    return f"[{int(t // 60):02}:{t % 60:06.3f}]"


def fetch(out: pathlib.Path, name: str, language: str) -> None:
    audio = out / f"{name}.mp3"
    if not audio.exists():
        audio.write_bytes(get(f"subsets/{CODES[language]}/mp3/{name}.mp3"))
    text = get(f"lyrics/{name}.txt").decode()
    words = list(csv.DictReader(get(f"annotations/words/{name}.csv").decode().splitlines()))
    lines = [l.split() for l in text.splitlines() if l.split()]
    starts, ends = ([float(w[edge]) for w in words] for edge in ("word_start", "word_end"))
    if sum(map(len, lines)) != len(starts):
        print(f"skipping {name}: {sum(map(len, lines))} words in the lyrics, {len(starts)} in the times", file=sys.stderr)
        audio.unlink()
        return
    lrc, at = [], 0
    for line in lines:
        # Parentheses would move words to the backing vocals, which this set doesn't tell apart.
        lrc.append(stamp(starts[at]) + " ".join(line).replace("(", "").replace(")", ""))
        at += len(line)
    (out / "lyrics" / f"{name}.lrc").write_text("\n".join(lrc))
    (out / "truth" / f"{name}.json").write_text(json.dumps({"language": language, "starts": starts, "ends": ends}))


def main() -> None:
    out = pathlib.Path(sys.argv[1])
    each = int(sys.argv[2]) if len(sys.argv) > 2 else None
    for d in ("lyrics", "truth"):
        (out / d).mkdir(parents=True, exist_ok=True)
    songs: dict[str, list[str]] = {}
    for row in csv.DictReader(get("JamendoLyrics.csv").decode().splitlines()):
        songs.setdefault(row["Language"], []).append(row["Filepath"].removesuffix(".mp3"))
    with ThreadPoolExecutor(8) as pool:
        list(pool.map(lambda s: fetch(out, *s), [(n, lang) for lang, names in songs.items() for n in names[:each]]))


main()
