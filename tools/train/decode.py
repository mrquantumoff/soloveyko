#!/usr/bin/env python3
"""Decodes every song of a CiderLossless library to 16 kHz mono 16-bit samples, <work dir>/audio/<Apple Music id>.pcm.

    decode.py <work dir>
"""
import json, os, pathlib, subprocess, sys
from concurrent.futures import ThreadPoolExecutor

work = pathlib.Path(sys.argv[1]) / "audio"
work.mkdir(exist_ok=True)
songs = json.loads((pathlib.Path.home() / ".config/cider-lossless/downloads-index.json").read_text())


def decode(item) -> bool:
    id, song = item
    out = work / f"{id}.pcm"
    if out.exists():
        return True
    part = out.with_suffix(".part")
    run = subprocess.run(["nice", "ffmpeg", "-v", "error", "-y", "-threads", "1", "-i", song["path"], "-map", "0:a:0", "-ac", "1", "-ar", "16000", "-f", "s16le", part])
    if run.returncode:
        return False
    os.replace(part, out)
    return True


with ThreadPoolExecutor(12) as pool:
    done = list(pool.map(decode, songs.items()))
print(f"{sum(done)} of {len(done)} songs decoded")
