#!/usr/bin/env python3
"""Scores word times against the human word times of the JamendoLyrics songs (see fetch_jamendo.py).

    score_words.py <dir> <aligner-id,...> <separator-id|none>

JOBS=4 scores that many songs at once, which makes the seconds per song meaningless. "caught" is the share of the
words more than 0.3 s off that are flagged.
"""
import json, os, pathlib, statistics as st, subprocess, sys, tempfile
from concurrent.futures import ThreadPoolExecutor

root, aligner, separator = pathlib.Path(sys.argv[1]), sys.argv[2], sys.argv[3]
EVAL = pathlib.Path(__file__).resolve().parents[2] / "target/release/eval"



def score(truth: pathlib.Path) -> tuple | None:
    want = json.loads(truth.read_text())
    song = truth.stem
    with tempfile.NamedTemporaryFile(suffix=".json") as words:
        run = subprocess.run(
            [EVAL, aligner, separator, "word", root / f"{song}.mp3", root / "lyrics" / f"{song}.lrc"],
            env=os.environ | {"WORDS": words.name}, capture_output=True, text=True,
        )
        if run.returncode:
            print(f"FAILED {song}: {run.stderr[-300:]}", file=sys.stderr)
            return None
        got = [w for line in json.loads(pathlib.Path(words.name).read_text()) for w in line]
    assert len(got) == len(want["starts"]), f"{song}: {len(got)} words timed of {len(want['starts'])}"
    errors = [g[0] - t if g else float("inf") for g, t in zip(got, want["starts"])]
    result = json.loads(run.stdout.splitlines()[-1])
    flags = [not g or g[2] < -3 for g in got]
    result["ends"] = 100 * st.mean(bool(g) and abs(g[1] - t) <= 0.1 for g, t in zip(got, want["ends"]))
    result["flagged"] = 100 * st.mean(flags)
    result["off"] = [flag for flag, e in zip(flags, errors) if abs(e) > 0.3]
    return want["language"], errors, result


with ThreadPoolExecutor(int(os.environ.get("JOBS", 1))) as pool:
    rows = [r for r in pool.map(score, sorted((root / "truth").glob("*.json"))) if r]


def show(name: str, some: list) -> None:
    within = lambda s: 100 * st.mean(st.mean(abs(e) <= s for e in errors) for _, errors, _ in some)
    timed = [e for _, errors, _ in some for e in errors if e != float("inf")]
    off = [flag for *_, r in some for flag in r["off"]]
    print(f"{name:9} songs={len(some):2} words={sum(len(e) for _, e, _ in some):5}  <=50ms {within(0.05):4.1f}%  <=100ms {within(0.1):4.1f}%  "
          f"<=300ms {within(0.3):4.1f}%  <=1s {within(1):4.1f}%  median {1000 * st.median(map(abs, timed)):3.0f}ms  "
          f"mean {1000 * st.mean(map(abs, timed)):4.0f}ms  bias {1000 * st.median(timed):+4.0f}ms  "
          f"ends<=100ms {st.mean(r['ends'] for *_, r in some):4.1f}%  flagged {st.mean(r['flagged'] for *_, r in some):4.1f}%  caught {sum(off)}/{len(off)}  "
          f"cer {st.mean(r['cer'] for *_, r in some):4.1f}%  {st.mean(r['secs'] for *_, r in some):4.1f}s/song")


print(f"== {aligner} + {separator}")
for language in sorted({l for l, *_ in rows}):
    show(language, [r for r in rows if r[0] == language])
show("all", rows)
