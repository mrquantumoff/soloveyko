"""Cuts aligned songs (align.py's output) into training clips."""
import collections, itertools, json, pathlib, random, re
from typing import NamedTuple

from songs import split

LOST = -4.0  # songs below this have the wrong lyrics: another song's score -4.2 or less, and right ones -3.4 or more
BAD_LINE = -4.5  # lines below this aren't sung as written, unless two sources agree on them
LONGEST_WORD = 250
LONGEST_LINE = 600  # frames; a doubtful line that seems longer was stretched over a break
SURE = -1.5  # words of lines above this are timed well enough to cut between


def read(path: pathlib.Path) -> dict[str, dict]:
    """Songs by id, each with its best version's `lines`, its `lang` and its `split`."""
    rows = [json.loads(l) for l in open(path)]
    songs = {}
    for row in rows:
        versions = row["versions"]
        if not versions:
            continue
        source = max(versions, key=lambda v: (round(versions[v]["score"], 1), v == "apple"))
        chosen = versions[source]
        texts = [" ".join(l["text"] for l in v["lines"]) for v in versions.values()]
        agree = len(texts) == 2 and overlap(*texts) > 0.8
        lines = [l | {"ok": "*" not in l["raw"] and (agree or l["score"] > BAD_LINE)} for l in chosen["lines"]]
        if len(versions) == 2:
            uncensor(lines, versions[({*versions} - {source}).pop()]["lines"])
        songs[row["id"]] = {k: row[k] for k in ("id", "artist", "title", "isrc", "frames")} | {
            "source": source, "lines": lines, "lang": chosen["lang"], "score": chosen["score"], "timed": chosen["timed"], "ok": agree or chosen["score"] > LOST}
    parts = split({id: (s["artist"], s["lang"]) for id, s in songs.items()})
    held = collections.defaultdict(set)
    for id, s in songs.items():
        s["split"] = parts[id]
        if parts[id] != "train":
            for g in grams(s):
                held[g].add(id)
    seen = set()
    for id, s in songs.items():
        key = " ".join(l["text"] for l in s["lines"])
        g = grams(s)
        # Remixes and features of held-out songs, and second copies of a song, don't train.
        copied = collections.Counter(i for x in g for i in held.get(x, ()))
        if s["split"] == "train" and (key in seen or (g and copied and copied.most_common(1)[0][1] > 0.2 * len(g))):
            s["ok"] = False
        seen.add(key)
    return songs


def grams(song: dict) -> set[str]:
    words = " ".join(l["text"] for l in song["lines"]).split()
    return {" ".join(words[i:i + 6]) for i in range(len(words) - 5)}


def overlap(a: str, b: str) -> float:
    a, b = collections.Counter(a.split()), collections.Counter(b.split())
    return 2 * sum((a & b).values()) / max(1, sum(a.values()) + sum(b.values()))


def uncensor(lines: list[dict], other: list[dict]):
    """Takes a censored line from the other version, if that has the same line without stars at the same time."""
    for i, line in enumerate(lines):
        if "*" in line["raw"]:
            near = [o for o in other if "*" not in o["raw"] and abs(o["start"] - line["start"]) < 50 and o["score"] > line["score"] - 0.5]
            plain = re.sub(r"\S*\*\S*", "", line["raw"].lower())
            near = [o for o in near if overlap(re.sub(r"[^\w\s']", " ", plain), o["text"]) > 0.6]
            if near:
                lines[i] = max(near, key=lambda o: o["score"]) | {"ok": True}


class Cut(NamedTuple):
    """Part of a song, in frames. `onsets` are the words whose start is well known: (frame, place in the text)."""
    start: int
    end: int
    text: str
    onsets: list[tuple[int, int]]


def cuts(song: dict) -> list[tuple[int, int, str, bool] | None]:
    """The song as pieces (from, to, text, timed well) that meet in the gaps between words, with None where lyrics can't
    be trusted."""
    pieces: list = []
    lines = song["lines"]
    for n, line in enumerate(lines):
        if not line["ok"]:
            pieces.append(None)
        elif line["score"] > SURE:
            words = line["text"].split()
            pieces += [(a, b, w, True) if b - a <= LONGEST_WORD else None for (a, b), w in zip(line["words"], words)]
        else:
            # The model may be wrong about where it is, so trust the time it came with.
            start = line["at"] if line["at"] is not None else line["start"]
            after = next((l["at"] if l["at"] is not None else l["start"] for l in lines[n + 1:n + 2]), min(line["end"] + 25, song["frames"]))
            end = max(start + 1, min(after, max(line["end"], start + 50)))
            pieces.append((start, end, line["text"], False) if end - start <= LONGEST_LINE else None)
    return pieces


def clips(song: dict, rng: random.Random | None, shortest=250, longest=1250) -> list[Cut]:
    """Clips to train or score on. With `rng`, lengths and places are random; without, as long as they can be."""
    out, run = [], []

    def close(after: int):
        if run:
            begin = max(run[0][0] - (rng.randint(3, 60) if rng else 15), run[0][4])
            end = min(run[-1][1] + (rng.randint(5, 60) if rng else 25), after)
            text = " ".join(p[2] for p in run)
            whole = max(p[1] for p in run) <= end + 5
            if whole and end - begin >= 100 and len(text) >= 5 and end - begin > 1.3 * len(text):
                places = itertools.accumulate((len(p[2]) + 1 for p in run), initial=0)
                out.append(Cut(begin, end, text, [(p[0], at) for p, at in zip(run, places) if p[3]]))
        run.clear()

    limit = rng.randint(shortest, longest) if rng else 750
    last, skipped = 0, False  # where the last word ended, and whether words after it were left out
    for piece in cuts(song):
        if piece is None:
            close(last + 5)
            skipped = True
            continue
        a, b, text, sure = piece
        if skipped:
            last, skipped = max(last, a - 5), False
        between = (last + a) // 2 if a > last else a
        if run and (b - run[0][0] > limit or a - last > 400 or a < run[-1][0]):
            close(between)
            limit = rng.randint(shortest, longest) if rng else 750
        run.append((a, b, text, sure, between))
        last = max(last, b)
    close(song["frames"])
    return out


if __name__ == "__main__":
    import sys

    songs = read(pathlib.Path(sys.argv[1]))
    print("sources", collections.Counter(s["source"] for s in songs.values()), "left out", sum(not s["ok"] for s in songs.values()))
    for part in ("train", "dev", "test", "known"):
        chosen = [s for s in songs.values() if s["split"] == part and s["ok"]]
        cut = [c for s in chosen for c in clips(s, random.Random(0) if part == "train" else None)]
        print(part, len(chosen), "songs", dict(collections.Counter(s["lang"] for s in chosen)), len(cut), "clips", f"{sum(b - a for a, b, *_ in cut) / 180000:.1f} h")
        if part != "train":
            print("   ", collections.Counter(s["artist"] for s in chosen).most_common(60))
