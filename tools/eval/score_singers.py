#!/usr/bin/env python3
"""Scores which of two singers `soloveyko singers` gives each line to, against TTML files known to be right.

    score_singers.py <dir of right .ttml> <dir of labelled .ttml>

Files are paired by name. Either singer may come first, since only who sings together counts.
Lines without a begin and an end are left out.
"""
import pathlib, re, sys
import xml.etree.ElementTree as ET

LENGTHS = {"under 1 s": (0, 1), "1 to 2.5 s": (1, 2.5), "longer": (2.5, float("inf"))}


def seconds(stamp: str) -> float:
    total = 0.0
    for part in stamp.rstrip("s").split(":"):
        total = total * 60 + float(part)
    return total


def lines(path: pathlib.Path) -> list[tuple[str, float | None]]:
    """The singer of every line, and its length if it has one."""
    found = [p.attrib for p in ET.parse(path).iter() if re.sub("{.*}", "", p.tag) == "p"]
    agent = "{http://www.w3.org/ns/ttml#metadata}agent"
    return [(p.get(agent, "v1"), seconds(p["end"]) - seconds(p["begin"]) if "begin" in p and "end" in p else None) for p in found]


def main() -> None:
    right, labelled = map(pathlib.Path, sys.argv[1:3])
    songs, by_length = {}, {name: [] for name in LENGTHS}
    for path in sorted(right.glob("*.ttml")):
        want, got = lines(path), lines(labelled / path.name)
        if len(want) != len(got):
            sys.exit(f"{path.name}: {len(want)} lines and {len(got)} labelled")
        timed = [(a, b, length) for (a, length), (b, _) in zip(want, got) if length is not None]
        if not timed:
            continue
        same = [(a == "v2") == (b == "v2") for a, b, _ in timed]
        if sum(same) * 2 < len(same):
            same = [not s for s in same]
        songs[path.name] = sum(same) / len(same)
        for ok, (_, _, length) in zip(same, timed):
            next(v for k, v in by_length.items() if LENGTHS[k][0] <= length < LENGTHS[k][1]).append(ok)
    if not songs:
        sys.exit(f"No .ttml files with line times in {right}")
    every = [ok for oks in by_length.values() for ok in oks]
    for name, share in sorted(songs.items(), key=lambda s: s[1]):
        print(f"{share:6.1%}  {name}")
    print(f"{len(songs)} songs, {len(every)} lines, {sum(every) / len(every):.1%} right, {sum(s >= .9 for s in songs.values())} songs at 90% or more")
    for name, oks in by_length.items():
        if oks:
            print(f"{sum(oks) / len(oks):6.1%}  {name} ({len(oks)} lines)")


if __name__ == "__main__":
    main()
