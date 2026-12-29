"""The library as training data: which lyrics each song has, how their text is written, and who is held out."""
import functools, hashlib, json, os, pathlib, re, unicodedata

import numpy as np

HOP = 320  # samples per frame at 16 kHz
LIBRARY = pathlib.Path.home() / ".config/cider-lossless"
STAMP = re.compile(r"\[(\d+):(\d+(?:\.\d+)?)\]")
GERMAN = {"und", "ich", "nicht", "das", "ist", "der"}
KNOWN = json.loads(os.environ.get("KNOWN", "{}"))  # {"artist": how many of their songs to hold out}
TURKISH = {"bir", "ve", "ben", "bu", "için", "gibi", "değil", "yok"}


def index() -> dict[str, dict]:
    return json.loads((LIBRARY / "downloads-index.json").read_text())


def language(text: str) -> str:
    text = text.lower()
    if sum("\u0400" <= c < "\u0530" for c in text) > 0.3 * len(text):
        return "uk" if sum(c in "іїєґ" for c in text) > sum(c in "ыэъё" for c in text) else "ru"
    words = set(text.split())
    if len(words & GERMAN) >= 5:
        return "de"
    return "tr" if len(words & TURKISH) >= 4 else "en"


def normalize(text: str, vocab: dict[str, int], lang: str) -> str:
    """Lower-case words of the model's characters, separated by single spaces."""
    text = unicodedata.normalize("NFC", text)
    if lang == "tr":
        text = text.replace("I", "ı")
    text = text.replace("İ", "i").lower()
    for a, b in (("’", "'"), ("‘", "'"), ("ʼ", "'"), ("`", "'"), ("ґ", "г")):
        text = text.replace(a, b)
    return " ".join("".join(c if c in vocab and c != "|" else "" if c.isalpha() else " " for c in text).split())


def lyrics(text: str) -> list[tuple[float | None, str]]:
    """Lines with their start time, if they have one. Empty timed lines stay: they end the line before."""
    out = []
    for line in text.splitlines():
        stamps = list(STAMP.finditer(line))
        words = STAMP.sub("", re.sub(r"<\d+:[\d.]+>", "", line)).strip()
        if re.fullmatch(r"\[[^\]]*\]|♪+", words):
            words = ""
        if stamps:
            out += [(int(s[1]) * 60 + float(s[2]), words) for s in stamps]
        elif words and not re.match(r"\[\w+:", line):
            out.append((None, words))
    timed = [l for l in out if l[0] is not None]
    return sorted(timed, key=lambda l: l[0]) if len(timed) > len(out) / 2 else [(None, w) for _, w in out if w]


def candidates(id: str, song: dict, work: pathlib.Path) -> dict[str, list[tuple[float | None, str]]]:
    """Every version of a song's lyrics by where it comes from. Times Soloveyko made itself are left out."""
    found = {}
    base = pathlib.Path(song["path"])
    own = (LIBRARY / "lyrics" / f"{id}.ttml").exists()
    for kind in (".lrc", ".txt"):
        path = base.with_suffix(kind)
        if path.exists():
            lines = lyrics(path.read_text(errors="replace"))
            found["apple"] = [(None, w) for _, w in lines if w] if own else lines
            break
    fetched = work / "lrclib" / f"{id}.json"
    entry = json.loads(fetched.read_text()) if fetched.exists() else None
    if entry:
        found["lrclib"] = lyrics(entry["syncedLyrics"] or entry["plainLyrics"] or "")
    return {k: v for k, v in found.items() if sum(bool(w) for _, w in v) >= 4}


def lead(artist: str) -> str:
    return re.split(r",| & ", artist)[0]


@functools.cache
def _rank(artist: str) -> str:
    return hashlib.sha256(f"soloveyko {artist}".encode()).hexdigest()


def split(songs: dict[str, tuple[str, str]]) -> dict[str, str]:
    """`train`, `dev`, `test` or `known` per song, from its (artist, language). `dev` and `test` hold out whole artists,
    chosen by hash in each language. Turkish has one big artist, so its songs are split by hash instead. `known` holds out
    some songs of the `KNOWN` artists, whose other songs train."""
    out = {}
    leads = {id: lead(artist) for id, (artist, _) in songs.items()}
    main = {}
    for id, (_, lang) in songs.items():
        main.setdefault(leads[id], []).append(lang)
    main = {a: max(set(l), key=l.count) for a, l in main.items()}
    for lang in set(main.values()):
        artists = sorted((a for a in main if main[a] == lang), key=_rank)
        size = {a: sum(x == a for x in leads.values()) for a in artists}
        total = sum(size.values())
        if lang == "tr":
            continue
        left = {"test": 0.1 * total, "dev": 0.05 * total}
        for a in artists:
            part = next((p for p in left if left[p] > 0 and size[a] <= 1.5 * left[p] + 2), "train")
            if part != "train":
                left[part] -= size[a]
            out |= {id: part for id in songs if leads[id] == a}
    for id, (_, lang) in songs.items():
        if id not in out:
            out[id] = {0: "test", 1: "test", 2: "dev"}.get(int(_rank(id)[:4], 16) % 10, "train") if lang == "tr" else "train"
    for artist, count in KNOWN.items():
        out |= {id: "known" for id in sorted((i for i in songs if leads[i] == artist), key=_rank)[:count]}
    return out


def audio(work: pathlib.Path, id: str, start: int = 0, end: int | None = None) -> np.ndarray:
    pcm = np.memmap(work / "audio" / f"{id}.pcm", np.int16, "r")
    return np.asarray(pcm[max(0, start):end], np.float32) / 32768
