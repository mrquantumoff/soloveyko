"""The library as training data: which lyrics each song has, how their text is written, and who is held out."""
import functools, hashlib, json, os, pathlib, re, unicodedata

import numpy as np

HOP = 320  # samples per frame at 16 kHz
LIBRARY = pathlib.Path(os.environ.get("LIBRARY", pathlib.Path.home() / ".config/cider-lossless"))
STAMP = re.compile(r"\[(\d+):(\d+(?:\.\d+)?)\]")
GERMAN = {"und", "ich", "nicht", "das", "ist", "der", "die", "ein", "eine", "mit", "auf", "für", "mich", "dich", "bin", "wir", "sind", "aber", "auch", "wenn", "doch", "noch", "nur", "schon", "mein", "dein"}
KNOWN = json.loads(os.environ.get("KNOWN", "{}"))  # {"artist": how many of their songs to hold out}
TURKISH = {"bir", "ve", "ben", "bu", "için", "gibi", "değil", "yok", "sen", "ama", "var", "beni", "bana", "çok", "her", "bi", "ne", "olan", "ile", "kadar", "daha", "sana", "seni", "artık", "hiç"}
FEATURE = re.compile(r"(?:feat\.?|ft\.?|with)\s+([^)\]]+)", re.I)


def index() -> dict[str, dict]:
    return json.loads((LIBRARY / "downloads-index.json").read_text())


def language(text: str) -> str:
    text = unicodedata.normalize("NFC", text)
    low = text.lower()
    alpha = sum(c.isalpha() for c in low)
    if alpha and sum("\u0400" <= c < "\u0530" for c in low) > 0.3 * alpha:
        return "uk" if sum(c in "іїєґ" for c in low) > sum(c in "ыэъё" for c in low) else "ru"
    tr_words = set(re.findall(r"[^\W\d_]+", text.replace("İ", "i").replace("I", "ı").lower()))
    de_words = set(re.findall(r"[^\W\d_]+", low))
    tr_chars = sum(c in "ğışĞİŞ" for c in text)
    tr_hits, de_hits = len(tr_words & TURKISH), len(de_words & GERMAN)
    is_tr = tr_chars >= 3 or (tr_chars >= 1 and tr_hits >= 3) or tr_hits >= 5
    is_de = ("ß" in text and de_hits >= 3) or de_hits >= 5
    if is_tr and is_de:
        return "tr" if tr_hits + tr_chars // 5 >= de_hits else "de"
    if is_de:
        return "de"
    return "tr" if is_tr else "en"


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
    return re.split(r",| & ", artist)[0].strip()


def artists(artist: str, title: str = "") -> set[str]:
    """Every credited and featured artist name, case-folded, so features don't leak across splits."""
    names = [p.strip() for p in re.split(r",| & ", artist)]
    for match in FEATURE.finditer(title):
        names += [p.strip() for p in re.split(r",| & ", match[1])]
    return {n.casefold() for n in names if n}


@functools.cache
def _rank(artist: str) -> str:
    return hashlib.sha256(f"soloveyko {artist}".encode()).hexdigest()


def split(songs: dict[str, tuple[str, str]]) -> dict[str, str]:
    """`train`, `dev`, `test` or `known` per song, from its (artist, language). `dev` and `test` hold out whole artists,
    chosen by hash in each language. Turkish has one big artist, so its songs are split by hash instead. `known` holds out
    some songs of the `KNOWN` artists, whose other songs train."""
    out = {}
    leads = {id: lead(artist).casefold() for id, (artist, _) in songs.items()}
    main = {}
    for id, (_, lang) in songs.items():
        main.setdefault(leads[id], []).append(lang)
    main = {a: max(sorted(set(l)), key=l.count) for a, l in main.items()}
    known_keys = {a.casefold() for a in KNOWN}
    for lang in sorted(set(main.values())):
        by_lang = sorted((a for a in main if main[a] == lang), key=_rank)
        size = {a: sum(x == a for x in leads.values()) for a in by_lang}
        total = sum(size.values())
        if lang == "tr":
            continue
        left = {"test": 0.1 * total, "dev": 0.05 * total}
        for a in by_lang:
            part = "train" if a in known_keys else next((p for p in left if left[p] > 0 and size[a] <= 1.5 * left[p] + 2), "train")
            if part != "train":
                left[part] -= size[a]
            out |= {id: part for id in songs if leads[id] == a}
    for id, (_, lang) in songs.items():
        if id not in out:
            out[id] = {0: "test", 1: "test", 2: "dev"}.get(int(_rank(id)[:4], 16) % 10, "train") if lang == "tr" else "train"
    for artist, count in KNOWN.items():
        key = artist.casefold()
        out |= {id: "known" for id in sorted((i for i in songs if leads[i] == key), key=_rank)[:count]}
    return out


def audio(work: pathlib.Path, id: str, start: int = 0, end: int | None = None) -> np.ndarray:
    pcm = np.memmap(work / "audio" / f"{id}.pcm", np.int16, "r")
    return np.asarray(pcm[max(0, start):end], np.float32) / 32768
