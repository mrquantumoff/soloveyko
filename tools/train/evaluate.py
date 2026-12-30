#!/usr/bin/env python3
"""Scores a model on held-out songs: letters it gets wrong, and how far lines land from their times when it isn't told them.

    evaluate.py <work dir> <aligned.jsonl> <model dir> [dev|test|known]

`known` is scored by artist, the others by language.
"""
import collections, json, pathlib, statistics as st, sys
from concurrent.futures import ProcessPoolExecutor

import numpy as np, torch

from align import align
from dataset import clips, read
from features import Features, load
from songs import HOP, audio, lead


def distance(a: str, b: str) -> int:
    b_ = np.frombuffer(b.encode("utf-32-le"), np.uint32)
    row, steps = np.arange(len(b_) + 1), np.arange(len(b_) + 1)
    for c in a:
        new = np.minimum(row[1:] + 1, row[:-1] + (b_ != ord(c)))
        row = np.minimum.accumulate(np.concatenate([[row[0] + 1], new]) - steps) + steps
    return int(row[-1])


def spell(ids, letters: dict[int, str]) -> str:
    ids = [k for n, k in enumerate(ids) if k and (n == 0 or ids[n - 1] != k)]
    return " ".join("".join(letters[k] for k in ids if not letters[k].startswith("<")).replace("|", " ").split())


@torch.inference_mode()
def errors(model, songs: list[dict], work, vocab, features, limit=8) -> dict[str, tuple[int, int]]:
    """Wrong and total letters per language or `group`, over up to `limit` clips of each song."""
    letters = {v: k for k, v in vocab.items()}
    todo = []
    for s in songs:
        cut = clips(s, None)
        todo += [(s, c) for c in cut[:: max(1, -(-len(cut) // limit))]]
    todo.sort(key=lambda x: x[1].end - x[1].start)
    total = collections.defaultdict(lambda: [0, 0])
    for k in range(0, len(todo), 24):
        part = todo[k:k + 24]
        x, mask = features([torch.from_numpy(audio(work, s["id"], a * HOP, b * HOP)).cuda() for s, (a, b, *_) in part])
        with torch.autocast("cuda", torch.bfloat16):
            y = model(input_features=x, attention_mask=mask).logits.argmax(-1).cpu().tolist()
        for (s, (_, _, text, _)), ids, n in zip(part, y, mask.sum(1).tolist()):
            t = total[s.get("group", s["lang"])]
            t[0] += distance(spell(ids[:n], letters), text)
            t[1] += len(text)
    return {k: tuple(v) for k, v in total.items()}


def _place(logp, song, vocab):
    lines = [l for l in song["lines"] if l["at"] is not None]
    got = align(logp.astype(np.float32), [(None, l["raw"]) for l in lines], vocab, song["lang"])
    if not got or len(got["lines"]) != len(lines):
        return None
    return [(g["start"] - l["at"]) / 50 for g, l in zip(got["lines"], lines)]


@torch.inference_mode()
def places(model, songs: list[dict], work, vocab, features) -> dict[str, list[list[float]]]:
    """How many seconds after its time each line starts, per song and language or `group`, aligned without the times."""
    out, jobs = collections.defaultdict(list), []
    with ProcessPoolExecutor(12) as pool:
        for s in songs:
            sound = torch.from_numpy(audio(work, s["id"])).cuda()
            total, pieces = len(sound) // HOP, []
            begins = [(max(0, b - 100), b) for b in range(0, total, 1300) if len(sound) - max(0, b - 100) * HOP >= 400]
            for k in range(0, len(begins), 8):
                x, mask = features([sound[a * HOP:(a + 1500) * HOP + 240] for a, _ in begins[k:k + 8]])
                with torch.autocast("cuda", torch.bfloat16):
                    y = model(input_features=x, attention_mask=mask).logits
                y = y.float().log_softmax(-1).half()
                pieces += [row[b - a:min(b - a + 1300, int(m.sum()))] for (a, b), row, m in zip(begins[k:k + 8], y, mask)]
            jobs.append((s.get("group", s["lang"]), pool.submit(_place, torch.cat(pieces).cpu().numpy(), s, vocab)))
        for lang, job in jobs:
            if (r := job.result()) is not None:
                out[lang].append(r)
    return out


def main():
    work, model_dir, part = pathlib.Path(sys.argv[1]), sys.argv[3], (sys.argv[4:] or ["test"])[0]
    songs = [s for s in read(pathlib.Path(sys.argv[2])).values() if s["split"] == part and s["ok"]]
    if part == "known":
        songs = [s | {"group": lead(s["artist"])} for s in songs]
    vocab = json.loads((pathlib.Path(model_dir) / "vocab.json").read_text())
    model, features = load(model_dir).eval(), Features()
    wrong = errors(model, songs, work, vocab, features)
    placed = places(model, [s for s in songs if s["timed"]], work, vocab, features)
    report = {}
    for lang in [*sorted(wrong), "all"]:
        w = [wrong[lang]] if lang != "all" else [*wrong.values()]
        p = placed.get(lang, []) if lang != "all" else [x for v in placed.values() for x in v]
        report[lang] = {"songs": len(p), "cer": round(100 * sum(a for a, _ in w) / sum(b for _, b in w), 1)}
        if p:
            middle = st.median(d for s in p for d in s)
            share = lambda limit: round(100 * st.mean(st.mean(abs(d - middle) <= limit for d in s) for s in p), 1)
            report[lang] |= {"late_ms": round(1000 * middle), "within_0.15s": share(0.15), "within_0.3s": share(0.3), "within_1s": share(1.0),
                             "songs_lost": sum(st.mean(abs(d - middle) > 1 for d in s) > 0.2 for s in p)}
        print(lang, json.dumps(report[lang]), flush=True)
    (pathlib.Path(model_dir) / f"score-{part}.json" if work in pathlib.Path(model_dir).parents else work / f"base-score-{part}.json").write_text(json.dumps(report))


if __name__ == "__main__":
    main()
