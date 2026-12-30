#!/usr/bin/env python3
"""Aligns every version of every song's lyrics with a CTC model and keeps the version the model hears best.

    align.py <work dir> <model dir> <out.jsonl>

Each output line is a song: its lines as {text, start, end, score, words: [[start, end], ...]}, in frames of 20 ms.
`score` is the mean log-probability per letter.
"""
import json, os, pathlib, sys, time
from concurrent.futures import ProcessPoolExecutor

import numba, numpy as np

from songs import HOP, audio, candidates, index, language, normalize

WINDOW, CONTEXT = 20 * 50, 2 * 50
SLACK = 75  # frames a line may start before its time or end after the next one's
OUTSIDE = 6.0  # what a frame outside that costs, in log-probability


@numba.njit(cache=True)
def viterbi(logp, labels, lo, hi):
    """Best path through `labels`, which has a blank at every even place. Letters outside `lo..hi` cost extra."""
    T, S = len(logp), len(labels)
    prev = np.full(S, -np.inf, np.float32)
    cur = prev.copy()
    back = np.zeros((T, S), np.uint8)
    for t in range(T):
        for s in range(max(0, S - 2 * (T - t) - 1), min(S, 2 * t + 2)):
            if t == 0:
                best, step = 0.0, 0
            else:
                best, step = prev[s], 0
                if s and prev[s - 1] > best:
                    best, step = prev[s - 1], 1
                if s > 1 and s % 2 and labels[s] != labels[s - 2] and prev[s - 2] > best:
                    best, step = prev[s - 2], 2
            cost = OUTSIDE if s % 2 and not lo[s] <= t < hi[s] else 0.0
            cur[s] = best + logp[t, labels[s]] - cost
            back[t, s] = step
        prev, cur = cur, prev
        cur[:] = -np.inf
    s = S - 1 if prev[S - 1] >= prev[S - 2] else S - 2
    path = np.empty(T, np.int32)
    for t in range(T - 1, -1, -1):
        path[t] = s
        s -= back[t, s]
    return path


def align(logp: np.ndarray, lines: list, vocab: dict[str, int], lang: str) -> dict | None:
    T = len(logp)
    kept = [(at, raw, normalize(raw, vocab, lang)) for at, raw in lines]
    starts = [round(at * 50) if at is not None else None for at, _, _ in kept]
    letters, owner, lo, hi = [], [], [], []
    for i, (at, _, text) in enumerate(kept):
        after = next((s for s in starts[i + 1:] if s is not None and s > (starts[i] or 0)), T)
        for w, word in enumerate(text.split()):
            for c in ("|" if letters else "") + word:
                letters.append(vocab[c])
                owner.append((i, w) if c != "|" else None)
                lo.append(0 if at is None else starts[i] - SLACK)
                hi.append(T if at is None else after + SLACK)
    if len(letters) < 20 or T < 1.3 * len(letters):
        return None
    spread = lambda x, fill: np.array([fill] + [v for x_ in x for v in (x_, fill)], np.int32)
    path = viterbi(logp, spread(letters, 0), spread(lo, 0), spread(hi, T))
    spans: dict = {}
    for t in np.flatnonzero(path % 2):
        k = path[t] // 2
        if owner[k]:
            first, _, seen = spans.setdefault(owner[k], (t, t, {}))
            seen[k] = max(seen.get(k, -99.0), float(logp[t, letters[k]]))
            spans[owner[k]] = (first, t + 1, seen)
    out = []
    for i, (at, raw, text) in enumerate(kept):
        words = [spans.get((i, w)) for w in range(len(text.split()))]
        if words and all(words):
            peaks = [p for w in words for p in w[2].values()]
            out.append({"raw": raw, "text": text, "at": starts[i], "start": int(words[0][0]), "end": int(words[-1][1]),
                        "score": round(sum(peaks) / len(peaks), 3), "words": [[int(a), int(b)] for a, b, _ in words]})
    n = sum(len(l["text"]) for l in out)
    return {"lines": out, "score": sum(l["score"] * len(l["text"]) for l in out) / n} if n else None


def best(id: str, song: dict, versions: dict, path: str, vocab: dict[str, int]) -> str:
    logp = np.load(path).astype(np.float32)
    os.remove(path)
    aligned = {}
    for source, lines in versions.items():
        lang = language(" ".join(w for _, w in lines))
        if found := align(logp, lines, vocab, lang):
            aligned[source] = found | {"lang": lang, "timed": lines[0][0] is not None}
    row = {"id": id, "artist": song["artist"], "title": song["title"], "isrc": song.get("isrc"), "frames": len(logp), "versions": aligned}
    return json.dumps(row, ensure_ascii=False)


def main():
    import torch
    from features import Features, load

    work, model_dir, out = pathlib.Path(sys.argv[1]), sys.argv[2], pathlib.Path(sys.argv[3])
    vocab = json.loads((pathlib.Path(model_dir) / "vocab.json").read_text())
    model, features = load(model_dir).eval(), Features()
    done = {json.loads(l)["id"] for l in out.open()} if out.exists() else set()
    todo = [(id, s) for id, s in index().items() if id not in done and (work / "audio" / f"{id}.pcm").exists()]
    print(len(todo), "songs to align", flush=True)
    scratch = work / "emissions"
    scratch.mkdir(exist_ok=True)
    began, jobs = time.time(), []
    with ProcessPoolExecutor(12) as pool, out.open("a") as sink:
        def drain(limit):
            while len(jobs) > limit:
                sink.write(jobs.pop(0).result() + "\n")
        for n, (id, song) in enumerate(todo, 1):
            if not (versions := candidates(id, song, work)):
                continue
            sound = torch.from_numpy(audio(work, id)).cuda()
            total = len(sound) // HOP
            pieces = []
            step = WINDOW - 2 * CONTEXT
            begins = range(0, total, step)
            with torch.inference_mode():
                for k in range(0, len(begins), 12):
                    group = [(max(0, b - CONTEXT), b) for b in begins[k:k + 12]]
                    x, mask = features([sound[a * HOP:(a + WINDOW) * HOP + 240] for a, _ in group])
                    with torch.autocast("cuda", torch.bfloat16):
                        y = model(input_features=x, attention_mask=mask).logits
                    y = y.float().log_softmax(-1).half()
                    for (a, b), row, m in zip(group, y, mask):
                        pieces.append(row[b - a:min(b - a + step, int(m.sum()))])
            path = str(scratch / f"{id}.npy")
            np.save(path, torch.cat(pieces).cpu().numpy())
            jobs.append(pool.submit(best, id, song, versions, path, vocab))
            drain(24)
            if n % 100 == 0:
                print(n, f"{time.time() - began:.0f} s", flush=True)
        drain(0)


if __name__ == "__main__":
    main()
