#!/usr/bin/env python3
"""Fits the network that moves word starts (crates/core/src/nudge.rs) on the human word times of JamendoLyrics.

    nudge.py <jamendo dir> <reported dir> <seen dir>...

<jamendo dir> is what tools/eval/fetch_jamendo.py made, with songs beyond the ones the README reports on, and <reported dir>
holds those: they are left out of training and scored. Each <seen dir> has a <song>.f32 for all or some songs, written by one
aligner with one separator:

    NUDGE=<seen dir>/<song>.f32 target/release/eval <aligner> <separator> word <song>.mp3 lyrics/<song>.lrc

Writes crates/core/assets/nudge.f32. People differ in how late they time a song, so every song's usual offset is taken out.
"""
import json, pathlib, sys
import numpy as np, torch
from torch import nn

INNER, UNIT, REACH = 64, 0.1, 0.12  # as in nudge.rs
OUT = pathlib.Path(__file__).resolve().parents[2] / "crates/core/assets/nudge.f32"


def read(seen: pathlib.Path, truth: pathlib.Path):
    """One song's inputs, and how far each start is behind the person's."""
    starts = np.array(json.loads(truth.read_text())["starts"])
    rows = np.fromfile(seen, np.float32).reshape(-1, 372)
    return rows[:, 2:], rows[:, 1].astype(np.float64) - starts[rows[:, 0].astype(int)]


def fit(songs, epochs=25, batch=512):
    torch.manual_seed(0)
    x = np.concatenate([x for x, _ in songs])
    y = np.concatenate([np.median(late) - late for _, late in songs])
    usual, spread = x.mean(0), x.std(0) + 1e-3
    near = np.abs(y) < 0.2  # The rest are words put somewhere else altogether.
    x, y = torch.tensor((x[near] - usual) / spread), torch.tensor(y[near] / UNIT, dtype=torch.float32)
    net = nn.Sequential(nn.Dropout(0.1), nn.Linear(x.shape[1], INNER), nn.ReLU(), nn.Dropout(0.3), nn.Linear(INNER, INNER), nn.ReLU(), nn.Dropout(0.3), nn.Linear(INNER, 1))
    steps = epochs * (len(x) // batch + 1)
    optimizer = torch.optim.AdamW(net.parameters(), 1e-3, weight_decay=0.05)
    schedule = torch.optim.lr_scheduler.OneCycleLR(optimizer, 3e-3, total_steps=steps)
    for _ in range(epochs):
        for some in torch.randperm(len(x)).split(batch):
            loss = nn.functional.smooth_l1_loss(net(x[some])[:, 0], y[some], beta=0.1)
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            schedule.step()
    return usual, spread, net.eval()


def moved(model, x):
    usual, spread, net = model
    with torch.no_grad():
        return np.clip(net(torch.tensor((x - usual) / spread))[:, 0].double().numpy() * UNIT, -REACH, REACH)


def within(errors):
    """Percent of starts within 50 and 100 ms, as they are and without each song's usual offset."""
    return np.round([100 * np.mean([np.mean(abs(e - c * np.median(e)) <= s) for e in errors]) for c in (0, 1) for s in (0.05, 0.1)], 1)


if __name__ == "__main__":
    jamendo, reported, *dirs = map(pathlib.Path, sys.argv[1:])
    held_out = {p.stem for p in (reported / "truth").glob("*.json")}
    seen = {(d, p.stem): read(d / f"{p.stem}.f32", p) for d in dirs for p in sorted((jamendo / "truth").glob("*.json")) if (d / f"{p.stem}.f32").exists()}
    model = fit([song for (_, name), song in seen.items() if name not in held_out])
    for d in dirs:
        songs = [song for (of, name), song in seen.items() if of == d and name in held_out]
        print(d, "within 50/100 ms, and without offsets:", within([late for _, late in songs]), "->", within([late + moved(model, x) for x, late in songs]))
    usual, spread, net = model
    layers = [p.detach().numpy().ravel() for p in net.parameters()]
    np.concatenate([usual, spread, *layers]).astype("<f4").tofile(OUT)
