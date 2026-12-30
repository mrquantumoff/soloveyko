#!/usr/bin/env python3
"""Fine-tunes a w2v-BERT CTC model on clips of aligned songs.

    train.py <work dir> <aligned.jsonl> <model dir> <out dir> [--epochs 5] [--lr 2e-5] [--share 1.0]

Scores the dev songs as it goes and keeps the best weights in <out dir>. Create the file <out dir>/pause to make it save
and stop, and run it again to go on from there.
"""
import argparse, itertools, json, math, os, pathlib, random, shutil, subprocess, time
from concurrent.futures import ThreadPoolExecutor
from typing import NamedTuple

import numpy as np, torch

from dataset import Cut, clips, read
from evaluate import errors
from features import Features, load
from songs import HOP, audio

BATCH_FRAMES = 14_000  # 280 s of audio in one step


class Clip(NamedTuple):
    song: str
    cut: Cut
    speed: float

    @property
    def frames(self) -> int:
        return round((self.cut.end - self.cut.start) / self.speed)


def played(song: str, cut: Cut, speeds: float, rng: random.Random) -> Clip:
    """The clip at a random speed up to `speeds` from normal, or at normal speed if the text wouldn't fit its frames."""
    speed = 1.0 if rng.random() < 0.4 else rng.uniform(1 - speeds, 1 + speeds)
    needed = len(cut.text) + sum(a == b for a, b in itertools.pairwise(cut.text))
    clip = Clip(song, cut, speed)
    return clip if clip.frames > needed + 5 else clip._replace(speed=1.0)


def sound(work: pathlib.Path, clip: Clip) -> torch.Tensor:
    samples = audio(work, clip.song, clip.cut.start * HOP, clip.cut.end * HOP)
    if clip.speed != 1.0:
        command = ["ffmpeg", "-v", "error", "-f", "f32le", "-ar", "16000", "-ac", "1", "-i", "-", "-af", f"atempo={clip.speed:.4f}", "-f", "f32le", "-"]
        samples = np.frombuffer(subprocess.run(command, input=samples.tobytes(), capture_output=True, check=True).stdout, np.float32).copy()
    return torch.from_numpy(samples)


def batches(songs: list[dict], epoch: int, speeds: float) -> list[list[Clip]]:
    rng, tempo = random.Random(epoch), random.Random(f"speed {epoch}")
    pool = [played(s["id"], c, speeds, tempo) for s in songs for c in clips(s, rng)]
    pool.sort(key=lambda c: c.frames + rng.uniform(-50, 50))
    out, batch, longest = [], [], 0
    for c in pool:
        longest = max(longest, c.frames)
        if batch and longest * (len(batch) + 1) > BATCH_FRAMES:
            out.append(batch)
            batch, longest = [], c.frames
        batch.append(c)
    out.append(batch)
    rng.shuffle(out)
    return out


def mask_features(x: torch.Tensor, lengths: list[int]):
    """SpecAugment. Bands are hidden in both of a frame's 80-bin halves."""
    for row, n in zip(x, lengths):
        for _ in range(2):
            width = random.randint(0, 12)
            low = random.randint(0, 80 - width)
            row[:n, low:low + width] = 0
            row[:n, 80 + low:80 + low + width] = 0
        for _ in range(max(1, n // 250)):
            width = random.randint(0, 20)
            at = random.randint(0, max(0, n - width))
            row[at:at + width] = 0


def lateness(logp: torch.Tensor, batch: list[Clip], targets: list[torch.Tensor], lengths: list[int]) -> torch.Tensor:
    """How unlikely the model finds well-timed words to begin on time, or a frame early. CTC alone doesn't care when a
    letter is marked, and lets it slip later. `logp` is (frames, clips, letters)."""
    # Changing the speed moves words by a frame or so, so those clips can't say when a word begins.
    at = [(f - c.cut.start, k, int(targets[k][place])) for k, c in enumerate(batch) if c.speed == 1.0 for f, place in c.cut.onsets]
    at = [(t, k, letter) for t, k, letter in at if 1 <= t < lengths[k]]
    if not at:
        return logp.sum() * 0
    t, k, letter = torch.tensor(at, device=logp.device).T
    return -torch.stack([logp[t, k, letter], logp[t - 1, k, letter]]).logsumexp(0).clamp(max=0).clamp(min=-8).mean()


def main():
    os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")
    p = argparse.ArgumentParser()
    for name in ("work", "aligned", "model", "out"):
        p.add_argument(name, type=pathlib.Path)
    p.add_argument("--epochs", type=float, default=5)
    p.add_argument("--lr", type=float, default=2e-5)
    p.add_argument("--share", type=float, default=1.0, help="how much of the training songs to use")
    p.add_argument("--speeds", type=float, default=0.1, help="play clips up to this much slower or faster, at the same pitch")
    p.add_argument("--anchor", type=float, default=0.3, help="weight of keeping words where the first model heard them")
    p.add_argument("--check", type=int, default=400, help="steps between dev scores")
    p.add_argument("--late", type=int, default=None, help="ctc_frames_late to write into saved config.json")
    args = p.parse_args()
    import bitsandbytes as bnb

    torch.cuda.set_per_process_memory_fraction(0.65)  # leaves room for the desktop
    args.out.mkdir(parents=True, exist_ok=True)
    songs = [s for s in read(args.aligned).values() if s["ok"]]
    train = [s for s in songs if s["split"] == "train"]
    train = random.Random(0).sample(train, round(args.share * len(train)))
    dev = [s for s in songs if s["split"] == "dev"]
    vocab = json.loads((args.model / "vocab.json").read_text())
    plan = [(e, i, b) for e in range(math.ceil(args.epochs)) for i, b in enumerate(batches(train, e, args.speeds))]
    plan = plan[: round(len(plan) * args.epochs / math.ceil(args.epochs))]
    model, features = load(str(args.model)), Features()
    base_cfg = json.loads((args.model / "config.json").read_text())
    late_frames = args.late if args.late is not None else base_cfg.get("ctc_frames_late")
    if late_frames is not None:
        model.config.ctc_frames_late = late_frames
    model.gradient_checkpointing_enable()
    model.config.layerdrop = 0.0
    decay = [q for q in model.parameters() if q.ndim > 1]
    flat = [q for q in model.parameters() if q.ndim <= 1]
    optimizer = bnb.optim.AdamW8bit([{"params": decay, "weight_decay": 0.01}, {"params": flat, "weight_decay": 0.0}], lr=args.lr, betas=(0.9, 0.98))
    warm = min(300, len(plan) // 10)
    schedule = torch.optim.lr_scheduler.LambdaLR(optimizer, lambda n: min((n + 1) / warm, 0.05 + 0.95 * 0.5 * (1 + math.cos(math.pi * n / len(plan)))))
    log = (args.out / "log.jsonl").open("a")
    state, first, lowest = args.out / "state.pt", 0, math.inf

    def note(**row):
        log.write(json.dumps(row) + "\n")
        log.flush()
        print(row, flush=True)

    def check(step: int):
        nonlocal lowest
        model.eval()
        got = errors(model, dev, args.work, vocab, features, limit=4)
        model.train()
        rate = {k: round(100 * a / b, 2) for k, (a, b) in got.items()}
        every = round(100 * sum(a for a, _ in got.values()) / sum(b for _, b in got.values()), 2)
        note(step=step, dev=every, **rate)
        if step and every < lowest:
            model.save_pretrained(args.out)
            for name in ("vocab.json",):
                shutil.copy(args.model / name, args.out / name)
        lowest = min(lowest, every)

    def save(step: int):
        part = state.with_suffix(".part")
        torch.save({"model": model.state_dict(), "optimizer": optimizer.state_dict(), "schedule": schedule.state_dict(), "step": step, "lowest": lowest, "steps": len(plan)}, part)
        os.replace(part, state)

    pause = args.out / "pause"
    if state.exists():
        saved = torch.load(state, map_location="cpu", weights_only=False)
        if saved.get("steps") is not None and saved["steps"] != len(plan):
            raise RuntimeError(f"saved state expects {saved['steps']} steps, but current plan has {len(plan)}; refusing to resume on a mismatched split")
        model.load_state_dict(saved["model"])
        optimizer.load_state_dict(saved["optimizer"])
        schedule.load_state_dict(saved["schedule"])
        first, lowest = saved["step"], saved["lowest"]
        del saved
        note(resumed=first)
    else:
        note(songs=len(train), dev_songs=len(dev), steps=len(plan), hours=round(sum(c.cut.end - c.cut.start for e, _, x in plan if e == 0 for c in x) / 180000, 1), lr=args.lr, speeds=args.speeds, anchor=args.anchor)
        check(0)
    model.train()

    def fetch(batch):
        return [sound(args.work, c) for c in batch]

    losses, bad, began = [], 0, time.time()
    with ThreadPoolExecutor(8) as pool:
        ahead = [pool.submit(fetch, b) for _, _, b in plan[first:first + 8]]
        for step in range(first, len(plan)):
            batch = plan[step][2]
            sounds = ahead.pop(0).result()
            if step + 8 < len(plan):
                ahead.append(pool.submit(fetch, plan[step + 8][2]))
            x, mask = features([s.cuda(non_blocking=True) for s in sounds])
            lengths = mask.sum(1).tolist()
            mask_features(x, lengths)
            targets = [torch.tensor([vocab["|" if c == " " else c] for c in t]) for t in (c.cut.text for c in batch)]
            try:
                with torch.autocast("cuda", torch.bfloat16):
                    hidden = model.wav2vec2_bert(input_features=x, attention_mask=mask)[0]
                logp = model.lm_head(model.dropout(hidden).float()).log_softmax(-1).transpose(0, 1)
                sizes = torch.tensor([len(t) for t in targets])
                loss = torch.nn.functional.ctc_loss(logp, torch.cat(targets).cuda(), torch.tensor(lengths), sizes, blank=0, reduction="sum", zero_infinity=True) / sizes.sum()
                late = lateness(logp, batch, targets, lengths)
                (loss + args.anchor * late).backward()
                norm = torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0).item()
                losses.append((loss.item(), late.item()))
            except torch.OutOfMemoryError:
                # Another program took the memory. Do without this batch rather than stop.
                hidden = logp = loss = None
                norm = math.nan
                torch.cuda.empty_cache()
            if math.isfinite(norm):
                optimizer.step()
            else:
                bad += 1
            optimizer.zero_grad(set_to_none=True)
            schedule.step()
            if (step + 1) % 50 == 0 and losses:
                note(step=step + 1, loss=round(sum(a for a, _ in losses) / len(losses), 4), late=round(sum(b for _, b in losses) / len(losses), 4), bad=bad, secs=round((time.time() - began) / (step + 1 - first), 2), gib=round(torch.cuda.max_memory_allocated() / 2**30, 1))
                losses.clear()
            if (step + 1) % args.check == 0 or step + 1 == len(plan):
                check(step + 1)
                save(step + 1)
            if pause.exists():
                save(step + 1)
                pause.unlink()
                note(paused=step + 1)
                for job in ahead:
                    job.cancel()
                return
    note(done=True, lowest=lowest)


if __name__ == "__main__":
    main()
