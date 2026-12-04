import { useSyncExternalStore } from "react";
import type { Seconds } from "./lyrics/model";

const VOLUME_KEY = "soloveyko.volume";

function storedVolume(): number {
  try {
    const v = Number(localStorage.getItem(VOLUME_KEY) ?? 1);
    return Number.isFinite(v) ? Math.min(1, Math.max(0, v)) : 1;
  } catch {
    return 1;
  }
}

/** Wraps the `<audio>` element and publishes its time every animation frame while playing. */
export class Player {
  readonly audio = new Audio();
  private listeners = new Set<() => void>();
  private frame = 0;
  time: Seconds = 0;
  playing = false;

  constructor() {
    this.audio.preload = "auto";
    this.audio.addEventListener("play", () => {
      this.playing = true;
      this.tick();
    });
    for (const event of ["pause", "ended", "emptied"]) {
      this.audio.addEventListener(event, () => {
        this.playing = false;
        cancelAnimationFrame(this.frame);
        this.publish();
      });
    }
    this.audio.addEventListener("seeked", () => this.publish());
    this.audio.addEventListener("ratechange", () => this.publish());
    this.audio.volume = this.volume;
    this.audio.preservesPitch = true;
  }

  private tick = () => {
    this.publish();
    if (this.playing) this.frame = requestAnimationFrame(this.tick);
  };

  private publish() {
    this.time = this.audio.currentTime;
    for (const fn of this.listeners) fn();
  }

  subscribe = (fn: () => void): (() => void) => {
    this.listeners.add(fn);
    return () => this.listeners.delete(fn);
  };

  load(src: string | null) {
    this.audio.pause();
    if (src === null) this.audio.removeAttribute("src");
    else this.audio.src = src;
    this.audio.load();
    this.time = 0;
    this.publish();
  }

  get duration(): Seconds {
    return Number.isFinite(this.audio.duration) ? this.audio.duration : 0;
  }

  get ready(): boolean {
    return Boolean(this.audio.currentSrc);
  }

  play = () => {
    if (this.ready) void this.audio.play().catch(() => {});
  };

  pause = () => this.audio.pause();

  toggle = () => (this.playing ? this.pause() : this.play());

  get rate(): number {
    return this.audio.playbackRate;
  }

  /** Loading a new file resets `playbackRate` to the default, so both are set. */
  setRate = (rate: number) => {
    this.audio.defaultPlaybackRate = rate;
    this.audio.playbackRate = rate;
  };

  /** Kept here rather than read back from the element, which can report the old value until the media pipeline applies it. */
  volume = storedVolume();

  setVolume = (volume: number) => {
    this.volume = Math.min(1, Math.max(0, volume));
    this.audio.volume = this.volume;
    this.publish();
    try {
      localStorage.setItem(VOLUME_KEY, String(this.volume));
    } catch {
      // Without storage the volume lasts for this session.
    }
  };

  seek = (t: Seconds) => {
    if (!this.ready) return;
    this.audio.currentTime = Math.max(0, Math.min(t, this.duration || t));
    this.publish();
  };
}

export const usePlayerTime = (player: Player): Seconds => useSyncExternalStore(player.subscribe, () => player.time);

export const usePlaying = (player: Player): boolean => useSyncExternalStore(player.subscribe, () => player.playing);

export const usePlaybackRate = (player: Player): number => useSyncExternalStore(player.subscribe, () => player.rate);

export const useVolume = (player: Player): number => useSyncExternalStore(player.subscribe, () => player.volume);
