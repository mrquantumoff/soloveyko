import { convertFileSrc } from "@tauri-apps/api/core";
import type { SpectrogramInfo } from "./api";
import { call } from "./backend";
import type { Seconds } from "./lyrics/model";

/** The spectrogram pre-rendered into canvas tiles, `TILE` frames wide and one pixel per band tall. */
export interface SpectrogramImage {
  info: SpectrogramInfo;
  frames: number;
  tiles: HTMLCanvasElement[];
}

const TILE = 2048;

/** Navy through teal to white, like the spectrogram views audio editors use. */
const STOPS: [number, [number, number, number]][] = [
  [0, [6, 7, 28]],
  [0.35, [24, 38, 108]],
  [0.6, [28, 150, 180]],
  [0.82, [150, 236, 220]],
  [1, [255, 255, 255]],
];

const COLORS: Uint8ClampedArray = (() => {
  const out = new Uint8ClampedArray(256 * 4);
  for (let i = 0; i < 256; i++) {
    // A gamma keeps the mix's noise floor dark so voices stand out.
    const v = (i / 255) ** 1.8;
    const k = STOPS.findIndex(([at]) => at >= v);
    const [a, ca] = STOPS[Math.max(0, k - 1)]!;
    const [b, cb] = STOPS[k]!;
    const f = b === a ? 0 : (v - a) / (b - a);
    for (let c = 0; c < 3; c++) out[i * 4 + c] = ca[c]! + (cb[c]! - ca[c]!) * f;
    out[i * 4 + 3] = 255;
  }
  return out;
})();

export async function loadSpectrogram(audioPath: string): Promise<SpectrogramImage> {
  const info = await call("load_spectrogram", { path: audioPath });
  const response = await fetch(convertFileSrc(info.dataPath));
  if (!response.ok) throw new Error(`Could not read the spectrogram (${response.status})`);
  const data = new Uint8Array(await response.arrayBuffer());
  const frames = Math.floor(data.length / info.bins);
  const tiles: HTMLCanvasElement[] = [];
  for (let start = 0; start < frames; start += TILE) {
    const width = Math.min(TILE, frames - start);
    const canvas = document.createElement("canvas");
    canvas.width = width;
    canvas.height = info.bins;
    const image = new ImageData(width, info.bins);
    for (let f = 0; f < width; f++) {
      const row = (start + f) * info.bins;
      for (let b = 0; b < info.bins; b++) {
        const v = data[row + b]!;
        const at = ((info.bins - 1 - b) * width + f) * 4;
        image.data.set(COLORS.subarray(v * 4, v * 4 + 4), at);
      }
    }
    canvas.getContext("2d")!.putImageData(image, 0, 0);
    tiles.push(canvas);
  }
  return { info, frames, tiles };
}

/** Draws the part between `t0` and `t1` into the band from `top` to `top + height`. */
export function drawSpectrogram(
  ctx: CanvasRenderingContext2D,
  image: SpectrogramImage,
  t0: Seconds,
  t1: Seconds,
  x: (t: Seconds) => number,
  top: number,
  height: number,
): void {
  const fps = image.info.framesPerSecond;
  const first = Math.max(0, Math.floor(t0 * fps));
  const last = Math.min(image.frames, Math.ceil(t1 * fps) + 1);
  ctx.imageSmoothingEnabled = true;
  for (let tile = Math.floor(first / TILE); tile * TILE < last; tile++) {
    const canvas = image.tiles[tile];
    if (!canvas) break;
    const from = Math.max(first, tile * TILE);
    const to = Math.min(last, tile * TILE + canvas.width);
    const dx = x(from / fps);
    ctx.drawImage(canvas, from - tile * TILE, 0, to - from, canvas.height, dx, top, x(to / fps) - dx, height);
  }
}
