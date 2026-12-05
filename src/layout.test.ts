import { describe, expect, it } from "vitest";
import { DEFAULT_LAYOUT, clampLayout, timelineHeight } from "./layout";

describe("layout", () => {
  it("grows the timeline around taller lanes instead of shrinking the waveform", () => {
    const tall = clampLayout({ ...DEFAULT_LAYOUT, waveHeight: 200, lanes: { main: 60, bg: 40, gap: 30 } }, 1200);
    expect(tall.waveHeight).toBe(200);
    expect(timelineHeight(tall.waveHeight, tall.lanes) - timelineHeight(200, DEFAULT_LAYOUT.lanes)).toBe(24 + 14 + 20);
  });

  it("keeps the waveform small enough to leave the lyrics pane usable", () => {
    const layout = clampLayout({ ...DEFAULT_LAYOUT, waveHeight: 5000 }, 900);
    expect(timelineHeight(layout.waveHeight, layout.lanes)).toBeLessThanOrEqual(900 - 320);
    expect(clampLayout({ ...DEFAULT_LAYOUT, waveHeight: 0 }, 900).waveHeight).toBe(40);
  });
});
