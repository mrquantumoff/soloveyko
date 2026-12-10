import { describe, expect, it } from "vitest";
import { DEFAULT_LANES, DEFAULT_LAYOUT, LANE_RANGE, clampLayout, dragLane, laneHandleAt, laneHandles, timelineHeight, type LaneEdge, type Lanes } from "./layout";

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

describe("lane handles", () => {
  // The timeline hangs from the bottom of the window, so screen positions are measured up from the canvas bottom.
  const fromBottom = (lanes: Lanes) => {
    const height = timelineHeight(DEFAULT_LAYOUT.waveHeight, lanes);
    return Object.fromEntries(laneHandles(height, lanes).map(([edge, y]) => [edge, height - y])) as Record<LaneEdge, number>;
  };
  const edges: LaneEdge[] = ["main", "gap", "bg"];

  it.each(edges)("moves the %s handle with the pointer and leaves the handles below it in place", (edge) => {
    for (const dy of [-12, 7]) {
      const before = fromBottom(DEFAULT_LANES);
      const after = fromBottom(dragLane(DEFAULT_LANES, edge, DEFAULT_LANES[edge], dy));
      expect(after[edge]).toBe(before[edge] - dy);
      for (const below of edges.slice(edges.indexOf(edge) + 1)) expect(after[below]).toBe(before[below]);
    }
  });

  it("stops at the lane's size limits", () => {
    expect(dragLane(DEFAULT_LANES, "gap", DEFAULT_LANES.gap, 500).gap).toBe(LANE_RANGE.gap[0]);
    expect(dragLane(DEFAULT_LANES, "main", DEFAULT_LANES.main, -500).main).toBe(LANE_RANGE.main[1]);
  });

  it("finds the handle under the pointer, even where two handles meet", () => {
    const lanes = { ...DEFAULT_LANES, gap: 0 };
    const height = timelineHeight(DEFAULT_LAYOUT.waveHeight, lanes);
    const [, gapY] = laneHandles(height, lanes).find(([e]) => e === "gap")!;
    const [, bgY] = laneHandles(height, lanes).find(([e]) => e === "bg")!;
    expect(gapY).toBe(bgY);
    expect(laneHandleAt(gapY - 1, height, lanes)).toBe("gap");
    expect(laneHandleAt(bgY + 1, height, lanes)).toBe("bg");
    expect(laneHandleAt(bgY + 20, height, lanes)).toBeNull();
  });
});
