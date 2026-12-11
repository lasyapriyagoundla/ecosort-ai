/**
 * The browser must give the same answers as the Python server.
 * Expected values come from backend/ecosort/core (ml/tools/build_web_fixtures.py) on the 67 saved masks.
 */
import { describe, expect, it } from "vitest";
import cases from "./__fixtures__/pipeline_cases.json";
import { decide, MODEL_H, MODEL_W, summarize } from "./pipeline";

function decodeRle(rle: number[]): Uint8Array {
  const out = new Uint8Array(MODEL_W * MODEL_H);
  let o = 0;
  for (let i = 0; i < rle.length; i += 2) {
    out.fill(rle[i], o, o + rle[i + 1]);
    o += rle[i + 1];
  }
  return out;
}

describe("post-processing matches the Python server", () => {
  for (const c of cases) {
    it(c.id, () => {
      const r = summarize(decodeRle(c.rle), {
        p995: null, modelVersion: "test", mode: "test", originalSize: [MODEL_W, MODEL_H], aspectWarning: false, timings: {},
      });
      expect(r.non_organic_px).toBe(c.expected.non_organic_px);
      expect(r.pieces_total).toBe(c.expected.pieces_total);
      expect(r.decision).toBe(c.expected.decision);
      expect(r.shares_pct).toEqual(c.expected.shares_pct);
      expect(r.pieces.map((p) => ({ area_px: p.area_px, bbox: p.bbox, pick_point: p.pick_point, share_of_photo_pct: p.share_of_photo_pct })))
        .toEqual(c.expected.pieces);
    });
  }
});

describe("contamination rule", () => {
  it.each([[0, "clean"], [19, "clean"], [20, "needs_review"], [449, "needs_review"], [450, "contaminated"]] as const)(
    "%i px -> %s",
    (px, expected) => expect(decide(px)).toBe(expected),
  );
});
