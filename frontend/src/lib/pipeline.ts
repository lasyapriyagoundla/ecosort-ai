/**
 * The same post-processing as backend/ecosort/core (postprocess.py + decision.py), in TypeScript,
 * so the browser-only site gives the same answers as the server. Parity is tested against the
 * Python output in pipeline.test.ts.
 */
import type { CheckResult, Decision, Piece, Rule } from "./types";

export const MODEL_W = 1152;
export const MODEL_H = 648;
export const BACKGROUND = 0;
export const ORGANIC = 1;
export const NON_ORGANIC = 2;
export const MIN_PIECE_PX = 20;
export const MAX_PIECES_REPORTED = 50;
export const RULE: Rule = { version: "rule-v2-oof-tuned", clean_below_px: 20, flag_at_px: 450 };

const round = (x: number, d: number) => {
  const f = 10 ** d;
  return Math.round(x * f) / f;
};

export function classShares(mask: Uint8Array) {
  const counts = [0, 0, 0];
  for (let i = 0; i < mask.length; i++) counts[mask[i]]++;
  const t = mask.length;
  return {
    background: round((100 * counts[0]) / t, 3),
    organic: round((100 * counts[1]) / t, 3),
    non_organic: round((100 * counts[2]) / t, 3),
  };
}

/** 8-connected labelling of non-organic pixels (like scipy.ndimage.label with a 3 x 3 structure). */
export function labelNonOrganic(mask: Uint8Array, w: number, h: number): { labels: Int32Array; count: number } {
  const labels = new Int32Array(w * h);
  const stack = new Int32Array(w * h);
  let count = 0;
  for (let start = 0; start < w * h; start++) {
    if (mask[start] !== NON_ORGANIC || labels[start] !== 0) continue;
    count++;
    let top = 0;
    stack[top++] = start;
    labels[start] = count;
    while (top > 0) {
      const p = stack[--top];
      const py = (p / w) | 0;
      const px = p - py * w;
      for (let dy = -1; dy <= 1; dy++) {
        const ny = py + dy;
        if (ny < 0 || ny >= h) continue;
        for (let dx = -1; dx <= 1; dx++) {
          const nx = px + dx;
          if ((dx === 0 && dy === 0) || nx < 0 || nx >= w) continue;
          const q = ny * w + nx;
          if (mask[q] === NON_ORGANIC && labels[q] === 0) {
            labels[q] = count;
            stack[top++] = q;
          }
        }
      }
    }
  }
  return { labels, count };
}

/** Exact squared Euclidean distance to the nearest 0 (Felzenszwalb & Huttenlocher), on a w x h grid. */
export function squaredEdt(inside: Uint8Array, w: number, h: number): Float64Array {
  const INF = 1e20;
  const f = new Float64Array(Math.max(w, h));
  const d = new Float64Array(Math.max(w, h));
  const v = new Int32Array(Math.max(w, h));
  const z = new Float64Array(Math.max(w, h) + 1);
  const out = new Float64Array(w * h);
  for (let i = 0; i < w * h; i++) out[i] = inside[i] ? INF : 0;
  const pass1d = (n: number) => {
    let k = 0;
    v[0] = 0;
    z[0] = -INF;
    z[1] = INF;
    for (let q = 1; q < n; q++) {
      let s = (f[q] + q * q - (f[v[k]] + v[k] * v[k])) / (2 * q - 2 * v[k]);
      while (s <= z[k]) {
        k--;
        s = (f[q] + q * q - (f[v[k]] + v[k] * v[k])) / (2 * q - 2 * v[k]);
      }
      k++;
      v[k] = q;
      z[k] = s;
      z[k + 1] = INF;
    }
    k = 0;
    for (let q = 0; q < n; q++) {
      while (z[k + 1] < q) k++;
      d[q] = (q - v[k]) * (q - v[k]) + f[v[k]];
    }
  };
  for (let x = 0; x < w; x++) {
    for (let y = 0; y < h; y++) f[y] = out[y * w + x];
    pass1d(h);
    for (let y = 0; y < h; y++) out[y * w + x] = d[y];
  }
  for (let y = 0; y < h; y++) {
    for (let x = 0; x < w; x++) f[x] = out[y * w + x];
    pass1d(w);
    for (let x = 0; x < w; x++) out[y * w + x] = d[x];
  }
  return out;
}

export function findPieces(mask: Uint8Array, w: number, h: number, minPx = MIN_PIECE_PX): Piece[] {
  const { labels, count } = labelNonOrganic(mask, w, h);
  if (count === 0) return [];
  const area = new Int32Array(count + 1);
  const x0 = new Int32Array(count + 1).fill(w);
  const y0 = new Int32Array(count + 1).fill(h);
  const x1 = new Int32Array(count + 1).fill(-1);
  const y1 = new Int32Array(count + 1).fill(-1);
  for (let y = 0; y < h; y++) {
    for (let x = 0; x < w; x++) {
      const l = labels[y * w + x];
      if (!l) continue;
      area[l]++;
      if (x < x0[l]) x0[l] = x;
      if (y < y0[l]) y0[l] = y;
      if (x > x1[l]) x1[l] = x;
      if (y > y1[l]) y1[l] = y;
    }
  }
  const total = w * h;
  const found: Array<{ area: number; bbox: [number, number, number, number]; pick: [number, number] }> = [];
  for (let l = 1; l <= count; l++) {
    if (area[l] < minPx) continue;
    const bw = x1[l] - x0[l] + 1;
    const bh = y1[l] - y0[l] + 1;
    // Crop padded by one pixel of background, as the Python code does, then take the deepest pixel
    const pw = bw + 2;
    const ph = bh + 2;
    const inside = new Uint8Array(pw * ph);
    for (let y = 0; y < bh; y++)
      for (let x = 0; x < bw; x++) inside[(y + 1) * pw + (x + 1)] = labels[(y0[l] + y) * w + (x0[l] + x)] === l ? 1 : 0;
    const dist = squaredEdt(inside, pw, ph);
    let best = -1;
    let bx = 0;
    let by = 0;
    for (let y = 0; y < bh; y++) {
      for (let x = 0; x < bw; x++) {
        const v = dist[(y + 1) * pw + (x + 1)];
        if (v > best) {
          best = v; // first maximum in row-major order, like numpy.argmax
          bx = x;
          by = y;
        }
      }
    }
    found.push({ area: area[l], bbox: [x0[l], y0[l], bw, bh], pick: [x0[l] + bx, y0[l] + by] });
  }
  found.sort((a, b) => b.area - a.area || a.bbox[1] - b.bbox[1] || a.bbox[0] - b.bbox[0]);
  return found.map((p, i) => ({
    id: i + 1,
    area_px: p.area,
    share_of_photo_pct: round((100 * p.area) / total, 3),
    bbox: p.bbox,
    pick_point: p.pick,
    mean_confidence: null,
  }));
}

export function decide(nonOrganicPx: number, rule: Rule = RULE): Decision {
  if (nonOrganicPx < rule.clean_below_px) return "clean";
  if (nonOrganicPx < rule.flag_at_px) return "needs_review";
  return "contaminated";
}

export function advice(decision: Decision, piecesTotal: number): string {
  if (decision === "clean") return "No non-organic waste found. This bin can go to composting.";
  if (decision === "needs_review")
    return "A small possible non-organic item was found. A reviewer will confirm before anyone acts.";
  const item = piecesTotal === 1 ? "item" : "items";
  return `Remove the ${piecesTotal} marked non-organic ${item} before this bin goes to composting.`;
}

export function summarize(
  mask: Uint8Array,
  extra: { p995: number | null; modelVersion: string; mode: string; originalSize: [number, number]; aspectWarning: boolean; timings: Record<string, number> },
): CheckResult {
  let nonOrganic = 0;
  for (let i = 0; i < mask.length; i++) if (mask[i] === NON_ORGANIC) nonOrganic++;
  const pieces = findPieces(mask, MODEL_W, MODEL_H);
  const decision = decide(nonOrganic);
  return {
    decision,
    advice: advice(decision, pieces.length),
    width: MODEL_W,
    height: MODEL_H,
    shares_pct: classShares(mask),
    non_organic_px: nonOrganic,
    pieces: pieces.slice(0, MAX_PIECES_REPORTED),
    pieces_total: pieces.length,
    non_organic_p995: extra.p995,
    original_size: extra.originalSize,
    aspect_warning: extra.aspectWarning,
    model_version: extra.modelVersion,
    inference_mode: extra.mode,
    rule: RULE,
    timings_ms: extra.timings,
  };
}

const COLOURS: Record<number, [number, number, number]> = { [ORGANIC]: [34, 197, 94], [NON_ORGANIC]: [37, 99, 235] };
const ALPHA: Record<number, number> = { [ORGANIC]: 0.3, [NON_ORGANIC]: 0.65 };

/** Tints organic lightly and non-organic strongly; returns new RGBA pixels. Boxes are drawn by drawPieces. */
export function tint(rgba: Uint8ClampedArray, mask: Uint8Array): Uint8ClampedArray {
  const out = new Uint8ClampedArray(rgba);
  for (let i = 0; i < mask.length; i++) {
    const c = COLOURS[mask[i]];
    if (!c) continue;
    const a = ALPHA[mask[i]];
    const j = i * 4;
    out[j] = (1 - a) * out[j] + a * c[0];
    out[j + 1] = (1 - a) * out[j + 1] + a * c[1];
    out[j + 2] = (1 - a) * out[j + 2] + a * c[2];
  }
  return out;
}

export function drawPieces(ctx: CanvasRenderingContext2D | OffscreenCanvasRenderingContext2D, pieces: Piece[]) {
  ctx.lineWidth = 2;
  ctx.font = "bold 15px system-ui, sans-serif";
  for (const p of pieces) {
    const [x, y, w, h] = p.bbox;
    ctx.strokeStyle = "#FFD60A";
    ctx.strokeRect(x - 3, y - 3, w + 5, h + 5);
    const label = String(p.id);
    const tw = ctx.measureText(label).width;
    const ly = Math.max(y - 6, 18);
    ctx.fillStyle = "#FFD60A";
    ctx.fillRect(x - 3, ly - 15, tw + 8, 17);
    ctx.fillStyle = "#15202B";
    ctx.fillText(label, x + 1, ly - 1);
    ctx.beginPath();
    ctx.arc(p.pick_point[0], p.pick_point[1], 4, 0, Math.PI * 2);
    ctx.fillStyle = "#FFFFFF";
    ctx.fill();
    ctx.strokeStyle = "#15202B";
    ctx.lineWidth = 1;
    ctx.stroke();
    ctx.lineWidth = 2;
  }
}
