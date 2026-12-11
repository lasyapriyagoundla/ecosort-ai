/// <reference lib="webworker" />
/**
 * Runs the INT8 ONNX model off the main thread, so the page never freezes.
 * Fast mode: 1152x648 RGB -> 512x512 (bilinear) -> model once -> 3 probability maps back to 1152x648 (bilinear)
 * -> argmax per pixel -> p995 of the non-organic map. Post-processing after that is pipeline.ts, unchanged.
 */
import * as ort from "onnxruntime-web/webgpu";
import mjsUrl from "onnxruntime-web/ort-wasm-simd-threaded.asyncify.mjs?url";
import wasmUrl from "onnxruntime-web/ort-wasm-simd-threaded.asyncify.wasm?url";

const W = 1152, H = 648, S = 512;
const MEAN = [0.485, 0.456, 0.406], STD = [0.229, 0.224, 0.225];

export type WorkerIn =
  | { type: "init"; model: ArrayBuffer }
  | { type: "predict"; id: number; rgba: Uint8ClampedArray };
export type WorkerOut =
  | { type: "ready"; engine: "webgpu" | "wasm"; threads: number; isolated: boolean; loadMs: number }
  | { type: "result"; id: number; mask: Uint8Array; p995: number; ms: { pre: number; run: number; post: number } }
  | { type: "error"; id?: number; message: string; oom: boolean };

let session: ort.InferenceSession | null = null;
const ctx = self as unknown as DedicatedWorkerGlobalScope;

/** Half-pixel-centre bilinear sample positions (same convention as cv2.resize / torch align_corners=False). */
function axis(dst: number, src: number) {
  const i0 = new Int32Array(dst), i1 = new Int32Array(dst), f = new Float32Array(dst);
  const scale = src / dst;
  for (let i = 0; i < dst; i++) {
    const x = Math.min(Math.max((i + 0.5) * scale - 0.5, 0), src - 1);
    const a = Math.floor(x);
    i0[i] = a; i1[i] = Math.min(a + 1, src - 1); f[i] = x - a;
  }
  return { i0, i1, f };
}

function preprocess(rgba: Uint8ClampedArray): Float32Array {
  const xs = axis(S, W), ys = axis(S, H);
  const out = new Float32Array(3 * S * S);
  for (let y = 0; y < S; y++) {
    const r0 = ys.i0[y] * W, r1 = ys.i1[y] * W, fy = ys.f[y];
    for (let x = 0; x < S; x++) {
      const a = (r0 + xs.i0[x]) * 4, b = (r0 + xs.i1[x]) * 4, c = (r1 + xs.i0[x]) * 4, d = (r1 + xs.i1[x]) * 4, fx = xs.f[x];
      for (let ch = 0; ch < 3; ch++) {
        const top = rgba[a + ch] + (rgba[b + ch] - rgba[a + ch]) * fx;
        const bot = rgba[c + ch] + (rgba[d + ch] - rgba[c + ch]) * fx;
        out[ch * S * S + y * S + x] = ((top + (bot - top) * fy) / 255 - MEAN[ch]) / STD[ch];
      }
    }
  }
  return out;
}

function postprocess(probs: Float32Array) {
  const xs = axis(W, S), ys = axis(H, S), P = S * S;
  const mask = new Uint8Array(W * H);
  const non = new Float32Array(W * H);
  for (let y = 0; y < H; y++) {
    const r0 = ys.i0[y] * S, r1 = ys.i1[y] * S, fy = ys.f[y];
    for (let x = 0; x < W; x++) {
      const a = r0 + xs.i0[x], b = r0 + xs.i1[x], c = r1 + xs.i0[x], d = r1 + xs.i1[x], fx = xs.f[x];
      let best = 0, bestV = -Infinity;
      for (let k = 0; k < 3; k++) {
        const o = k * P;
        const top = probs[o + a] + (probs[o + b] - probs[o + a]) * fx;
        const bot = probs[o + c] + (probs[o + d] - probs[o + c]) * fx;
        const v = top + (bot - top) * fy;
        if (v > bestV) { bestV = v; best = k; }
        if (k === 2) non[y * W + x] = v;
      }
      mask[y * W + x] = best;
    }
  }
  non.sort();
  const pos = 0.995 * (non.length - 1), lo = Math.floor(pos);
  const p995 = non[lo] + (non[Math.min(lo + 1, non.length - 1)] - non[lo]) * (pos - lo); // numpy "linear" percentile
  return { mask, p995 };
}

const isOom = (e: unknown) => /memory|alloc|oom|out of|RangeError|buffer/i.test(String((e as Error)?.message ?? e)) || e instanceof RangeError;

ctx.onmessage = async (ev: MessageEvent<WorkerIn>) => {
  const m = ev.data;
  try {
    if (m.type === "init") {
      const t0 = performance.now();
      const isolated = ctx.crossOriginIsolated === true;
      // Multithreaded WebAssembly needs cross-origin isolation; without it run single-threaded instead of failing.
      const threads = isolated ? Math.max(1, Math.min(4, (navigator.hardwareConcurrency ?? 2) - 1)) : 1;
      ort.env.wasm.numThreads = threads;
      ort.env.wasm.wasmPaths = { mjs: mjsUrl, wasm: wasmUrl }; // served from our own origin, no CDN
      const bytes = new Uint8Array(m.model);
      let engine: "webgpu" | "wasm" = "wasm";
      const opts = { graphOptimizationLevel: "all" as const };
      const hasGpu = typeof navigator !== "undefined" && "gpu" in navigator && !!(await (navigator as unknown as { gpu: { requestAdapter(): Promise<unknown> } }).gpu.requestAdapter().catch(() => null));
      if (hasGpu) {
        try {
          session = await ort.InferenceSession.create(bytes, { ...opts, executionProviders: ["webgpu"] });
          engine = "webgpu";
        } catch (e) {
          console.warn("WebGPU session failed, using WebAssembly:", e);
          session = null;
        }
      }
      if (!session) session = await ort.InferenceSession.create(bytes, { ...opts, executionProviders: ["wasm"] });
      ctx.postMessage({ type: "ready", engine, threads, isolated, loadMs: Math.round(performance.now() - t0) } satisfies WorkerOut);
    } else if (m.type === "predict") {
      if (!session) throw new Error("model not loaded");
      const t0 = performance.now();
      const input = new ort.Tensor("float32", preprocess(m.rgba), [1, 3, S, S]);
      const t1 = performance.now();
      const out = await session.run({ pixel_values: input });
      const probs = out["probs"].data as Float32Array;
      const t2 = performance.now();
      const { mask, p995 } = postprocess(probs);
      const t3 = performance.now();
      ctx.postMessage({ type: "result", id: m.id, mask, p995, ms: { pre: Math.round(t1 - t0), run: Math.round(t2 - t1), post: Math.round(t3 - t2) } } satisfies WorkerOut, [mask.buffer]);
    }
  } catch (e) {
    ctx.postMessage({ type: "error", id: (m as { id?: number }).id, message: String((e as Error)?.message ?? e), oom: isOom(e) } satisfies WorkerOut);
  }
};
