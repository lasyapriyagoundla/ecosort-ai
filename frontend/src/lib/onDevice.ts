/**
 * On-device model for the browser-only site: INT8 ONNX Mask2Former (fold_0), run with ONNX Runtime Web
 * in a Web Worker (WebGPU when available, otherwise WebAssembly). The file (about 274 MB) is downloaded
 * once, only after the user asks for it, and kept in the Cache Storage API.
 * The 67 locked-test photos still use their saved accurate results (localBackend.ts).
 */
import { InvalidPhoto } from "./images";
import { MODEL_H, MODEL_W } from "./pipeline";
import type { WorkerIn, WorkerOut } from "./onDevice.worker";

export interface OnDevicePrediction {
  mask: Uint8Array; // 1152 x 648 class ids
  p995: number | null;
}

export interface OnDeviceModel {
  version: string;
  mode: string;
  predict(rgba: Uint8ClampedArray): Promise<OnDevicePrediction>;
}

export const MODEL_URL: string =
  (import.meta.env.VITE_MODEL_URL as string | undefined) || "https://huggingface.co/lasya29/ecosort-mask2former-fold0-onnx/resolve/main/ecosort_fold0_int8.onnx";
export const MODEL_VERSION = "fold_0-int8-onnx";
export const MODEL_MODE = "fast (on device)";
const EXPECTED_BYTES = 273_565_556;
const CACHE_NAME = "ecosort-model-v1";
const OPT_IN_KEY = "ecosort-ondevice";
export const OOM_MESSAGE = "This device does not have enough memory; try a laptop or desktop browser.";

export type OnDeviceStatus = "unsupported" | "idle" | "downloading" | "loading" | "ready" | "error";
export interface OnDeviceState {
  status: OnDeviceStatus;
  received: number;
  total: number;
  cachedBytes: number | null; // size of the downloaded file, null when nothing is stored
  engine: "webgpu" | "wasm" | null;
  threads: number | null;
  error: string | null;
}

class OnDeviceError extends InvalidPhoto {}

let state: OnDeviceState = {
  status: typeof Worker === "undefined" || typeof caches === "undefined" || typeof WebAssembly === "undefined" ? "unsupported" : "idle",
  received: 0, total: EXPECTED_BYTES, cachedBytes: null, engine: null, threads: null, error: null,
};
const listeners = new Set<() => void>();
const set = (patch: Partial<OnDeviceState>) => {
  state = { ...state, ...patch };
  listeners.forEach((l) => l());
};
export const subscribeOnDevice = (l: () => void) => (listeners.add(l), () => void listeners.delete(l));
export const getOnDeviceState = () => state;

const setOptIn = (on: boolean) => { try { on ? localStorage.setItem(OPT_IN_KEY, "1") : localStorage.removeItem(OPT_IN_KEY); } catch { /* private mode */ } };

async function cachedResponse(): Promise<Response | undefined> {
  try { return await (await caches.open(CACHE_NAME)).match(MODEL_URL); } catch { return undefined; }
}

/** True when the model file is already stored on this device (or the user opted in before). Cheap: loads nothing. */
export async function isOnDeviceEnabled(): Promise<boolean> {
  if (state.status === "unsupported") return false;
  const hit = await cachedResponse();
  if (hit) {
    if (state.cachedBytes === null) set({ cachedBytes: Number(hit.headers.get("content-length")) || EXPECTED_BYTES });
    return true;
  }
  if (state.cachedBytes !== null) set({ cachedBytes: null });
  return false;
}

async function download(): Promise<void> {
  set({ status: "downloading", received: 0, error: null });
  let res: Response;
  try {
    res = await fetch(MODEL_URL, { mode: "cors" });
  } catch {
    throw new Error("The download could not start. Check your connection and try again.");
  }
  if (!res.ok || !res.body) throw new Error(`The download failed (${res.status}). Try again.`);
  const total = Number(res.headers.get("content-length")) || EXPECTED_BYTES;
  set({ total });
  const reader = res.body.getReader();
  const chunks: Uint8Array<ArrayBuffer>[] = [];
  let received = 0;
  try {
    for (;;) {
      const { done, value } = await reader.read();
      if (done) break;
      chunks.push(value as Uint8Array<ArrayBuffer>);
      received += value.length;
      set({ received });
    }
  } catch {
    throw new Error("The download was interrupted. Try again.");
  }
  if (received !== total) throw new Error("The download was interrupted. Try again.");
  const blob = new Blob(chunks);
  try {
    await (await caches.open(CACHE_NAME)).put(MODEL_URL, new Response(blob, { headers: { "content-type": "application/octet-stream", "content-length": String(blob.size) } }));
  } catch (e) {
    if ((e as DOMException)?.name === "QuotaExceededError") throw new Error("There is not enough free storage on this device for the model.");
    throw new Error("The model could not be stored for later visits. Try again.");
  }
  set({ cachedBytes: blob.size });
}

class WorkerModel implements OnDeviceModel {
  readonly version = MODEL_VERSION;
  readonly mode = MODEL_MODE;
  private nextId = 1;
  private pending = new Map<number, { ok: (p: OnDevicePrediction) => void; fail: (e: Error) => void }>();
  lastTimings: { pre: number; run: number; post: number } | null = null;
  constructor(private worker: Worker) {
    worker.addEventListener("message", (ev: MessageEvent<WorkerOut>) => {
      const m = ev.data;
      if (m.type === "result") {
        this.lastTimings = m.ms;
        this.pending.get(m.id)?.ok({ mask: m.mask, p995: m.p995 });
        this.pending.delete(m.id);
      } else if (m.type === "error" && m.id !== undefined) {
        this.pending.get(m.id)?.fail(new OnDeviceError(m.oom ? OOM_MESSAGE : "The on-device model could not analyse this photo. Try another photo."));
        this.pending.delete(m.id);
      }
    });
    worker.addEventListener("error", () => this.failAll());
  }
  private failAll() {
    for (const p of this.pending.values()) p.fail(new OnDeviceError(OOM_MESSAGE));
    this.pending.clear();
  }
  predict(rgba: Uint8ClampedArray): Promise<OnDevicePrediction> {
    if (rgba.length !== MODEL_W * MODEL_H * 4) return Promise.reject(new OnDeviceError("Unexpected photo size."));
    const id = this.nextId++;
    return new Promise((ok, fail) => {
      this.pending.set(id, { ok, fail });
      this.worker.postMessage({ type: "predict", id, rgba: rgba.slice() } satisfies WorkerIn);
    });
  }
  terminate() { this.worker.terminate(); }
}

let model: WorkerModel | null = null;
let loading: Promise<WorkerModel> | null = null;

async function loadFromCache(): Promise<WorkerModel> {
  set({ status: "loading", error: null });
  const hit = await cachedResponse();
  if (!hit) throw new Error("The model is not downloaded yet.");
  let buffer: ArrayBuffer;
  try { buffer = await hit.arrayBuffer(); } catch { throw new OnDeviceError(OOM_MESSAGE); }
  const worker = new Worker(new URL("./onDevice.worker.ts", import.meta.url), { type: "module" });
  const ready = new Promise<Extract<WorkerOut, { type: "ready" }>>((ok, fail) => {
    const onMsg = (ev: MessageEvent<WorkerOut>) => {
      if (ev.data.type === "ready") { cleanup(); ok(ev.data); }
      else if (ev.data.type === "error") { cleanup(); fail(new OnDeviceError(ev.data.oom ? OOM_MESSAGE : `The model could not be started: ${ev.data.message}`)); }
    };
    const onErr = () => { cleanup(); fail(new OnDeviceError("The model could not be started in this browser.")); };
    const cleanup = () => { worker.removeEventListener("message", onMsg); worker.removeEventListener("error", onErr); };
    worker.addEventListener("message", onMsg);
    worker.addEventListener("error", onErr);
  });
  worker.postMessage({ type: "init", model: buffer } satisfies WorkerIn, [buffer]);
  try {
    const info = await ready;
    set({ status: "ready", engine: info.engine, threads: info.threads });
    return new WorkerModel(worker);
  } catch (e) {
    worker.terminate();
    throw e;
  }
}

function ensureLoaded(): Promise<WorkerModel> {
  if (model) return Promise.resolve(model);
  loading ??= loadFromCache().then(
    (m) => { model = m; loading = null; return m; },
    (e: Error) => { loading = null; set({ status: "error", error: e.message }); throw e; },
  );
  return loading;
}

/**
 * The on-device model, or null when the user has not downloaded it. When it is already stored on this device it is
 * loaded without asking again.
 */
export async function getOnDeviceModel(): Promise<OnDeviceModel | null> {
  if (model) return model;
  if (state.status === "unsupported") return null;
  if (!(await isOnDeviceEnabled())) return null;
  return ensureLoaded();
}

/** The user's opt-in: download (with progress, retryable) then load. */
export async function downloadOnDeviceModel(): Promise<void> {
  if (state.status === "downloading" || state.status === "loading") return;
  setOptIn(true);
  try {
    if (!(await isOnDeviceEnabled())) await download();
    await ensureLoaded();
  } catch (e) {
    set({ status: "error", error: e instanceof Error ? e.message : "The download failed. Try again." });
  }
}

/** Load the stored model in the background (no download); used when the Check page opens. */
export async function warmOnDeviceModel(): Promise<void> {
  if (model || state.status === "unsupported" || state.status === "downloading") return;
  if (await isOnDeviceEnabled()) await ensureLoaded().catch(() => undefined);
}

export async function removeOnDeviceModel(): Promise<void> {
  model?.terminate();
  model = null;
  loading = null;
  setOptIn(false);
  try { await caches.delete(CACHE_NAME); } catch { /* nothing stored */ }
  set({ status: state.status === "unsupported" ? "unsupported" : "idle", cachedBytes: null, engine: null, threads: null, received: 0, error: null });
}
