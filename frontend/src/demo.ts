import { useSyncExternalStore } from "react";
import { backend } from "./lib/backend";
import { samplePhotoBlob } from "./samples";
import { waitFor } from "./helpers";
import type { SampleResult } from "./samples";

/**
 * Demo data: real model answers for the locked-test photos, sent to random bins so the pages have something to show.
 * The ids are remembered so every such check can be labelled "Demo data" and removed again.
 * Only the browser backend can delete checks, so only it offers demo data.
 */
const KEY = "ecosort-demo-ids";
let ids = new Set<string>(read());
const listeners = new Set<() => void>();
let snapshot = [...ids].join();

function read(): string[] {
  try {
    return JSON.parse(localStorage.getItem(KEY) ?? "[]") as string[];
  } catch {
    return [];
  }
}
function write() {
  snapshot = [...ids].join();
  try {
    localStorage.setItem(KEY, JSON.stringify([...ids]));
  } catch {
    /* private mode: labels last for this visit only */
  }
  listeners.forEach((l) => l());
}

export const demoSupported = () => typeof backend.removeChecks === "function";
export const isDemo = (id: string) => ids.has(id);
export function markDemo(...newIds: string[]) {
  if (!demoSupported()) return;
  newIds.forEach((i) => ids.add(i));
  write();
}
/** Live set of demo ids. */
export function useDemoIds(): Set<string> {
  useSyncExternalStore((l) => (listeners.add(l), () => void listeners.delete(l)), () => snapshot);
  return ids;
}

export async function clearDemo() {
  await backend.removeChecks?.([...ids]);
  ids = new Set();
  write();
}

// Bins that get demo photos, with how often each is contaminated, so the charts are not flat.
const DEMO_BINS = ["cafeteria", "hostel-kitchen", "restaurant-kitchen", "compost-intake", "office-pantry", "food-court"];
const DEMO_COUNT = 20;
const BIAS = [0.85, 0.6, 0.55, 0.35, 0.2, 0.1]; // share of contaminated photos per bin, in the order above

/** A random moment in the last 14 days, weighted towards recent days so the time chart has a shape. Spread so every few days has data. */
function randomTime(i: number): string {
  const slot = (i + Math.random()) / DEMO_COUNT;               // 0..1, evenly spread over the photos
  const daysAgo = 14 * (1 - Math.pow(slot, 0.6));              // later photos are more recent, so activity ramps up towards today
  const t = Date.now() - daysAgo * 86_400_000 - Math.random() * 3_600_000;
  return new Date(Math.min(t, Date.now() - 1000)).toISOString();
}

/** Send DEMO_COUNT of the locked-test photos through the normal path and label them. */
export async function loadDemo(results: Record<string, SampleResult>, onProgress?: (n: number) => void) {
  const all = Object.entries(results);
  const bad = all.filter(([, r]) => r.decision === "contaminated").map(([id]) => id);
  const rest = all.filter(([, r]) => r.decision !== "contaminated").map(([id]) => id);
  const bins = DEMO_BINS;
  for (let i = 0; i < DEMO_COUNT; i++) {
    const b = i % bins.length;
    const wantBad = ((i * 0.618) % 1) < BIAS[b];
    const pool = wantBad && bad.length ? bad : rest.length ? rest : bad;
    const sample = pool[(i * 7) % pool.length];
    const check = await backend.submit(await samplePhotoBlob(sample), bins[b], i % 3 === 0 ? "upload" : "camera");
    markDemo(check.id);
    await waitFor(check.id);
    await backend.backdate?.(check.id, randomTime(i));
    onProgress?.(i + 1);
  }
}
