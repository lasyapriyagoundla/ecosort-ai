import { useEffect, useState } from "react";
import { backend } from "./lib/backend";
import type { Decision, Sample } from "./lib/types";

export interface SampleResult {
  decision: Decision;
  pieces_total: number;
  non_organic_pct: number;
  non_organic_px: number;
}
export interface SampleCard extends Sample {
  result: SampleResult | null;
  hard: string | null;
}

const asset = (path: string) => `${import.meta.env.BASE_URL}${path}`;
export const staticPhoto = (id: string) => asset(`samples/${id}.jpg`);
export const overlayUrl = (id: string) => asset(`samples/${id}_overlay.jpg`);

/** Hard cases from the failure gallery, with honest captions (item counts come from results.json). */
const HARD_IDS = ["locked-022", "locked-001", "locked-058"];
function hardCaption(id: string, r: SampleResult | null): string {
  if (id === "locked-022") return "False alarm: a clean bin flagged as contaminated.";
  if (id === "locked-001") return "Missed: a tiny item was not found, so the result is Clean.";
  return `Crowded: ${r ? r.pieces_total : "many"} items close together, which is harder to separate.`;
}

let cache: Promise<SampleCard[]> | null = null;
function load(): Promise<SampleCard[]> {
  cache ??= Promise.all([
    backend.samples(),
    fetch(asset("samples/results.json")).then((r) => (r.ok ? (r.json() as Promise<Record<string, SampleResult>>) : ({} as Record<string, SampleResult>)), () => ({} as Record<string, SampleResult>)),
  ]).then(([samples, results]) =>
    samples.map((s) => {
      const result = results[s.id] ?? null;
      return { ...s, result, hard: HARD_IDS.includes(s.id) ? hardCaption(s.id, result) : null };
    }),
  );
  return cache;
}

/** The locked-test photos joined with their pre-computed results. `null` while loading. */
export function useSampleCards() {
  const [cards, setCards] = useState<SampleCard[] | null>(null);
  useEffect(() => {
    let alive = true;
    load().then((c) => alive && setCards(c), () => alive && setCards([]));
    return () => {
      alive = false;
    };
  }, []);
  return cards;
}

export async function samplePhotoBlob(id: string): Promise<Blob> {
  return (await fetch(backend.samplePhotoUrl(id))).blob();
}
