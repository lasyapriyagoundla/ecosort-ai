import { useCallback, useEffect, useState } from "react";
import { backend } from "./lib/backend";
import type { Bin, Check, Decision, Status } from "./lib/types";

export const LABEL: Record<Decision | Status, string> = {
  clean: "Clean", needs_review: "Needs review", contaminated: "Contaminated",
  queued: "Queued", running: "Analysing", done: "Done", failed: "Failed",
};

export const fmt = (n: number | null | undefined, digits = 1) =>
  n === null || n === undefined ? "–" : Number(n).toLocaleString(undefined, { maximumFractionDigits: digits });

export const when = (iso: string) =>
  new Date(iso).toLocaleString(undefined, { dateStyle: "medium", timeStyle: "short" });

export const binName = (bins: Bin[], id: string | null) => bins.find((b) => b.id === id)?.name ?? id ?? "No bin";

export const errorText = (e: unknown) => (e instanceof Error ? e.message : String(e));

/** Load data once (and again when `reload` is called). */
export function useLoad<T>(load: () => Promise<T>, deps: unknown[] = []) {
  const [data, setData] = useState<T | null>(null);
  const [error, setError] = useState<unknown>(null);
  const [tick, setTick] = useState(0);
  useEffect(() => {
    let alive = true;
    setError(null);
    load().then((d) => alive && setData(d), (e) => alive && setError(e));
    return () => {
      alive = false;
    };
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [...deps, tick]);
  const reload = useCallback(() => setTick((t) => t + 1), []);
  return { data, error, reload };
}

/** Poll a check until the worker (server or browser) has finished it. */
export async function waitFor(id: string, onTick?: (c: Check) => void): Promise<Check> {
  for (let i = 0; i < 240; i++) {
    const c = await backend.get(id);
    if (c.status === "done" || c.status === "failed") return c;
    onTick?.(c);
    await new Promise((r) => setTimeout(r, i < 10 ? 400 : 1000));
  }
  throw new Error("The check is taking too long. It will appear in History when it finishes.");
}
