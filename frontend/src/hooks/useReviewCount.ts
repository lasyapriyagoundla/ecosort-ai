import { useEffect, useSyncExternalStore } from "react";
import { backend } from "../lib/backend";

/** One shared count of photos waiting for a reviewer, so the nav badge changes the moment a verdict is given. */
let count = 0;
const listeners = new Set<() => void>();
const set = (n: number) => {
  const next = Math.max(0, n);
  if (next === count) return;
  count = next;
  listeners.forEach((l) => l());
};

/** Optimistic change from the Review page: -1 when judged, +1 when undone. */
export const adjustReviewCount = (delta: number) => set(count + delta);
/** Verdicts the Review page has shown but not saved yet (inside their undo window). The server still lists them. */
let unsaved = 0;
export const setUnsavedVerdicts = (n: number) => { unsaved = n; };
export const refreshReviewCount = () => backend.reviewQueue().then((q) => set(q.total - unsaved), () => undefined);

const subscribe = (l: () => void) => (listeners.add(l), () => void listeners.delete(l));

/** Live count. Re-read from the backend when `key` changes (navigation) and every 20 s. */
export function useReviewCount(key: string) {
  useEffect(() => {
    void refreshReviewCount();
  }, [key]);
  useEffect(() => {
    const t = window.setInterval(() => void refreshReviewCount(), 20_000);
    return () => window.clearInterval(t);
  }, []);
  return useSyncExternalStore(subscribe, () => count);
}
