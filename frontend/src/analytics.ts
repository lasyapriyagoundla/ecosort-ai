import type { Check, Decision, Verdict } from "./lib/types";

export const DAY = 86_400_000;
export type Range = "7" | "30" | "all";

export const done = (items: Check[]) => items.filter((c) => c.status === "done" && c.decision);
export const inWindow = (items: Check[], from: number, to: number) => items.filter((c) => { const t = Date.parse(c.created_at); return t >= from && t < to; });

export const median = (xs: number[]) => {
  if (!xs.length) return null;
  const s = [...xs].sort((a, b) => a - b);
  return s.length % 2 ? s[(s.length - 1) / 2] : (s[s.length / 2 - 1] + s[s.length / 2]) / 2;
};

export interface Summary {
  checks: number;
  contaminated: number;
  /** Percent of finished checks that were Contaminated, or null with no checks. */
  rate: number | null;
  confirmRate: number | null;
  medianMs: number | null;
  verdicts: Record<Verdict, number>;
  byDecision: Record<Decision, number>;
}

export function summarise(items: Check[]): Summary {
  const d = done(items);
  const byDecision: Record<Decision, number> = { clean: 0, needs_review: 0, contaminated: 0 };
  const verdicts: Record<Verdict, number> = { confirmed: 0, false_alarm: 0, missed: 0 };
  for (const c of d) {
    byDecision[c.decision!]++;
    if (c.review) verdicts[c.review.verdict]++;
  }
  const judged = verdicts.confirmed + verdicts.false_alarm;
  return {
    checks: d.length,
    contaminated: byDecision.contaminated,
    rate: d.length ? (100 * byDecision.contaminated) / d.length : null,
    confirmRate: judged ? (100 * verdicts.confirmed) / judged : null,
    medianMs: median(d.map((c) => c.total_ms).filter((n): n is number => n != null)),
    verdicts,
    byDecision,
  };
}

export interface BinRow { binId: string | null; checks: number; contaminated: number; rate: number | null }

/** Per-bin counts. Bins with no checks are included (rate null) when `binIds` is given. */
export function byBin(items: Check[], binIds: string[] = []): BinRow[] {
  const map = new Map<string | null, { n: number; bad: number }>(binIds.map((id) => [id, { n: 0, bad: 0 }]));
  for (const c of done(items)) {
    const row = map.get(c.bin_id) ?? { n: 0, bad: 0 };
    row.n++;
    if (c.decision === "contaminated") row.bad++;
    map.set(c.bin_id, row);
  }
  return [...map.entries()].map(([binId, r]) => ({ binId, checks: r.n, contaminated: r.bad, rate: r.n ? (100 * r.bad) / r.n : null }));
}

/** Local calendar day, "YYYY-MM-DD". */
export const dayKey = (iso: string) => {
  const d = new Date(iso);
  return `${d.getFullYear()}-${String(d.getMonth() + 1).padStart(2, "0")}-${String(d.getDate()).padStart(2, "0")}`;
};
export const sameDay = (a: string, b = new Date().toISOString()) => dayKey(a) === dayKey(b);

export function csvCell(v: unknown) {
  const s = v == null ? "" : String(v);
  return /[",\n]/.test(s) ? `"${s.replace(/"/g, '""')}"` : s;
}
