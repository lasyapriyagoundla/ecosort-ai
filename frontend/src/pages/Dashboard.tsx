import { BarChart3, Info } from "lucide-react";
import { lazy, Suspense, useMemo, useState } from "react";
import { byBin, DAY, dayKey, done, inWindow, summarise, type Range } from "../analytics";
import { useBins } from "../bins-context";
import { clearDemo, demoSupported, loadDemo, useDemoIds } from "../demo";
import { PageHeader } from "../components/Layout";
import { Button, ButtonLink } from "../components/ui/button";
import { Alert, EmptyState, StatTile } from "../components/ui/feedback";
import { SegmentedControl } from "../components/ui/form";
import { Skeleton, PageSkeleton } from "../components/ui/skeleton";
import { useToast } from "../components/ui/toast";
import { Card } from "../components/ui/card";
import { binName, errorText, fmt, useLoad } from "../helpers";
import { backend } from "../lib/backend";
import { refreshReviewCount } from "../hooks/useReviewCount";
import { useSampleCards } from "../samples";

const Charts = lazy(() => import("../components/DashboardCharts"));
const MIN_CHECKS = 3; // a bin needs this many checks before it can be called out
const NOT_YET = <span className="font-sans text-base font-medium text-muted">Not measured yet</span>;

function delta(now: number | null, before: number | null, unit: string, lowerIsBetter?: boolean) {
  if (now === null || before === null) return undefined;
  const d = now - before;
  const text = `${d > 0 ? "+" : d < 0 ? "−" : "±"}${fmt(Math.abs(d), unit === "%" ? 1 : 0)}${unit === "%" ? " pts" : ""} vs previous period`;
  return { text, good: d === 0 || lowerIsBetter === undefined ? null : lowerIsBetter ? d < 0 : d > 0 };
}

export function DashboardPage() {
  const bins = useBins();
  const toast = useToast();
  const cards = useSampleCards();
  const demo = useDemoIds();
  const { data: list, error, reload } = useLoad(() => backend.list({ limit: 200 }));
  const { data: stats, reload: reloadStats } = useLoad(() => backend.stats());
  const [range, setRange] = useState<Range>("30");
  const [busy, setBusy] = useState<string | null>(null);

  const view = useMemo(() => {
    const all = list?.items ?? [];
    const now = Date.now();
    const days = range === "all" ? null : Number(range);
    const cur = days ? inWindow(all, now - days * DAY, now + 1) : all;
    const prev = days ? inWindow(all, now - 2 * days * DAY, now - days * DAY) : [];
    return { all, cur, prev, hasPrev: prev.length > 0, s: summarise(cur), p: summarise(prev) };
  }, [list, range]);

  if (error) return <Alert title="Could not load the dashboard">{errorText(error)}</Alert>;
  if (!list) return <PageSkeleton label="Loading the dashboard…" />;

  const { all, cur, hasPrev, s, p } = view;
  const canDemo = demoSupported();
  const refreshAll = () => { reload(); reloadStats(); void refreshReviewCount(); };

  async function load() {
    setBusy("Loading demo data…");
    try {
      const results = Object.fromEntries((cards ?? []).filter((c) => c.result).map((c) => [c.id, c.result!]));
      await loadDemo(results, (n) => setBusy(`Loading demo data… ${n} of 20`));
      refreshAll();
    } catch (e) {
      toast({ text: errorText(e), tone: "error" });
    } finally {
      setBusy(null);
    }
  }
  async function clear() {
    setBusy("Clearing…");
    try {
      await clearDemo();
      refreshAll();
      toast({ text: "Demo data cleared." });
    } catch (e) {
      toast({ text: errorText(e), tone: "error" });
    } finally {
      setBusy(null);
    }
  }

  if (all.length === 0) {
    return (
      <>
        <PageHeader eyebrow="Overview" title="Dashboard" lead="How your bins are doing: results, contamination and review." />
        <EmptyState icon={BarChart3} title="No checks yet"
          action={<div className="flex flex-wrap justify-center gap-2"><ButtonLink to="/check">Check a bin</ButtonLink>{canDemo && <Button variant="secondary" data-testid="load-demo" loading={!!busy} disabled={!cards} onClick={() => void load()}>{busy ?? "Load demo data"}</Button>}</div>}>
          Check a bin to see numbers here{canDemo ? ", or load 20 sample photos spread across the bins to look around. Demo data is labelled and can be cleared." : "."}
        </EmptyState>
      </>
    );
  }

  const perBin = byBin(cur).filter((b) => b.rate !== null);
  const rated = perBin.map((b) => ({ name: binName(bins, b.binId), rate: b.rate!, checks: b.checks, id: b.binId })).sort((a, b) => b.rate - a.rate);
  const attention = rated.filter((b) => s.rate !== null && b.checks >= MIN_CHECKS && b.rate > s.rate);
  const dayMap = new Map<string, { day: string; clean: number; needs_review: number; contaminated: number }>();
  for (const c of done(cur).slice().reverse()) {
    const k = dayKey(c.created_at);
    const row = dayMap.get(k) ?? { day: k, clean: 0, needs_review: 0, contaminated: 0 };
    row[c.decision!]++;
    dayMap.set(k, row);
  }
  const sorted = [...dayMap.values()].sort((a, b) => a.day.localeCompare(b.day));
  const days: typeof sorted = []; // fill quiet days with zeros so the trend is honest
  if (sorted.length) for (let t = new Date(sorted[0].day + "T12:00:00").getTime(); t <= Date.now() + DAY / 2; t += DAY) {
    const k = dayKey(new Date(t).toISOString());
    days.push(dayMap.get(k) ?? { day: k, clean: 0, needs_review: 0, contaminated: 0 });
  }
  const verdicts = [{ name: "Confirmed", value: s.verdicts.confirmed }, { name: "False alarm", value: s.verdicts.false_alarm }, { name: "Missed by model", value: s.verdicts.missed }];
  const label = range === "all" ? "all time" : `last ${range} days`;
  const demoCount = all.filter((c) => demo.has(c.id)).length;

  const attentionCard = (
        <Card className="p-4" data-testid="attention">
          <h2 className="t-h3 !text-base">Bins needing attention</h2>
          {attention.length === 0 ? (
            <p className="mt-2 flex items-start gap-2 text-sm text-muted"><Info className="mt-0.5 size-4 shrink-0" aria-hidden />
              No bin is above the overall rate of {s.rate === null ? "–" : `${fmt(s.rate)}%`} with at least {MIN_CHECKS} checks.</p>
          ) : (
            <>
              <p className="mt-1 text-sm text-muted">Above the overall rate of {fmt(s.rate)}%, with at least {MIN_CHECKS} checks.</p>
              <ul className="mt-3 divide-y divide-line">
                {attention.map((b) => <li key={b.id ?? "none"} className="flex items-center justify-between gap-3 py-2 text-sm"><span className="font-medium">{b.name}</span><span className="tnum text-muted">{fmt(b.rate)}% of {b.checks} checks</span></li>)}
              </ul>
            </>
          )}
        </Card>
  );

  return (
    <>
      <PageHeader eyebrow="Overview" title="Dashboard" lead={backend.kind === "browser" ? "Numbers from every check made in this browser." : "Live numbers from every check this server has run."}>
        <SegmentedControl label="Date range" value={range} onChange={setRange} options={[{ value: "7", label: "7 days" }, { value: "30", label: "30 days" }, { value: "all", label: "All" }]} />
      </PageHeader>

      {demoCount > 0 && (
        <div className="mb-4"><Alert tone="info" title="Demo data is included"
          action={<Button variant="secondary" size="sm" data-testid="clear-demo" loading={!!busy} onClick={() => void clear()}>Clear demo data</Button>}>
          {demoCount} of these {all.length} checks are demo photos (locked-test photos sent to sample bins, with times spread over the last 14 days). The times are made up; the results are real model answers.
        </Alert></div>
      )}

      <div className="grid grid-cols-2 gap-3 md:grid-cols-3 xl:grid-cols-5" data-testid="stat-grid">
        <StatTile value={fmt(s.checks, 0)} label="Checks" hint={label} delta={hasPrev ? delta(s.checks, p.checks, "") : undefined} />
        <StatTile value={s.rate === null ? NOT_YET : `${fmt(s.rate)}%`} label="Contamination rate" hint="Share of checks that are Contaminated" delta={hasPrev ? delta(s.rate, p.rate, "%", true) : undefined} />
        <StatTile value={fmt(stats?.waiting_for_review ?? null, 0)} label="Waiting for review" hint="right now" />
        <StatTile value={s.confirmRate === null ? NOT_YET : `${fmt(s.confirmRate)}%`} label="Reviewer confirm rate" hint="Flags a reviewer agreed with" delta={hasPrev ? delta(s.confirmRate, p.confirmRate, "%") : undefined} />
        <StatTile value={s.medianMs === null ? NOT_YET : `${fmt(s.medianMs, 0)} ms`} label="Median time" hint="per photo" />
      </div>

      <div className="mt-6">
        {s.checks === 0 ? <EmptyState title={`No checks in the ${label}`}>Choose a longer range to see older checks.</EmptyState> : (
          <Suspense fallback={<div className="grid gap-4 lg:grid-cols-2"><Skeleton className="h-80" /><Skeleton className="h-80" /></div>}>
            <Charts days={days} bins={rated} verdicts={verdicts} extra={attentionCard} />
          </Suspense>
        )}
      </div>

    </>
  );
}
