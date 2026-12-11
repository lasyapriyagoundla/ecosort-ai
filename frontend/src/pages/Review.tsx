import { Check as CheckIcon, ChevronLeft, ChevronRight, ClipboardCheck, SkipForward, X } from "lucide-react";
import { useCallback, useEffect, useMemo, useRef, useState } from "react";
import { Link } from "react-router-dom";
import { adjustReviewCount, refreshReviewCount, setUnsavedVerdicts } from "../hooks/useReviewCount";
import { useBins } from "../bins-context";
import { sameDay } from "../analytics";
import { isDemo, useDemoIds } from "../demo";
import { ImageCompare } from "../components/ImageCompare";
import { PageHeader } from "../components/Layout";
import { Badge, DecisionBadge } from "../components/ui/badge";
import { Button, ButtonLink } from "../components/ui/button";
import { Card } from "../components/ui/card";
import { DataTable, type Column } from "../components/ui/data-table";
import { Alert, EmptyState } from "../components/ui/feedback";
import { Kbd, RelativeTime } from "../components/ui/extras";
import { SegmentedControl } from "../components/ui/form";
import { PageSkeleton } from "../components/ui/skeleton";
import { useToast } from "../components/ui/toast";
import { binName, errorText, fmt, useLoad } from "../helpers";
import { backend } from "../lib/backend";
import type { Check, Verdict } from "../lib/types";

const UNDO_MS = 6000;
type View = "focus" | "list";

export function ReviewPage() {
  const bins = useBins();
  const toast = useToast();
  useDemoIds();
  const { data, error } = useLoad(() => backend.reviewQueue());
  const { data: recent } = useLoad(() => backend.list({ limit: 200 }));
  const { data: model } = useLoad(() => backend.model());
  const [view, setView] = useState<View>("focus");
  const [hidden, setHidden] = useState<Set<string>>(new Set());
  const [skipped, setSkipped] = useState<string[]>([]);
  const [at, setAt] = useState(0);
  const [judgedNow, setJudgedNow] = useState(0);
  const pending = useRef(new Map<string, { verdict: Verdict; timer: number }>());

  const items = useMemo(() => {
    const open = (data?.items ?? []).filter((c) => !hidden.has(c.id));
    const back = skipped.map((id) => open.find((c) => c.id === id)).filter((c): c is Check => !!c);
    return [...open.filter((c) => !skipped.includes(c.id)), ...back];
  }, [data, hidden, skipped]);
  const cur = Math.min(at, Math.max(0, items.length - 1));
  const item = items[cur];

  const unhide = (id: string) => setHidden((s) => (s.delete(id), new Set(s)));

  const commit = useCallback(async (id: string, verdict: Verdict) => {
    pending.current.delete(id);
    setUnsavedVerdicts(pending.current.size);
    try {
      await backend.review(id, verdict);
    } catch (e) {
      unhide(id);
      adjustReviewCount(1);
      setJudgedNow((n) => n - 1);
      toast({ text: `Could not save the verdict: ${errorText(e)}`, tone: "error" });
    }
  }, [toast]);

  /** Optimistic: hide the photo and lower the nav badge now; save after a few seconds unless undone. */
  const judge = useCallback((id: string, verdict: Verdict) => {
    setHidden((s) => new Set(s).add(id));
    adjustReviewCount(-1);
    setJudgedNow((n) => n + 1);
    const timer = window.setTimeout(() => void commit(id, verdict), UNDO_MS);
    pending.current.set(id, { verdict, timer });
    setUnsavedVerdicts(pending.current.size);
    toast({
      text: verdict === "confirmed" ? "Confirmed." : "Marked as a false alarm.", ms: UNDO_MS,
      action: {
        label: "Undo",
        run: () => { window.clearTimeout(timer); pending.current.delete(id); setUnsavedVerdicts(pending.current.size); unhide(id); adjustReviewCount(1); setJudgedNow((n) => n - 1); },
      },
    });
  }, [commit, toast]);

  const skip = useCallback((id: string) => {
    if (items.length < 2) return toast({ text: "This is the only photo waiting." });
    setSkipped((s) => [...s.filter((x) => x !== id), id]);
  }, [items.length, toast]);

  // Leaving the page saves anything still inside its undo window.
  useEffect(() => () => {
    pending.current.forEach(({ verdict, timer }, id) => { window.clearTimeout(timer); void backend.review(id, verdict).then(refreshReviewCount, refreshReviewCount); });
    pending.current.clear();
    setUnsavedVerdicts(0);
    // The flushes above save in the background; the list is read again once they are done.
  }, []);

  useEffect(() => {
    if (view !== "focus") return;
    const on = (e: KeyboardEvent) => {
      const el = e.target as HTMLElement;
      if (e.ctrlKey || e.metaKey || e.altKey || ["INPUT", "SELECT", "TEXTAREA"].includes(el.tagName) || el.isContentEditable) return;
      const k = e.key.toLowerCase();
      if (k === "j") setAt(Math.min(cur + 1, items.length - 1));
      else if (k === "k") setAt(Math.max(cur - 1, 0));
      else if (k === "c" && item) judge(item.id, "confirmed");
      else if (k === "f" && item) judge(item.id, "false_alarm");
      else if (k === "s" && item) skip(item.id);
    };
    window.addEventListener("keydown", on);
    return () => window.removeEventListener("keydown", on);
  });

  if (error) return <Alert title="Could not load the review queue">{errorText(error)}</Alert>;
  if (!data) return <PageSkeleton label="Loading the review queue…" />;

  const reviewedToday = (recent?.items ?? []).filter((c) => c.review && sameDay(c.review.created_at)).length + judgedNow;
  const counts = model?.contamination_rule.locked_test_counts;
  const lead = `Every flagged photo waits here for a person. ${counts ? `On the locked test the model still flagged ${counts.new.clean_flagged} of ${counts.clean_total} clean bins, so ` : "So "}nobody is blamed on the model's word alone. Verdicts are stored for later retraining.`;

  const columns: Column<Check>[] = [
    { id: "photo", header: "Photo", cell: (c) => <img src={c.links.overlay} alt="" width={96} height={54} loading="lazy" className="h-[54px] w-24 rounded-md bg-surface-2 object-cover" /> },
    { id: "result", header: "Result", cell: (c) => <DecisionBadge value={c.decision} />, sort: (a, b) => (a.decision ?? "").localeCompare(b.decision ?? ""), text: (c) => c.decision ?? "" },
    { id: "bin", header: "Bin", cell: (c) => binName(bins, c.bin_id), sort: (a, b) => binName(bins, a.bin_id).localeCompare(binName(bins, b.bin_id)), text: (c) => binName(bins, c.bin_id) },
    { id: "items", header: "Items", numeric: true, cell: (c) => fmt(c.pieces_total, 0), sort: (a, b) => (a.pieces_total ?? 0) - (b.pieces_total ?? 0) },
    { id: "when", header: "Taken", cell: (c) => <RelativeTime iso={c.created_at} />, sort: (a, b) => a.created_at.localeCompare(b.created_at) },
  ];

  return (
    <>
      <PageHeader eyebrow="Human in the loop" title="Review queue" lead={lead}>
        {items.length > 0 && (
          <SegmentedControl label="Review layout" value={view} onChange={setView}
            options={[{ value: "focus", label: "Focus" }, { value: "list", label: `List (${items.length})` }]} />
        )}
      </PageHeader>

      {items.length === 0 ? (
        <EmptyState icon={ClipboardCheck} title="All caught up"
          action={<ButtonLink to="/check" variant="secondary">Check another bin</ButtonLink>}>
          <span data-testid="reviewed-today">{reviewedToday === 0 ? "Nothing has been reviewed today yet." : `${reviewedToday} ${reviewedToday === 1 ? "photo" : "photos"} reviewed today.`}</span>
          {" "}Flagged photos will appear here.
        </EmptyState>
      ) : view === "list" ? (
        <DataTable caption="Photos waiting for review" rows={items} columns={columns} rowKey={(c) => c.id} rowTestId="review-row" pageSize={10} searchable searchLabel="Search the queue"
          onRowClick={(c) => { setAt(items.findIndex((x) => x.id === c.id)); setView("focus"); }} />
      ) : (
        <div data-testid="review-focus" className="mx-auto max-w-4xl">
          <div className="mb-3 flex items-center justify-between gap-3">
            <p className="tnum text-sm font-medium" data-testid="review-counter" aria-live="polite">{cur + 1} of {items.length}</p>
            <div className="flex items-center gap-1">
              <Button variant="ghost" size="sm" disabled={cur === 0} onClick={() => setAt(cur - 1)}><ChevronLeft className="size-4" aria-hidden /><span className="sr-only sm:not-sr-only">Previous</span><span className="hidden sm:inline"><Kbd>K</Kbd></span></Button>
              <Button variant="ghost" size="sm" disabled={cur >= items.length - 1} onClick={() => setAt(cur + 1)}><span className="sr-only sm:not-sr-only">Next</span><ChevronRight className="size-4" aria-hidden /><span className="hidden sm:inline"><Kbd>J</Kbd></span></Button>
            </div>
          </div>
          <Card data-testid="review-item" className="p-3 sm:p-4">
            <ImageCompare key={item.id} before={item.links.photo ?? item.links.overlay!} after={item.links.overlay!}
              beforeAlt="Original photo" afterAlt="Result overlay: non-organic items in blue"
              width={item.result?.width ?? 1152} height={item.result?.height ?? 648} />
            <div className="mt-4 flex flex-wrap items-center gap-x-3 gap-y-2">
              <DecisionBadge value={item.decision} />
              {isDemo(item.id) && <Badge tone="accent">Demo data</Badge>}
              <span className="font-medium">{binName(bins, item.bin_id)}</span>
              <span className="tnum text-sm text-muted">{fmt(item.pieces_total, 0)} {item.pieces_total === 1 ? "item" : "items"} · <RelativeTime iso={item.created_at} /></span>
              <Link to={`/check/${item.id}`} className="ml-auto text-sm font-medium text-accent-text underline-offset-4 hover:underline">Open full result</Link>
            </div>
            <div className="mt-4 grid grid-cols-1 gap-3 sm:grid-cols-3">
              <Button size="lg" data-testid="review-confirm" onClick={() => judge(item.id, "confirmed")}><CheckIcon className="size-5" aria-hidden />Confirm<span className="hidden sm:inline"><Kbd>C</Kbd></span></Button>
              <Button size="lg" variant="secondary" data-testid="review-false-alarm" onClick={() => judge(item.id, "false_alarm")}><X className="size-5" aria-hidden />False alarm<span className="hidden sm:inline"><Kbd>F</Kbd></span></Button>
              <Button size="lg" variant="ghost" data-testid="review-skip" onClick={() => skip(item.id)}><SkipForward className="size-5" aria-hidden />Skip<span className="hidden sm:inline"><Kbd>S</Kbd></span></Button>
            </div>
            <p className="mt-3 text-xs text-muted">Confirm means the photo really has non-organic waste. False alarm means the model was wrong. Skip moves the photo to the end of the queue.</p>
          </Card>
        </div>
      )}
      {view === "list" && items.length > 0 && <p className="sr-only">Click a row to review it.</p>}
    </>
  );
}
