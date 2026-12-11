import { AlertTriangle, CheckCircle2, ChevronDown, ClipboardCopy, Download, Link2, XCircle } from "lucide-react";
import { useState } from "react";
import { useBins } from "../bins-context";
import { ImageCompare } from "../components/ImageCompare";
import { PageHeader } from "../components/Layout";
import { OverlayToggles } from "../components/OverlayToggles";
import { Badge } from "../components/ui/badge";
import { Button, ButtonLink } from "../components/ui/button";
import { Card } from "../components/ui/card";
import { Alert, StatTile } from "../components/ui/feedback";
import { RelativeTime } from "../components/ui/extras";
import { Skeleton } from "../components/ui/skeleton";
import { SimpleTable, Td, Th, Tr } from "../components/ui/table";
import { useToast } from "../components/ui/toast";
import { binName, errorText, fmt, useLoad, waitFor } from "../helpers";
import { backend } from "../lib/backend";
import type { Check, Decision, Rule } from "../lib/types";
import { cn } from "../utils";

const BANNER: Record<Decision, { icon: typeof XCircle; cls: string; title: string }> = {
  clean: { icon: CheckCircle2, cls: "bg-[var(--clean-bg)] text-[var(--clean-fg)]", title: "Clean" },
  needs_review: { icon: AlertTriangle, cls: "bg-[var(--review-bg)] text-[var(--review-fg)]", title: "Needs review" },
  contaminated: { icon: XCircle, cls: "bg-[var(--bad-bg)] text-[var(--bad-fg)]", title: "Contaminated" },
};

/** One line saying which threshold decided the result, for example "2,876 non-organic px ≥ 450 px threshold → Contaminated". */
export function whyDecision(px: number, rule: Rule, decision: Decision): string {
  const n = px.toLocaleString();
  if (decision === "clean") return `${n} non-organic px < ${rule.clean_below_px} px → Clean`;
  if (decision === "needs_review") return `${n} non-organic px is between ${rule.clean_below_px} and ${rule.flag_at_px} px → Needs review`;
  return `${n} non-organic px ≥ ${rule.flag_at_px} px threshold → Contaminated`;
}

function reviewStatus(c: Check): { label: string; tone: string } {
  if (c.review) return { label: c.review.verdict === "confirmed" ? "Confirmed by a reviewer" : c.review.verdict === "false_alarm" ? "Marked as a false alarm" : "Marked as missed", tone: "neutral" };
  return c.decision === "clean" ? { label: "No review needed", tone: "neutral" } : { label: "Waiting for a reviewer", tone: "needs_review" };
}

function ResultSkeleton() {
  return (
    <div role="status" aria-live="polite" className="space-y-6">
      <span className="sr-only">Loading the result…</span>
      <Skeleton className="h-9 w-40" /><Skeleton className="h-28" />
      <div className="grid gap-6 lg:grid-cols-[1.9fr_1fr]"><Skeleton className="aspect-video" /><div className="space-y-4"><Skeleton className="h-24" /><Skeleton className="h-24" /></div></div>
    </div>
  );
}

export function ResultPage({ id }: { id: string }) {
  const bins = useBins();
  const toast = useToast();
  const { data: c, error } = useLoad(async () => {
    const first = await backend.get(id);
    return first.status === "done" || first.status === "failed" ? first : waitFor(id);
  }, [id]);
  const [boxes, setBoxes] = useState(true);
  const [tint, setTint] = useState(true);
  const [active, setActive] = useState<number | null>(null);
  const [details, setDetails] = useState(false);

  if (error) return <Alert title="Could not load this result">{errorText(error)} Check the link, or open History to find the check.</Alert>;
  if (!c) return <ResultSkeleton />;
  if (c.status === "failed" || !c.result) {
    return (
      <div className="space-y-4">
        <h1>This photo could not be checked</h1>
        <Alert tone="info" title="What happened">{c.error ?? "The model could not read this photo."} Try one of the sample photos, or another photo of an open bin.</Alert>
        <ButtonLink to="/check">Try another photo</ButtonLink>
      </div>
    );
  }
  const r = c.result;
  const b = BANNER[r.decision];
  const review = reviewStatus(c);

  async function copyJson() {
    const { links: _links, ...plain } = c!;
    try {
      await navigator.clipboard.writeText(JSON.stringify(plain, null, 2));
      toast({ text: "Result copied as JSON." });
    } catch {
      toast({ text: "Your browser blocked copying. Allow clipboard access and try again.", tone: "error" });
    }
  }
  async function copyLink() {
    try {
      await navigator.clipboard.writeText(window.location.href);
      toast({ text: "Link copied." });
    } catch {
      toast({ text: "Your browser blocked copying. Copy the address from the address bar.", tone: "error" });
    }
  }

  return (
    <div className="space-y-6">
      <PageHeader title="Result"><ButtonLink to="/check" variant="secondary">Check another bin</ButtonLink></PageHeader>

      <div data-testid="decision-banner" role="status" className={cn("flex items-start gap-4 rounded-card p-5 md:p-6", b.cls)}>
        <b.icon className="mt-1 size-8 shrink-0" aria-hidden />
        <div className="min-w-0">
          <p className="text-2xl font-semibold tracking-tight">{b.title}</p>
          <p className="mt-1 text-base">{c.advice}</p>
          <p className="tnum mt-2 text-sm" data-testid="why-decision">{whyDecision(r.non_organic_px, r.rule, r.decision)}</p>
          <p className="mt-2 text-sm opacity-90">{binName(bins, c.bin_id)} · <RelativeTime iso={c.created_at} /> · {c.source === "camera" ? "Camera" : "Upload"}</p>
          {c.model_version && <p className="mt-1 text-sm opacity-90" data-testid="answered-by">Answered by <span className="mono">{c.model_version}</span> · {c.inference_mode}</p>}
        </div>
      </div>
      {c.aspect_warning && <Alert tone="warning" title="This photo is not 16:9">It was stretched to the training shape, so read the result with care.</Alert>}

      <div className="grid items-start gap-6 lg:grid-cols-[1.9fr_1fr]">
        <div className="space-y-3">
          <ImageCompare before={c.links.photo ?? ""} after={(tint ? c.links.overlay : c.links.photo) ?? ""} width={r.width} height={r.height}
            beforeAlt="Bin photo as the model saw it" afterAlt="Model result: organic in green, non-organic in blue"
            boxes={r.pieces.map((p) => ({ id: p.id, x: p.bbox[0], y: p.bbox[1], w: p.bbox[2], h: p.bbox[3] }))} showBoxes={boxes} activeBox={active} />
          <p className="text-sm text-muted">Drag across the image, or focus it and press the arrow keys, to compare the photo with the result.</p>
          <OverlayToggles boxes={boxes} tint={tint} onBoxes={setBoxes} onTint={setTint} />
          <ul className="flex flex-wrap gap-x-5 gap-y-1 text-sm text-muted" aria-label="Legend">
            <li className="flex items-center gap-1.5"><i className="size-3 rounded-sm bg-organic" />Organic (wet)</li>
            <li className="flex items-center gap-1.5"><i className="size-3 rounded-sm bg-non-organic" />Non-organic (dry)</li>
            <li className="flex items-center gap-1.5"><i className="size-3 rounded-sm bg-[#FFD60A]" />Item box</li>
          </ul>
        </div>

        <aside className="space-y-4 lg:sticky lg:top-20" aria-label="Result summary">
          <div className="grid grid-cols-2 gap-3">
            <StatTile value={fmt(r.pieces_total, 0)} label="Non-organic items" />
            <StatTile value={`${fmt(r.shares_pct.non_organic, 2)}%`} label="Non-organic share" />
            <StatTile value={`${fmt(r.shares_pct.organic, 1)}%`} label="Organic share" />
            <StatTile value={c.total_ms === null ? "–" : `${fmt(c.total_ms, 0)} ms`} label="Processing time" />
          </div>
          <Card className="space-y-2 p-4" aria-labelledby="rv-h">
            <h2 id="rv-h" className="text-sm font-medium text-muted">Review status</h2>
            <div><Badge tone={review.tone}>{review.label}</Badge></div>
          </Card>
          <div className="grid gap-2">
            {c.links.overlay && (
              <Button asChild variant="secondary"><a href={c.links.overlay} download={`ecosort-${c.id.slice(0, 8)}.png`}><Download className="size-4" aria-hidden />Download result image</a></Button>
            )}
            <Button variant="secondary" onClick={() => void copyJson()}><ClipboardCopy className="size-4" aria-hidden />Copy result JSON</Button>
            {backend.kind === "server" && <Button variant="secondary" onClick={() => void copyLink()}><Link2 className="size-4" aria-hidden />Share link</Button>}
          </div>
        </aside>
      </div>

      {r.pieces.length > 0 && (
        <section aria-labelledby="items-h">
          <h2 id="items-h" className="mb-3">Non-organic items</h2>
          <SimpleTable caption="Non-organic items found in the photo">
            <thead><tr><Th>#</Th><Th numeric>Size (px)</Th><Th numeric className="hidden sm:table-cell">Share of photo</Th><Th numeric>Box (x, y, w, h)</Th><Th numeric>Pick point (x, y)</Th></tr></thead>
            <tbody onMouseLeave={() => setActive(null)}>
              {r.pieces.map((p) => (
                <Tr key={p.id} tabIndex={0} data-testid="item-row" aria-label={`Item ${p.id}, ${fmt(p.area_px, 0)} pixels`}
                  className={cn("cursor-default hover:bg-surface-2 focus-visible:bg-surface-2", active === p.id && "bg-accent-soft")}
                  onMouseEnter={() => setActive(p.id)} onFocus={() => setActive(p.id)} onBlur={() => setActive(null)}>
                  <Td className="mono">{p.id}</Td><Td numeric>{fmt(p.area_px, 0)}</Td><Td numeric className="hidden sm:table-cell">{fmt(p.share_of_photo_pct, 3)}%</Td>
                  <Td numeric>{p.bbox.join(", ")}</Td><Td numeric>{p.pick_point.join(", ")}</Td>
                </Tr>
              ))}
            </tbody>
          </SimpleTable>
          {r.pieces_total > r.pieces.length && <p className="mt-2 text-sm text-muted">Showing the {r.pieces.length} largest of {r.pieces_total}.</p>}
          <p className="mt-2 text-sm text-muted">Hover or focus a row to highlight its box. Coordinates are on the {r.width} × {r.height} model input. The pick point is the spot deepest inside each item, for a gripper.</p>
        </section>
      )}

      <section>
        <button type="button" aria-expanded={details} aria-controls="model-details" onClick={() => setDetails((d) => !d)}
          className="flex min-h-11 items-center gap-2 text-sm font-medium"><ChevronDown className={cn("size-4 transition-transform duration-150", details && "rotate-180")} aria-hidden />Model details</button>
        {details && (
          <dl id="model-details" className="mt-2 grid grid-cols-[auto_1fr] gap-x-6 gap-y-1.5 rounded-card border border-line bg-surface p-4 text-sm">
            <dt className="text-muted">Model version</dt><dd className="mono">{c.model_version}</dd>
            <dt className="text-muted">Mode</dt><dd className="mono">{c.inference_mode}</dd>
            <dt className="text-muted">Rule</dt><dd className="mono">{c.rule_version}</dd>
            <dt className="text-muted">Thresholds</dt><dd className="tnum">Clean below {r.rule.clean_below_px} px · Contaminated from {r.rule.flag_at_px} px</dd>
            <dt className="text-muted">Why this decision</dt><dd className="tnum">{whyDecision(r.non_organic_px, r.rule, r.decision)}</dd>
          </dl>
        )}
      </section>
    </div>
  );
}
