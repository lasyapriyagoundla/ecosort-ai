import { Camera } from "lucide-react";
import { useCallback, useEffect, useRef, useState } from "react";
import { Link } from "react-router-dom";
import { useBins } from "../bins-context";
import { isDemo, markDemo, demoSupported, useDemoIds } from "../demo";
import { PageHeader } from "../components/Layout";
import { Badge } from "../components/ui/badge";
import { Button } from "../components/ui/button";
import { Card } from "../components/ui/card";
import { Alert, EmptyState } from "../components/ui/feedback";
import { RelativeTime } from "../components/ui/extras";
import { Skeleton } from "../components/ui/skeleton";
import { errorText, LABEL, useLoad, waitFor } from "../helpers";
import { backend } from "../lib/backend";
import { samplePhotoBlob, useSampleCards } from "../samples";
import type { Check, Decision } from "../lib/types";
import { cn } from "../utils";

const DOT: Record<Decision, string> = { clean: "bg-[var(--clean-dot)]", needs_review: "bg-[var(--review-dot)]", contaminated: "bg-[var(--bad-dot)]" };
const STAGGER_MS = 400;
/** Cameras already given a first demo photo during this visit (also guards React StrictMode's double effect). */
const started = new Set<string>();

export function CamerasPage() {
  const bins = useBins().filter((b) => b.camera_id);
  const cards = useSampleCards();
  const { data: recent, reload } = useLoad(() => backend.list({ limit: 200 }));
  const [busy, setBusy] = useState<Set<string>>(new Set());
  const [error, setError] = useState<string | null>(null);
  useDemoIds();
  const autoRan = useRef(false);

  const history: Record<string, Check[]> = {};
  for (const c of recent?.items ?? []) if (c.source === "camera" && c.bin_id && c.status === "done") (history[c.bin_id] ??= []).push(c); // newest first

  const shoot = useCallback(async (binId: string, pick?: number) => {
    if (!cards?.length) return;
    setBusy((s) => new Set(s).add(binId));
    setError(null);
    try {
      const s = cards[pick ?? Math.floor(Math.random() * cards.length)];
      const check = await backend.submit(await samplePhotoBlob(s.id), binId, "camera");
      markDemo(check.id);
      await waitFor(check.id);
      reload();
    } catch (e) {
      setError(errorText(e));
    } finally {
      setBusy((s) => (s.delete(binId), new Set(s)));
    }
  }, [cards, reload]);

  // First visit: a camera with no result takes one demo photo, one after another. Browser mode only: the server's history is real.
  useEffect(() => {
    if (autoRan.current || !recent || !cards?.length || !demoSupported()) return;
    autoRan.current = true;
    const empty = bins.filter((b) => !history[b.id]?.length && !started.has(b.id));
    empty.forEach((b, i) => {
      started.add(b.id);
      window.setTimeout(() => void shoot(b.id, (i * 11 + 3) % cards.length), i * STAGGER_MS);
    });
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [recent, cards]);

  return (
    <>
      <PageHeader eyebrow="Live feeds" title="Cameras" lead="Real cameras send photos automatically when the lid closes, so nobody uploads anything. Here, “Simulate photo” sends one of the locked-test photos as if a camera had taken it." />
      {error && <div className="mb-4"><Alert title="The camera photo failed">{error}</Alert></div>}
      {bins.length === 0 ? <EmptyState icon={Camera} title="No cameras configured">Bins with a camera id appear here.</EmptyState> : (
        <ul className="grid gap-4 sm:grid-cols-2 xl:grid-cols-4">
          {bins.map((b) => {
            const list = history[b.id] ?? [];
            const last = list[0];
            const working = busy.has(b.id);
            const strip = list.slice(0, 5).reverse();
            return (
              <li key={b.id} className="flex">
                <Card data-testid="camera-card" className="flex w-full flex-col p-4">
                  <div className="flex items-start justify-between gap-2">
                    <div className="min-w-0">
                      <h2 className="t-h3 mono !text-base">{b.camera_id}</h2>
                      <p className="min-h-10 text-sm leading-snug text-muted">{b.name}</p>
                    </div>
                    {last && (
                      <span className="inline-flex shrink-0 items-center gap-1.5 text-xs font-medium" data-testid="camera-status">
                        <span aria-hidden className={cn("size-2 rounded-full", DOT[last.decision!])} />{LABEL[last.decision!]}
                      </span>
                    )}
                  </div>
                  <div className="relative my-3 overflow-hidden rounded-lg bg-surface-2" style={{ aspectRatio: "16 / 9" }}>
                    {last ? (
                      <Link to={`/check/${last.id}`} aria-label={`Open the last result from ${b.camera_id}`}>
                        <img src={last.links.overlay} alt={`Latest result from ${b.camera_id}`} width={640} height={360} loading="lazy" className="size-full object-cover" />
                      </Link>
                    ) : !recent || working || demoSupported() ? (
                      <Skeleton className="size-full" />
                    ) : (
                      <div className="grid size-full place-items-center p-4 text-center text-sm text-muted">Waiting for the first photo from this camera.</div>
                    )}
                    {last && isDemo(last.id) && <span className="absolute left-2 top-2"><Badge tone="accent" className="bg-surface/90">Demo feed</Badge></span>}
                  </div>
                  <p className="min-h-5 text-sm text-muted" data-testid="camera-last">
                    {last ? <>Last photo · <RelativeTime iso={last.created_at} /></> : working || (!!recent && demoSupported()) ? "Taking a demo photo…" : "No photos yet from this camera."}
                  </p>
                  <div className="mt-2 flex min-h-4 items-center gap-1.5" role="img" aria-label={strip.length ? `Last ${strip.length} results, oldest first: ${strip.map((c) => LABEL[c.decision!]).join(", ")}` : "No history yet"}>
                    {strip.map((c) => <span key={c.id} title={LABEL[c.decision!]} className={cn("size-2.5 rounded-full", DOT[c.decision!])} />)}
                    {Array.from({ length: 5 - strip.length }, (_, i) => <span key={`e${i}`} className="size-2.5 rounded-full border border-line" />)}
                  </div>
                  <Button variant="secondary" className="mt-4" data-testid="camera-simulate" loading={working} disabled={working || !cards?.length} onClick={() => void shoot(b.id)}>
                    {!working && <Camera className="size-4" aria-hidden />}Simulate photo
                  </Button>
                </Card>
              </li>
            );
          })}
        </ul>
      )}
    </>
  );
}
