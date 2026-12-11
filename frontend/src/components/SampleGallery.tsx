import { useMemo, useState } from "react";
import { cn } from "../utils";
import { overlayUrl, staticPhoto, type SampleCard } from "../samples";
import { StatusBadge } from "./ui/badge";
import { Button } from "./ui/button";

type Filter = "all" | "contaminated" | "clean" | "hard";
const FILTERS: Array<[Filter, string]> = [["all", "All"], ["contaminated", "Contaminated"], ["clean", "Clean"], ["hard", "Hard cases"]];
const match = (c: SampleCard, f: Filter) => f === "all" || (f === "hard" ? !!c.hard : c.result?.decision === f);

/** Locked-test photos with result thumbnails. Hover or focus crossfades to the raw photo. */
export function SampleGallery({ cards, disabled, onPick, limit = 8, compact = false }: {
  cards: SampleCard[]; disabled: boolean; onPick: (c: SampleCard) => void; limit?: number; compact?: boolean;
}) {
  const [filter, setFilter] = useState<Filter>("all");
  const [all, setAll] = useState(false);
  const list = useMemo(() => cards.filter((c) => match(c, filter)), [cards, filter]);
  const shown = all ? list : list.slice(0, limit);
  return (
    <div>
      {!compact && (
        <div className="mb-4 flex flex-wrap gap-2" role="group" aria-label="Filter sample photos">
          {FILTERS.map(([f, label]) => (
            <button key={f} type="button" aria-pressed={filter === f} onClick={() => (setFilter(f), setAll(false))}
              className={cn("min-h-10 rounded-full border px-4 text-sm font-medium transition-colors duration-150",
                filter === f ? "border-ink bg-ink text-bg" : "border-line bg-surface text-muted hover:text-ink")}>
              {label}<span className="tnum ml-1.5 text-xs">{cards.filter((c) => match(c, f)).length}</span>
            </button>
          ))}
        </div>
      )}
      <ul className={cn("grid gap-3", compact ? "grid-cols-2" : "grid-cols-2 sm:grid-cols-3 lg:grid-cols-4")}>
        {shown.map((c) => (
          <li key={c.id} className="flex">
            <button type="button" data-testid="sample-btn" disabled={disabled} onClick={() => onPick(c)} title={c.image_id}
              className="group flex h-full w-full flex-col justify-start overflow-hidden rounded-card border border-line bg-surface text-left shadow-xs transition duration-150 hover:border-muted disabled:opacity-60">
              <span className="relative block bg-surface-2" style={{ aspectRatio: "16 / 9" }}>
                <img src={staticPhoto(c.id)} alt="" width={640} height={360} loading="lazy" className="absolute inset-0 size-full object-cover" />
                <img src={overlayUrl(c.id)} alt={`Locked-test photo ${c.image_id}${c.result ? `, ${c.result.decision.replace("_", " ")}, ${c.result.pieces_total} items` : ""}`} width={640} height={360} loading="lazy"
                  className="absolute inset-0 size-full object-cover transition-opacity duration-200 group-hover:opacity-0 group-focus-visible:opacity-0" />
              </span>
              {c.result && (
                <span className="flex flex-wrap items-center justify-between gap-x-2 gap-y-1 px-3 py-2">
                  <StatusBadge value={c.result.decision} />
                  <span className="tnum whitespace-nowrap text-xs text-muted">{c.result.pieces_total} {c.result.pieces_total === 1 ? "item" : "items"}</span>
                </span>
              )}
              {!compact && c.hard && <span className="block px-3 pb-3 text-xs text-muted">{c.hard}</span>}
            </button>
          </li>
        ))}
      </ul>
      {!compact && list.length > limit && (
        <div className="mt-4"><Button variant="secondary" onClick={() => setAll((a) => !a)} data-testid="show-all-samples">{all ? "Show fewer" : `Show all ${list.length}`}</Button></div>
      )}
      {!compact && <p className="mt-3 text-xs text-muted">Thumbnails show the model's result. Hover or focus a photo to see the original.</p>}
    </div>
  );
}
