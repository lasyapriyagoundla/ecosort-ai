import { cn } from "../../utils";

export function Skeleton({ className }: { className?: string }) {
  return <div aria-hidden className={cn("rounded-lg bg-surface-2", className)} style={{ animation: "pulse-soft 1.4s ease-in-out infinite" }} />;
}

/** Announces loading to screen readers while showing skeleton blocks. */
export function PageSkeleton({ label = "Loading…" }: { label?: string }) {
  return (
    <div role="status" aria-live="polite" className="space-y-4">
      <span className="sr-only">{label}</span>
      <Skeleton className="h-9 w-56" /><Skeleton className="h-4 w-2/3" />
      <div className="grid grid-cols-2 gap-4 md:grid-cols-4"><Skeleton className="h-24" /><Skeleton className="h-24" /><Skeleton className="h-24" /><Skeleton className="h-24" /></div>
      <Skeleton className="h-64" />
    </div>
  );
}
