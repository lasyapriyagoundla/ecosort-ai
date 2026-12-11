import type { ReactNode } from "react";
import { cn } from "../utils";

/** A numbered step of a guided flow. */
export function StepCard({ n, title, hint, done, children }: { n: number; title: string; hint?: string; done?: boolean; children: ReactNode }) {
  return (
    <section aria-labelledby={`step-${n}`} className="rounded-card border border-line bg-surface p-5 shadow-xs md:p-6">
      <div className="mb-4 flex items-start gap-3">
        <span className={cn("tnum grid size-8 shrink-0 place-items-center rounded-full text-sm font-semibold", done ? "bg-ink text-bg" : "bg-surface-2 text-ink")} aria-hidden>{n}</span>
        <div><h2 id={`step-${n}`} className="text-xl">{title}</h2>{hint && <p className="text-sm text-muted">{hint}</p>}</div>
      </div>
      {children}
    </section>
  );
}
