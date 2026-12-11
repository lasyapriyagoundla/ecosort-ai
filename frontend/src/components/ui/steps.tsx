import { Check, Loader2 } from "lucide-react";
import { cn } from "../../utils";

/** Linear progress through named steps. `current` is an index; -1 = not started, steps.length = all done. */
export function ProgressSteps({ steps, current, label = "Progress" }: { steps: string[]; current: number; label?: string }) {
  if (current < 0) return null;
  return (
    <ol className="flex flex-wrap items-center gap-x-4 gap-y-2" aria-label={label} role="status" aria-live="polite">
      {steps.map((s, i) => {
        const done = i < current;
        const now = i === current;
        return (
          <li key={s} aria-current={now ? "step" : undefined} className={cn("flex items-center gap-1.5 text-sm", done || now ? "font-medium text-ink" : "text-muted")}>
            <span className={cn("grid size-6 place-items-center rounded-full text-xs", done ? "bg-ink text-bg" : now ? "border-2 border-accent text-accent-text" : "border border-line")}>
              {done ? <Check className="size-3.5" aria-hidden /> : now ? <Loader2 className="size-3.5 animate-spin" aria-hidden /> : i + 1}
            </span>
            {s}
            <span className="sr-only">{done ? "done" : now ? "in progress" : "waiting"}</span>
          </li>
        );
      })}
    </ol>
  );
}
