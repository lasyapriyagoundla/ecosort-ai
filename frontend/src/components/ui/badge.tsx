import { AlertTriangle, CheckCircle2, CircleDot, Loader2, XCircle } from "lucide-react";
import { LABEL } from "../../helpers";
import type { Decision, Status } from "../../lib/types";
import { cn } from "../../utils";

const TONE: Record<string, string> = {
  clean: "bg-[var(--clean-bg)] text-[var(--clean-fg)]",
  needs_review: "bg-[var(--review-bg)] text-[var(--review-fg)]",
  contaminated: "bg-[var(--bad-bg)] text-[var(--bad-fg)]",
  failed: "bg-[var(--bad-bg)] text-[var(--bad-fg)]",
  accent: "bg-accent-soft text-accent-text",
  neutral: "bg-surface-2 text-muted",
};
const DOT: Record<string, string> = {
  clean: "bg-[var(--clean-dot)]", needs_review: "bg-[var(--review-dot)]", contaminated: "bg-[var(--bad-dot)]", failed: "bg-[var(--bad-dot)]",
};
const ICON = { clean: CheckCircle2, needs_review: AlertTriangle, contaminated: XCircle, failed: XCircle, queued: CircleDot, running: Loader2, done: CheckCircle2 };

export function Badge({ tone = "neutral", className, children }: { tone?: keyof typeof TONE | string; className?: string; children: React.ReactNode }) {
  return <span className={cn("inline-flex items-center gap-1.5 rounded-full px-2.5 py-0.5 text-xs font-medium", TONE[tone] ?? TONE.neutral, className)}>{children}</span>;
}

/** Status with a coloured dot. The word is always shown, so colour is never the only signal. */
export function StatusBadge({ value }: { value: Decision | Status | null }) {
  if (!value) return null;
  return (
    <Badge tone={value}>
      <span aria-hidden className={cn("size-1.5 rounded-full", DOT[value] ?? "bg-muted", value === "running" && "animate-pulse")} />
      {LABEL[value]}
    </Badge>
  );
}

/** Same as StatusBadge, with an icon instead of a dot (used in banners and tables). */
export function DecisionBadge({ value }: { value: Decision | Status | null }) {
  if (!value) return null;
  const Icon = ICON[value];
  return (
    <Badge tone={value}>
      <Icon className={cn("size-3.5", value === "running" && "animate-spin")} aria-hidden />
      {LABEL[value]}
    </Badge>
  );
}
