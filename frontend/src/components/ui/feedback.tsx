import { AlertCircle, AlertTriangle, CheckCircle2, HelpCircle, Info, type LucideIcon } from "lucide-react";
import type { ReactNode } from "react";
import { cn } from "../../utils";
import { Card } from "./card";
import { Tooltip } from "./tooltip";

type Tone = "error" | "info" | "success" | "warning";
const ALERT: Record<Tone, { icon: LucideIcon; cls: string }> = {
  error: { icon: AlertCircle, cls: "bg-[var(--bad-bg)] text-[var(--bad-fg)]" },
  info: { icon: Info, cls: "bg-[var(--info-bg)] text-[var(--info-fg)]" },
  success: { icon: CheckCircle2, cls: "bg-[var(--ok-bg)] text-[var(--ok-fg)]" },
  warning: { icon: AlertTriangle, cls: "bg-[var(--review-bg)] text-[var(--review-fg)]" },
};

export function Alert({ tone = "error", title, children, action }: { tone?: Tone; title: string; children?: ReactNode; action?: ReactNode }) {
  const { icon: Icon, cls } = ALERT[tone];
  return (
    <div role={tone === "error" ? "alert" : "status"} className={cn("flex gap-3 rounded-card p-4", cls)}>
      <Icon className="mt-0.5 size-5 shrink-0" aria-hidden />
      <div className="min-w-0 flex-1">
        <p className="font-semibold">{title}</p>
        {children && <div className="mt-1 text-sm">{children}</div>}
        {action && <div className="mt-3">{action}</div>}
      </div>
    </div>
  );
}

export function EmptyState({ icon: Icon, title, children, action }: { icon?: LucideIcon; title: string; children?: ReactNode; action?: ReactNode }) {
  return (
    <Card className="px-6 py-12 text-center">
      {Icon && <span className="mx-auto mb-3 grid size-11 place-items-center rounded-full bg-surface-2 text-muted"><Icon className="size-5" aria-hidden /></span>}
      <h2 className="t-h3">{title}</h2>
      {children && <p className="mx-auto mt-1 max-w-md text-muted">{children}</p>}
      {action && <div className="mt-4 flex justify-center">{action}</div>}
    </Card>
  );
}

export function StatTile({ value, label, hint, delta, help }: { value: ReactNode; label: string; hint?: string; delta?: { text: string; good?: boolean | null }; help?: string }) {
  return (
    <div data-testid="stat-tile" className="rounded-card border border-line bg-surface p-4 shadow-xs">
      <div className="flex items-start justify-between gap-2">
        <div className="tnum whitespace-nowrap text-2xl font-semibold leading-tight tracking-tight sm:text-3xl">{value}</div>
        {help && (
          <Tooltip label={help}>
            <button type="button" aria-label={`About: ${label}`} className="grid size-8 shrink-0 place-items-center rounded-full text-muted hover:bg-surface-2"><HelpCircle className="size-4" aria-hidden /></button>
          </Tooltip>
        )}
      </div>
      <div className="mt-1 text-sm text-muted">{label}</div>
      {delta && <div className={cn("tnum mt-1 text-xs font-medium", delta.good === true && "text-[var(--clean-fg)]", delta.good === false && "text-[var(--bad-fg)]", delta.good == null && "text-muted")}>{delta.text}</div>}
      {hint && <div className="mt-0.5 text-xs text-muted">{hint}</div>}
    </div>
  );
}
