import { Check, Copy } from "lucide-react";
import { useEffect, useState, type ReactNode } from "react";
import { cn } from "../../utils";
import { Button } from "./button";
import { Tooltip } from "./tooltip";

export function Kbd({ children }: { children: ReactNode }) {
  return <kbd className="inline-flex min-w-6 items-center justify-center rounded-[6px] border border-line bg-surface-2 px-1.5 py-0.5 text-xs font-medium text-ink">{children}</kbd>;
}

export function CopyButton({ text, label = "Copy", onCopied }: { text: string; label?: string; onCopied?: (ok: boolean) => void }) {
  const [done, setDone] = useState(false);
  async function copy() {
    try {
      await navigator.clipboard.writeText(text);
      setDone(true);
      onCopied?.(true);
      window.setTimeout(() => setDone(false), 1800);
    } catch {
      onCopied?.(false);
    }
  }
  return (
    <Tooltip label={label}>
      <Button variant="ghost" size="icon" aria-label={done ? "Copied" : label} onClick={() => void copy()}>
        {done ? <Check className="size-4 text-accent-text" aria-hidden /> : <Copy className="size-4" aria-hidden />}
      </Button>
    </Tooltip>
  );
}

const UNITS: Array<[Intl.RelativeTimeFormatUnit, number]> = [["day", 86400], ["hour", 3600], ["minute", 60]];
export function relative(iso: string, now = Date.now()) {
  const s = Math.round((new Date(iso).getTime() - now) / 1000);
  const rtf = new Intl.RelativeTimeFormat(undefined, { numeric: "auto" });
  for (const [unit, size] of UNITS) if (Math.abs(s) >= size) return rtf.format(Math.round(s / size), unit);
  return "just now";
}
/** "2 minutes ago", refreshed every 30 s; the full date is in the tooltip text. */
export function RelativeTime({ iso, className }: { iso: string; className?: string }) {
  const [, tick] = useState(0);
  useEffect(() => {
    const t = window.setInterval(() => tick((n) => n + 1), 30_000);
    return () => window.clearInterval(t);
  }, []);
  return <time dateTime={iso} title={new Date(iso).toLocaleString()} className={cn(className)}>{relative(iso)}</time>;
}

export function ProgressBar({ value, label }: { value: number; label: string }) {
  return (
    <div role="progressbar" aria-label={label} aria-valuemin={0} aria-valuemax={100} aria-valuenow={Math.round(value)} className="h-2 w-full overflow-hidden rounded-full bg-surface-2">
      <div className="h-full rounded-full bg-accent transition-[width] duration-200" style={{ width: `${value}%` }} />
    </div>
  );
}
