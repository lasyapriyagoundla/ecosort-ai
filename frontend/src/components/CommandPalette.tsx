import * as D from "@radix-ui/react-dialog";
import { Logo } from "./Logo";
import { Command } from "cmdk";
import { Plus, Search } from "lucide-react";
import { useEffect, useState } from "react";
import { useNavigate } from "react-router-dom";
import { useBins } from "../bins-context";
import { binName, useLoad, when } from "../helpers";
import { backend } from "../lib/backend";
import { MAIN_NAV, MORE_NAV } from "./Layout";
import { StatusBadge } from "./ui/badge";

const item = "flex min-h-11 cursor-pointer items-center gap-3 rounded-[8px] px-3 text-sm data-[selected=true]:bg-surface-2";
const heading = "[&_[cmdk-group-heading]]:px-3 [&_[cmdk-group-heading]]:py-1.5 [&_[cmdk-group-heading]]:text-xs [&_[cmdk-group-heading]]:font-medium [&_[cmdk-group-heading]]:text-muted";

/** Ctrl/Cmd + K: jump to a page, start a new check, or find a past check by bin. */
export function CommandPalette({ open, onOpenChange }: { open: boolean; onOpenChange: (o: boolean) => void }) {
  const navigate = useNavigate();
  const bins = useBins();
  const { data: checks, reload } = useLoad(() => backend.list({ limit: 50 }));
  const [q, setQ] = useState("");
  useEffect(() => {
    if (open) reload();
    else setQ("");
  }, [open, reload]);
  const go = (to: string) => (onOpenChange(false), navigate(to));

  return (
    <D.Root open={open} onOpenChange={onOpenChange}>
      <D.Portal>
        <D.Overlay className="fixed inset-0 z-50 bg-black/50" style={{ animation: "overlay-in 150ms ease-out" }} />
        <D.Content aria-describedby={undefined} className="fixed left-1/2 top-[12vh] z-50 w-[min(36rem,calc(100vw-2rem))] -translate-x-1/2 overflow-hidden rounded-card border border-line bg-surface shadow-pop">
          <D.Title className="sr-only">Search and jump to</D.Title>
          <div className="flex items-center justify-between border-b border-line px-4"><Logo size="sm" link={false} /><span className="text-xs text-muted">Esc to close</span></div>
          <Command label="Command palette" shouldFilter>
            <div className="flex items-center gap-2 border-b border-line px-4">
              <Search className="size-4 text-muted" aria-hidden />
              <Command.Input value={q} onValueChange={setQ} placeholder="Jump to a page or search checks by bin…" className="min-h-12 flex-1 bg-transparent text-base outline-none placeholder:text-muted" />
            </div>
            <Command.List className="max-h-[50vh] overflow-auto p-1.5">
              <Command.Empty className="px-3 py-8 text-center text-sm text-muted">Nothing matches “{q}”.</Command.Empty>
              <Command.Group heading="Actions" className={heading}>
                <Command.Item value="new check" onSelect={() => go("/check")} className={item}><Plus className="size-4 text-muted" aria-hidden />New check</Command.Item>
              </Command.Group>
              <Command.Group heading="Pages" className={heading}>
                {[...MAIN_NAV, ...MORE_NAV].map((n) => (
                  <Command.Item key={n.to} value={`go to ${n.label}`} onSelect={() => go(n.to)} className={item}><n.icon className="size-4 text-muted" aria-hidden />{n.label}</Command.Item>
                ))}
              </Command.Group>
              {checks && checks.items.length > 0 && (
                <Command.Group heading="Recent checks" className={heading}>
                  {checks.items.slice(0, 20).map((c) => (
                    <Command.Item key={c.id} value={`check ${binName(bins, c.bin_id)} ${c.id} ${c.decision ?? ""}`} onSelect={() => go(`/check/${c.id}`)} className={item}>
                      <span className="min-w-0 flex-1 truncate">{binName(bins, c.bin_id)}</span>
                      <StatusBadge value={c.decision ?? c.status} />
                      <span className="hidden text-xs text-muted sm:inline">{when(c.created_at)}</span>
                    </Command.Item>
                  ))}
                </Command.Group>
              )}
            </Command.List>
          </Command>
        </D.Content>
      </D.Portal>
    </D.Root>
  );
}
