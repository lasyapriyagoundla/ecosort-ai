import * as P from "@radix-ui/react-popover";
import { Command } from "cmdk";
import { Check, ChevronsUpDown } from "lucide-react";
import { useState } from "react";
import { cn } from "../../utils";

export interface ComboGroup { heading: string; items: Array<{ value: string; label: string }> }

/** Searchable, grouped select. `value` is an item value; "" means the empty choice. */
export function Combobox({ id, value, onChange, groups, placeholder, emptyLabel, footer }: {
  id?: string; value: string; onChange: (v: string) => void; groups: ComboGroup[]; placeholder: string; emptyLabel?: string; footer?: (close: () => void) => React.ReactNode;
}) {
  const [open, setOpen] = useState(false);
  const selected = groups.flatMap((g) => g.items).find((i) => i.value === value);
  const pick = (v: string) => (onChange(v), setOpen(false));
  return (
    <P.Root open={open} onOpenChange={setOpen}>
      <P.Trigger id={id} role="combobox" aria-expanded={open} aria-haspopup="listbox"
        className="flex min-h-11 w-full items-center justify-between gap-2 rounded-[var(--radius-control)] border border-line bg-surface px-3 text-left text-base hover:border-muted">
        <span className={cn("truncate", !selected && "text-muted")}>{selected?.label ?? emptyLabel ?? placeholder}</span>
        <ChevronsUpDown className="size-4 shrink-0 text-muted" aria-hidden />
      </P.Trigger>
      <P.Portal>
        <P.Content align="start" sideOffset={6} className="z-50 w-[var(--radix-popover-trigger-width)] min-w-64 rounded-card border border-line bg-surface p-1.5 shadow-pop">
          <Command>
            <Command.Input placeholder="Search…" aria-label="Search" className="mb-1 min-h-10 w-full rounded-[8px] border border-line bg-surface-2 px-3 text-sm outline-none focus-visible:ring-2 focus-visible:ring-accent" />
            <Command.List className="max-h-72 overflow-auto">
              <Command.Empty className="px-3 py-6 text-center text-sm text-muted">Nothing found.</Command.Empty>
              {emptyLabel && (
                <Command.Item value={emptyLabel} onSelect={() => pick("")} className="flex min-h-10 cursor-pointer items-center gap-2 rounded-[8px] px-3 text-sm data-[selected=true]:bg-surface-2">
                  {emptyLabel}{value === "" && <Check className="ml-auto size-4 text-accent-text" aria-hidden />}
                </Command.Item>
              )}
              {groups.map((g) => (
                <Command.Group key={g.heading} heading={g.heading} className="[&_[cmdk-group-heading]]:px-3 [&_[cmdk-group-heading]]:py-1.5 [&_[cmdk-group-heading]]:text-xs [&_[cmdk-group-heading]]:font-medium [&_[cmdk-group-heading]]:text-muted">
                  {g.items.map((i) => (
                    <Command.Item key={i.value} value={`${i.label} ${g.heading}`} onSelect={() => pick(i.value)}
                      className="flex min-h-10 cursor-pointer items-center gap-2 rounded-[8px] px-3 text-sm data-[selected=true]:bg-surface-2">
                      <span className="truncate">{i.label}</span>{value === i.value && <Check className="ml-auto size-4 text-accent-text" aria-hidden />}
                    </Command.Item>
                  ))}
                </Command.Group>
              ))}
            </Command.List>
            {footer && <div className="mt-1 border-t border-line pt-1">{footer(() => setOpen(false))}</div>}
          </Command>
        </P.Content>
      </P.Portal>
    </P.Root>
  );
}
