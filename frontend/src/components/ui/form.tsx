import * as C from "@radix-ui/react-checkbox";
import * as S from "@radix-ui/react-switch";
import * as TG from "@radix-ui/react-toggle-group";
import { Check } from "lucide-react";
import type { ComponentProps } from "react";
import { cn } from "../../utils";

export function Textarea({ className, ...rest }: ComponentProps<"textarea">) {
  return <textarea className={cn("min-h-24 w-full rounded-[var(--radius-control)] border border-line bg-surface px-3 py-2 text-base text-ink placeholder:text-muted hover:border-muted", className)} {...rest} />;
}

export function Checkbox({ label, id, ...rest }: ComponentProps<typeof C.Root> & { label: string; id: string }) {
  return (
    <label htmlFor={id} className="inline-flex min-h-11 items-center gap-2 text-sm font-medium">
      <C.Root id={id} className="grid size-5 place-items-center rounded-[6px] border border-muted bg-surface transition-colors duration-150 data-[state=checked]:border-ink data-[state=checked]:bg-ink" {...rest}>
        <C.Indicator><Check className="size-3.5 text-bg" aria-hidden /></C.Indicator>
      </C.Root>
      {label}
    </label>
  );
}

export function Switch({ label, id, ...rest }: ComponentProps<typeof S.Root> & { label: string; id: string }) {
  return (
    <label htmlFor={id} className="inline-flex min-h-11 items-center gap-3 text-sm font-medium">
      <S.Root id={id} className="relative h-6 w-10 shrink-0 rounded-full bg-line transition-colors duration-150 data-[state=checked]:bg-accent" {...rest}>
        <S.Thumb className="block size-5 translate-x-0.5 rounded-full bg-white shadow-xs transition-transform duration-150 data-[state=checked]:translate-x-[18px]" />
      </S.Root>
      {label}
    </label>
  );
}

export interface Segment<T extends string> { value: T; label: string; icon?: React.ReactNode }

export function SegmentedControl<T extends string>({ value, onChange, options, label }: { value: T; onChange: (v: T) => void; options: Segment<T>[]; label: string }) {
  return (
    <TG.Root type="single" value={value} onValueChange={(v) => v && onChange(v as T)} aria-label={label} className="inline-flex gap-1 rounded-[var(--radius-control)] bg-surface-2 p-1">
      {options.map((o) => (
        <TG.Item key={o.value} value={o.value}
          className="inline-flex min-h-9 items-center gap-1.5 rounded-[8px] px-3 text-sm font-medium text-muted transition-colors duration-150 hover:text-ink data-[state=on]:bg-surface data-[state=on]:text-ink data-[state=on]:shadow-xs">
          {o.icon}{o.label}
        </TG.Item>
      ))}
    </TG.Root>
  );
}
