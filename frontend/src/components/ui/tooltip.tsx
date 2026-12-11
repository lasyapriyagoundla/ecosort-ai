import * as T from "@radix-ui/react-tooltip";
import type { ReactNode } from "react";

export const TooltipProvider = T.Provider;
export function Tooltip({ label, children }: { label: string; children: ReactNode }) {
  return (
    <T.Root delayDuration={300}>
      <T.Trigger asChild>{children}</T.Trigger>
      <T.Portal>
        <T.Content sideOffset={6} className="z-[70] rounded-md bg-ink px-2 py-1 text-xs font-medium text-bg shadow-pop">{label}</T.Content>
      </T.Portal>
    </T.Root>
  );
}
