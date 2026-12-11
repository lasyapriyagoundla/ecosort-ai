import * as D from "@radix-ui/react-dialog";
import { X } from "lucide-react";
import type { ReactNode } from "react";

/** Mobile drawer that slides up from the bottom (side="right" on wide screens is not needed here). */
export function SheetContent({ title, children }: { title: string; children: ReactNode }) {
  return (
    <D.Portal>
      <D.Overlay className="fixed inset-0 z-40 bg-black/50" style={{ animation: "overlay-in 150ms ease-out" }} />
      <D.Content aria-describedby={undefined}
        className="fixed inset-x-0 bottom-0 z-50 max-h-[85vh] overflow-auto rounded-t-[20px] border border-line bg-surface p-5 pb-[calc(1.25rem+env(safe-area-inset-bottom))] shadow-pop"
        style={{ animation: "sheet-in 200ms ease-out" }}>
        <div className="mx-auto mb-3 h-1 w-10 rounded-full bg-line" aria-hidden />
        <div className="mb-2 flex items-center justify-between">
          <D.Title className="text-lg font-semibold">{title}</D.Title>
          <D.Close className="grid size-11 place-items-center rounded-[var(--radius-control)] hover:bg-surface-2" aria-label="Close"><X className="size-5" aria-hidden /></D.Close>
        </div>
        {children}
      </D.Content>
    </D.Portal>
  );
}
export { Root as Sheet, Trigger as SheetTrigger, Close as SheetClose } from "@radix-ui/react-dialog";
