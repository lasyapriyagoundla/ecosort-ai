import * as D from "@radix-ui/react-dialog";
import { X } from "lucide-react";
import type { ReactNode } from "react";

export const Dialog = D.Root;
export const DialogTrigger = D.Trigger;
export const DialogClose = D.Close;

export function DialogContent({ title, children, wide }: { title: string; children: ReactNode; wide?: boolean }) {
  return (
    <D.Portal>
      <D.Overlay className="fixed inset-0 z-40 bg-black/50" style={{ animation: "overlay-in 150ms ease-out" }} />
      <D.Content
        aria-describedby={undefined}
        className={`fixed inset-x-0 bottom-0 z-50 max-h-[85vh] overflow-auto rounded-t-2xl border border-line bg-surface p-5 shadow-pop sm:inset-auto sm:left-1/2 sm:top-1/2 sm:-translate-x-1/2 sm:-translate-y-1/2 sm:rounded-2xl ${wide ? "sm:w-[min(64rem,calc(100vw-2rem))]" : "sm:w-[28rem]"}`}
      >
        <div className="mb-3 flex items-center justify-between">
          <D.Title className="text-lg font-semibold">{title}</D.Title>
          <D.Close className="grid size-11 place-items-center rounded-lg hover:bg-surface-2" aria-label="Close"><X className="size-5" aria-hidden /></D.Close>
        </div>
        {children}
      </D.Content>
    </D.Portal>
  );
}
