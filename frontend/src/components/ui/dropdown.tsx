import * as M from "@radix-ui/react-dropdown-menu";
import type { ComponentProps } from "react";
import { cn } from "../../utils";

export const DropdownMenu = M.Root;
export const DropdownMenuTrigger = M.Trigger;
export function DropdownMenuContent({ className, ...rest }: ComponentProps<typeof M.Content>) {
  return (
    <M.Portal>
      <M.Content sideOffset={8} align="end" className={cn("z-50 min-w-52 rounded-card border border-line bg-surface p-1.5 shadow-pop", className)} {...rest} />
    </M.Portal>
  );
}
export function DropdownMenuItem({ className, ...rest }: ComponentProps<typeof M.Item>) {
  return <M.Item className={cn("flex min-h-10 cursor-pointer items-center gap-2.5 rounded-[8px] px-3 text-sm outline-none data-[highlighted]:bg-surface-2", className)} {...rest} />;
}
export const DropdownMenuLabel = ({ className, ...rest }: ComponentProps<typeof M.Label>) => <M.Label className={cn("px-3 py-1.5 text-xs font-medium text-muted", className)} {...rest} />;
export const DropdownMenuSeparator = () => <M.Separator className="my-1 h-px bg-line" />;
