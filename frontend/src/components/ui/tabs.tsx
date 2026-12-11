import * as T from "@radix-ui/react-tabs";
import type { ComponentProps } from "react";
import { cn } from "../../utils";

export const Tabs = T.Root;
export function TabsList({ className, ...rest }: ComponentProps<typeof T.List>) {
  return <T.List className={cn("inline-flex flex-wrap gap-1 rounded-xl bg-surface-2 p-1", className)} {...rest} />;
}
export function TabsTrigger({ className, ...rest }: ComponentProps<typeof T.Trigger>) {
  return (
    <T.Trigger
      className={cn("min-h-10 rounded-lg px-3 text-sm font-medium text-muted transition-colors duration-150 hover:text-ink data-[state=active]:bg-surface data-[state=active]:text-ink data-[state=active]:shadow-xs", className)}
      {...rest}
    />
  );
}
export const TabsContent = T.Content;
