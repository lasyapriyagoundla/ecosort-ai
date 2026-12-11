import type { ComponentProps } from "react";
import { cn } from "../../utils";

export function Card({ className, ...rest }: ComponentProps<"section">) {
  return <section className={cn("rounded-card border border-line bg-surface p-5 shadow-xs", className)} {...rest} />;
}
