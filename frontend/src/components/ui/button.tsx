import { Slot } from "@radix-ui/react-slot";
import { cva, type VariantProps } from "class-variance-authority";
import { Loader2 } from "lucide-react";
import type { ButtonHTMLAttributes } from "react";
import { Link, type LinkProps } from "react-router-dom";
import { cn } from "../../utils";

const variants = cva(
  "inline-flex items-center justify-center gap-2 rounded-[var(--radius-control)] font-medium whitespace-nowrap transition-colors duration-150 disabled:pointer-events-none aria-busy:cursor-progress",
  {
    variants: {
      variant: {
        primary: "bg-ink text-bg hover:opacity-90 disabled:border disabled:border-line disabled:bg-surface-2 disabled:text-muted aria-busy:disabled:border-0 aria-busy:disabled:bg-ink aria-busy:disabled:text-bg",
        secondary: "border border-line bg-surface text-ink shadow-xs hover:bg-surface-2 disabled:text-muted",
        ghost: "text-ink hover:bg-surface-2 disabled:text-muted",
        destructive: "bg-[var(--bad-dot)] text-[var(--brand-ink)] hover:opacity-90 disabled:opacity-60",
      },
      size: { sm: "min-h-9 px-3 text-sm", md: "min-h-11 px-4 text-sm", lg: "min-h-12 px-6 text-base", icon: "size-11" },
    },
    defaultVariants: { variant: "primary", size: "md" },
  },
);

interface Props extends ButtonHTMLAttributes<HTMLButtonElement>, VariantProps<typeof variants> {
  loading?: boolean;
  asChild?: boolean;
}

export function Button({ className, variant, size, loading, asChild, disabled, children, ...rest }: Props) {
  const Comp = asChild ? Slot : "button";
  return (
    <Comp className={cn(variants({ variant, size }), className)} disabled={disabled || loading} aria-busy={loading || undefined} {...rest}>
      {asChild ? children : (<>{loading && <Loader2 className="size-4 animate-spin" aria-hidden />}{children}</>)}
    </Comp>
  );
}

/** Router link styled like a button. */
export function ButtonLink({ className, variant, size, ...rest }: LinkProps & VariantProps<typeof variants>) {
  return <Link className={cn(variants({ variant, size }), className)} {...rest} />;
}
