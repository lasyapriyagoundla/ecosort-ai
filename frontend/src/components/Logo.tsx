import { Link } from "react-router-dom";
import { cn } from "../utils";

/** Locked logo, design E "Sprout e". Paths are exactly those of public/brand/ecosort-mark.svg (and ecosort-mark-small.svg
 *  for the simplified badge: no crossbar or nodes); the colours come from CSS variables (--logo-*) so the badge follows the
 *  light and dark themes (ecosort-mark.svg on light, ecosort-mark-dark.svg on dark). */
const E = "M27 52H72C72 34 62 24 49 24C34 24 24 36 24 52C24 68 35 78 50 78C58 78 64 75 68 70";
const LEAF = "M66 72C70 59 80 55 90 57C88 70 78 77 66 72Z";
const BAR = "M33 52H64";

type Size = "sm" | "md" | "lg";
const BADGE: Record<Size, number> = { sm: 24, md: 32, lg: 56 };
const TEXT: Record<Size, string> = { sm: "text-[19px]", md: "text-[25px]", lg: "text-[44px]" };

export function LogoMark({ size = "sm", className }: { size?: Size; className?: string }) {
  const px = BADGE[size];
  const small = px <= 32; // at 32 px and below the thin crossbar and nodes disappear, so use the simplified badge
  return (
    <svg width={px} height={px} viewBox="0 0 100 100" aria-hidden focusable="false" className={cn("shrink-0", className)}>
      <rect x="4" y="4" width="92" height="92" rx="24" style={{ fill: "var(--logo-tile)" }} />
      <path d={E} fill="none" strokeWidth="13" strokeLinecap="round" strokeLinejoin="round" style={{ stroke: "var(--logo-e)" }} />
      <path d={LEAF} style={{ fill: "var(--logo-leaf)" }} />
      {!small && (
        <>
          <path d={BAR} strokeWidth="3.4" strokeLinecap="round" style={{ stroke: "var(--logo-bar)" }} />
          <circle cx="64" cy="52" r="3.4" style={{ fill: "var(--logo-leaf)" }} />
          <circle cx="33" cy="52" r="3.4" style={{ fill: "var(--logo-leaf)" }} />
        </>
      )}
    </svg>
  );
}

export function Logo({ size = "sm", showWordmark = true, link = true, className }: { size?: Size; showWordmark?: boolean; link?: boolean; className?: string }) {
  const inner = (
    <>
      <LogoMark size={size} />
      {showWordmark && (
        <span className={cn("font-bold leading-none tracking-[-0.04em]", TEXT[size])}>EcoSort <span className="text-accent-text">AI</span></span>
      )}
    </>
  );
  const cls = cn("inline-flex min-h-11 items-center gap-2 text-ink", className);
  // A link (to the home page) by default. The command palette passes link={false}: a link inside a dialog header is out of place.
  return link
    ? <Link to="/" className={cls} aria-label="EcoSort AI home">{inner}</Link>
    : <span className={cls} role="img" aria-label="EcoSort AI">{inner}</span>;
}
