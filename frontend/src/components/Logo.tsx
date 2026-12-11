import { Link } from "react-router-dom";
import { cn } from "../utils";

/** Locked logo, design A1. Paths are exactly those of public/brand/ecosort-mark.svg and ecosort-mark-small.svg;
 *  the colours come from CSS variables (--logo-*) so the badge follows the light and dark themes. */
const HEX = "M42.21 9.50Q50.00 5.00 57.79 9.50L81.18 23.00Q88.97 27.50 88.97 36.50L88.97 63.50Q88.97 72.50 81.18 77.00L57.79 90.50Q50.00 95.00 42.21 90.50L18.82 77.00Q11.03 72.50 11.03 63.50L11.03 36.50Q11.03 27.50 18.82 23.00Z";
const RING = "M44.80 16.50Q50.00 13.50 55.20 16.50L76.41 28.75Q81.61 31.75 81.61 37.75L81.61 62.25Q81.61 68.25 76.41 71.25L55.20 83.50Q50.00 86.50 44.80 83.50L23.59 71.25Q18.39 68.25 18.39 62.25L18.39 37.75Q18.39 31.75 23.59 28.75Z";
const E = "M67 31.5H35.5V68.5H67";
const LEAF = "M33 50C40.26 41.50 54.78 41.08 66 50C54.78 58.92 40.26 58.50 33 50Z";
const VEIN = "M37 50H62";

type Size = "sm" | "md" | "lg";
const BADGE: Record<Size, number> = { sm: 24, md: 32, lg: 56 };
const TEXT: Record<Size, string> = { sm: "text-[19px]", md: "text-[25px]", lg: "text-[44px]" };

export function LogoMark({ size = "sm", className }: { size?: Size; className?: string }) {
  const px = BADGE[size];
  const small = px < 32; // below 32 px the thin ring and vein disappear, so use the simplified badge
  return (
    <svg width={px} height={px} viewBox="0 0 100 100" aria-hidden focusable="false" className={cn("shrink-0", className)}>
      <path d={HEX} style={{ fill: "var(--logo-hex)" }} />
      {!small && <path d={RING} fill="none" strokeWidth="1.8" style={{ stroke: "var(--logo-ring)" }} />}
      <path d={E} fill="none" strokeWidth="10" strokeLinejoin="miter" style={{ stroke: "var(--logo-e)" }} />
      <path d={LEAF} style={{ fill: "var(--logo-leaf)" }} />
      {!small && <path d={VEIN} strokeWidth="1.8" strokeLinecap="round" style={{ stroke: "var(--logo-vein)" }} />}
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
