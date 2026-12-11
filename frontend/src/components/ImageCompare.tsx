import { Maximize2, Minimize2 } from "lucide-react";
import { useEffect, useRef, useState } from "react";
import { cn } from "../utils";
import { Button } from "./ui/button";
import { Tooltip } from "./ui/tooltip";

export interface Box { id: number; x: number; y: number; w: number; h: number }
interface Props {
  before: string;          // plain photo
  after: string;           // result image
  beforeAlt: string;
  afterAlt: string;
  width: number;
  height: number;
  boxes?: Box[];
  showBoxes?: boolean;
  activeBox?: number | null;
  /** Reveal once from 100% to this value when first shown (skipped with reduced motion). */
  autoReveal?: number;
  rounded?: boolean;
  /** Small label pinned to the top-left corner of the image. */
  chip?: React.ReactNode;
  /** Above the fold: load first. */
  priority?: boolean;
  /** Crop both images to this CSS aspect ratio (for example "4 / 3") instead of the photo's own. */
  aspect?: string;
}

/** Before/after viewer. A transparent range input covers the image: it takes drag, touch and arrow keys. */
export function ImageCompare({ before, after, beforeAlt, afterAlt, width, height, boxes = [], showBoxes = false, activeBox = null, autoReveal, rounded = true, chip, priority, aspect }: Props) {
  const [reveal, setReveal] = useState(100);
  const [full, setFull] = useState(false);
  const user = useRef(false);

  useEffect(() => {
    if (autoReveal === undefined || window.matchMedia("(prefers-reduced-motion: reduce)").matches) return;
    const timer = window.setTimeout(() => {
      if (user.current) return;
      const t0 = performance.now();
      const step = (now: number) => {
        if (user.current) return;
        const k = Math.min(1, (now - t0) / 1100);
        setReveal(Math.round(100 - (100 - autoReveal) * (1 - (1 - k) ** 3)));
        if (k < 1) requestAnimationFrame(step);
      };
      requestAnimationFrame(step);
    }, 600);
    return () => window.clearTimeout(timer);
  }, [autoReveal]);

  useEffect(() => {
    if (!full) return;
    const on = (e: KeyboardEvent) => e.key === "Escape" && setFull(false);
    window.addEventListener("keydown", on);
    return () => window.removeEventListener("keydown", on);
  }, [full]);

  return (
    <div className={cn(full && "fixed inset-0 z-50 grid place-items-center bg-black/90 p-4")}>
      <div className={cn("relative overflow-hidden border border-line bg-surface-2 focus-within:ring-2 focus-within:ring-[var(--ring)]", rounded && "rounded-card", full ? "w-full max-w-[min(100%,calc((100vh-2rem)*16/9))]" : "")} style={{ aspectRatio: aspect && !full ? aspect : `${width} / ${height}` }}>
        <img src={before} alt={beforeAlt} width={width} height={height} className={cn("absolute inset-0 size-full", aspect && !full && "object-cover")} fetchPriority={priority ? "high" : undefined} />
        <img src={after} alt={afterAlt} width={width} height={height} className={cn("absolute inset-0 size-full", aspect && !full && "object-cover")} fetchPriority={priority ? "high" : undefined} style={{ clipPath: `inset(0 ${100 - reveal}% 0 0)` }} />
        {showBoxes && (
          <svg viewBox={`0 0 ${width} ${height}`} className="pointer-events-none absolute inset-0 size-full" style={{ clipPath: `inset(0 ${100 - reveal}% 0 0)` }} aria-hidden>
            {boxes.map((b) => {
              const on = b.id === activeBox;
              return <rect key={b.id} x={b.x} y={b.y} width={b.w} height={b.h} fill={on ? "rgb(255 214 10 / 0.22)" : "none"} stroke="#FFD60A" strokeWidth={on ? 6 : 2} vectorEffect="non-scaling-stroke" />;
            })}
          </svg>
        )}
        <div className="pointer-events-none absolute inset-y-0 w-0.5 bg-white shadow-[0_0_0_1px_rgb(0_0_0/0.4)]" style={{ left: `${reveal}%` }} aria-hidden />
        <span className="pointer-events-none absolute top-1/2 grid size-9 -translate-x-1/2 -translate-y-1/2 place-items-center rounded-full border border-black/20 bg-white text-xs font-bold text-black shadow-pop"
          style={{ left: `clamp(20px, ${reveal}%, calc(100% - 20px))` }} aria-hidden>⇆</span>
        <input id="slide" data-testid="slide" type="range" min={0} max={100} value={reveal} aria-label="Slide to compare the photo with the model result"
          onChange={(e) => { user.current = true; setReveal(Number(e.target.value)); }}
          className="absolute inset-0 size-full cursor-ew-resize opacity-0" />
        {chip && <div className="pointer-events-none absolute left-3 top-3">{chip}</div>}
        <div className="absolute right-2 top-2">
          <Tooltip label={full ? "Exit full screen (Esc)" : "Full screen"}>
            <Button variant="secondary" size="icon" className="size-10 bg-surface/90" aria-label={full ? "Exit full screen" : "View full screen"} onClick={() => setFull((f) => !f)}>
              {full ? <Minimize2 className="size-4" aria-hidden /> : <Maximize2 className="size-4" aria-hidden />}
            </Button>
          </Tooltip>
        </div>
      </div>
    </div>
  );
}
