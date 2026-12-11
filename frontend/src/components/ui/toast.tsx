import { createContext, useCallback, useContext, useMemo, useRef, useState, type ReactNode } from "react";
import { X } from "lucide-react";
import { cn } from "../../utils";

interface ToastInput { text: string; tone?: "default" | "error"; action?: { label: string; run: () => void }; ms?: number }
interface ToastItem extends ToastInput { id: number }

const MAX_TOASTS = 3;
const Ctx = createContext<(t: ToastInput) => number>(() => 0);
export const useToast = () => useContext(Ctx);

export function ToastProvider({ children }: { children: ReactNode }) {
  const [items, setItems] = useState<ToastItem[]>([]);
  const next = useRef(1);
  const dismiss = useCallback((id: number) => setItems((l) => l.filter((t) => t.id !== id)), []);
  const push = useCallback((t: ToastInput) => {
    const id = next.current++;
    setItems((l) => [...l, { ...t, id }].slice(-MAX_TOASTS)); // a burst of verdicts must not bury the page
    window.setTimeout(() => dismiss(id), t.ms ?? 5000);
    return id;
  }, [dismiss]);
  const value = useMemo(() => push, [push]);
  return (
    <Ctx.Provider value={value}>
      {children}
      <div className="pointer-events-none fixed inset-x-0 top-16 z-[60] flex flex-col items-center gap-2 px-4 md:bottom-6 md:top-auto" role="status" aria-live="polite">
        {items.map((t) => (
          <div key={t.id} style={{ animation: "toast-in 180ms ease-out" }}
            className={cn("pointer-events-auto flex min-h-11 max-w-md items-center gap-3 rounded-xl border px-4 py-2 text-sm shadow-pop",
              t.tone === "error" ? "border-[var(--bad-fg)] bg-[var(--bad-bg)] text-[var(--bad-fg)]" : "border-line bg-surface text-ink")}>
            <span>{t.text}</span>
            {t.action && (
              <button className="min-h-11 rounded-md px-2 font-semibold text-brand-text underline" onClick={() => { t.action?.run(); dismiss(t.id); }}>{t.action.label}</button>
            )}
            <button className="grid size-11 place-items-center rounded-md hover:bg-surface-2" aria-label="Dismiss" onClick={() => dismiss(t.id)}><X className="size-4" aria-hidden /></button>
          </div>
        ))}
      </div>
    </Ctx.Provider>
  );
}
