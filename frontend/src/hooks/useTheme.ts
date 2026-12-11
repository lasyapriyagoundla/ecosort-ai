import { useCallback, useEffect, useState } from "react";

export type ThemePref = "light" | "dark" | "system";
const KEY = "ecosort-theme";

const stored = (): ThemePref => {
  try {
    const v = localStorage.getItem(KEY);
    return v === "light" || v === "dark" || v === "system" ? v : "system";
  } catch {
    return "system";
  }
};
const systemDark = () => window.matchMedia("(prefers-color-scheme: dark)").matches;
const apply = (p: ThemePref) => document.documentElement.classList.toggle("dark", p === "dark" || (p === "system" && systemDark()));

/** Call once before the first render so there is no flash of the wrong theme. */
export function initTheme() {
  apply(stored());
}

export function useTheme() {
  const [pref, setPref] = useState<ThemePref>(stored);
  useEffect(() => {
    const mq = window.matchMedia("(prefers-color-scheme: dark)");
    const on = () => apply(pref);
    mq.addEventListener("change", on);
    return () => mq.removeEventListener("change", on);
  }, [pref]);
  const choose = useCallback((next: ThemePref) => {
    setPref(next);
    apply(next);
    try {
      localStorage.setItem(KEY, next);
    } catch {
      /* private mode: the choice just is not remembered */
    }
  }, []);
  return { pref, choose };
}
