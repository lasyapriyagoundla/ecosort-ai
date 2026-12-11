import { useCallback, useState } from "react";

export type ThemePref = "light" | "dark";
const KEY = "ecosort-theme";

/** Light unless the visitor chose Dark. The computer's own colour setting is deliberately ignored; an old "system" value counts as light. */
const stored = (): ThemePref => {
  try {
    return localStorage.getItem(KEY) === "dark" ? "dark" : "light";
  } catch {
    return "light";
  }
};
const apply = (p: ThemePref) => {
  document.documentElement.classList.toggle("dark", p === "dark");
  document.querySelector('meta[name="theme-color"]')?.setAttribute("content", p === "dark" ? "#12100e" : "#f7f3ec");
};

/** Call once before the first render (index.html also sets the class earlier, so there is no flash of the wrong theme). */
export function initTheme() {
  apply(stored());
}

export function useTheme() {
  const [pref, setPref] = useState<ThemePref>(stored);
  const choose = useCallback((next: ThemePref) => {
    setPref(next);
    apply(next);
    try {
      localStorage.setItem(KEY, next);
    } catch {
      /* private mode: the choice just is not remembered */
    }
  }, []);
  const toggle = useCallback(() => choose(pref === "dark" ? "light" : "dark"), [choose, pref]);
  return { pref, choose, toggle };
}
