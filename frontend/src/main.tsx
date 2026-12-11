import { StrictMode } from "react";
import { createRoot } from "react-dom/client";
import { App } from "./App";
import { initTheme } from "./hooks/useTheme";
import "./index.css";

/** Old links look like #check/<id>; the router wants #/check/<id>. Rewrite them (also on later hash changes). */
function upgradeHash() {
  const h = window.location.hash;
  if (h.length > 1 && !h.startsWith("#/")) window.location.replace(`#/${h.slice(1) === "home" ? "" : h.slice(1)}`);
}
upgradeHash();
window.addEventListener("hashchange", upgradeHash);

initTheme();
createRoot(document.getElementById("root")!).render(
  <StrictMode>
    <App />
  </StrictMode>,
);
