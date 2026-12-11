/// <reference types="vitest/config" />
import tailwindcss from "@tailwindcss/vite";
import react from "@vitejs/plugin-react";
import { defineConfig, loadEnv } from "vite";

const ISOLATION = { "Cross-Origin-Opener-Policy": "same-origin", "Cross-Origin-Embedder-Policy": "require-corp" };

/** Social cards need an absolute image URL. Set VITE_SITE_URL (for example https://ecosort.vercel.app/) when building. */
export default defineConfig(({ mode }) => {
  const site = loadEnv(mode, ".", "VITE_").VITE_SITE_URL ?? "";
  const siteUrl = site && !site.endsWith("/") ? `${site}/` : site;
  return {
  base: "./", // works at any path: Vercel, GitHub Pages, or behind nginx
  // Cross-origin isolation lets ONNX Runtime use several WebAssembly threads. Same headers as vercel.json.
  server: { headers: ISOLATION, proxy: { "/api": { target: "http://localhost:8000", rewrite: (p) => p.replace(/^\/api/, "") } } },
  preview: { headers: ISOLATION },
  worker: { format: "es" as const },
  plugins: [react(), tailwindcss(), { name: "site-url", transformIndexHtml: (html: string) => siteUrl ? html.replaceAll("%SITE_URL%", siteUrl) : html.split("\n").filter((l) => !l.includes("%SITE_URL%")).join("\n") }],
  test: { environment: "node", include: ["src/**/*.test.ts"] },
  };
});
