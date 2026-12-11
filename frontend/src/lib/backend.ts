import { ApiBackend } from "./apiBackend";
import { LocalBackend } from "./localBackend";
import type { Backend } from "./types";

/**
 * VITE_API_BASE set (Docker build: "/api")  -> the FastAPI server does the work.
 * VITE_API_BASE empty (Vercel, GitHub Pages) -> everything runs in the visitor's browser.
 */
const apiBase = (import.meta.env.VITE_API_BASE as string | undefined)?.replace(/\/$/, "");
export const backend: Backend = apiBase ? new ApiBackend(apiBase) : new LocalBackend();
