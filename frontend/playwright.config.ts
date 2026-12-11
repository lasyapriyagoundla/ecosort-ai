import { defineConfig } from "@playwright/test";

/**
 * `npm run e2e` builds the site, serves it, and runs the tests against it.
 * Uses Playwright's Chromium (npx playwright install chromium). To use an installed browser instead:
 *   E2E_CHANNEL=msedge npm run e2e      (or chrome)
 */
export default defineConfig({
  testDir: "./e2e",
  timeout: 120_000,
  expect: { timeout: 15_000 },
  fullyParallel: true,
  workers: 2, // the in-browser model work is CPU heavy; more workers only make tests flaky
  retries: 0,
  reporter: [["list"]],
  use: {
    baseURL: "http://localhost:4173/",
    channel: process.env.E2E_CHANNEL || undefined,
    viewport: { width: 1280, height: 800 },
    trace: "retain-on-failure",
  },
  webServer: {
    command: "npm run build && npx vite preview --port 4173 --strictPort",
    url: "http://localhost:4173/",
    reuseExistingServer: true,
    timeout: 240_000,
  },
});
