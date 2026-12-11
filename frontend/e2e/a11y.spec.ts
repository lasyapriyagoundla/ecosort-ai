import AxeBuilder from "@axe-core/playwright";
import { expect, test, type Page } from "@playwright/test";
import { loadDemo, open } from "./helpers";

/** WCAG 2.2 AA with axe: no serious or critical violation on any page, in either theme. */
const TAGS = ["wcag2a", "wcag2aa", "wcag21a", "wcag21aa", "wcag22aa"];
const ROUTES = ["/", "/check", "/review", "/cameras", "/history", "/dashboard", "/bins", "/model", "/how-it-works", "/missing-page"];

/** Collected over a whole test so one run lists every problem, not only the first. */
const found: string[] = [];
test.afterEach(() => {
  const all = found.splice(0);
  expect(all, "serious or critical axe violations").toEqual([]);
});

async function scan(page: Page, label: string) {
  await page.waitForTimeout(700); // let fonts, charts and the hero reveal settle
  const { violations } = await new AxeBuilder({ page }).withTags(TAGS).analyze();
  const bad = violations.filter((v) => v.impact === "serious" || v.impact === "critical");
  found.push(...bad.map((v) => `${label}: ${v.id} (${v.impact}) ${v.nodes.slice(0, 3).map((n) => n.target.join(" ")).join(" | ")}`));
}

for (const theme of ["light", "dark"] as const) {
  test(`axe: every page, ${theme} theme`, async ({ page }) => {
    await page.emulateMedia({ colorScheme: theme });
    await open(page, "/", theme);
    await loadDemo(page); // so Review, History, Cameras, Dashboard have real content
    for (const route of ROUTES) {
      await page.goto(`./#${route}`);
      await page.locator("main").waitFor();
      await scan(page, `${theme} ${route}`);
    }
    // A result page and the open dialogs
    await page.goto("./#/history");
    await page.getByTestId("history-row").first().click();
    await page.getByTestId("decision-banner").waitFor();
    await scan(page, `${theme} result`);
    await page.keyboard.press("Control+k");
    await page.getByRole("dialog").waitFor();
    await scan(page, `${theme} command palette`);
    await page.keyboard.press("Escape");
    await page.goto("./#/bins");
    await page.getByTestId("add-bin").click();
    await scan(page, `${theme} add-bin dialog`);
  });

  test(`axe: mobile 390 px, ${theme} theme`, async ({ page }) => {
    await page.setViewportSize({ width: 390, height: 844 });
    await page.emulateMedia({ colorScheme: theme });
    await open(page, "/", theme);
    await loadDemo(page);
    for (const route of ROUTES.slice(0, 9)) {
      await page.goto(`./#${route}`);
      await page.locator("main").waitFor();
      await scan(page, `${theme} mobile ${route}`);
    }
  });
}
