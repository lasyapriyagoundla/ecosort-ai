import { expect, type Page } from "@playwright/test";

/** Open a hash route with a fixed theme ("light" | "dark"). */
export async function open(page: Page, route: string, theme: "light" | "dark" = "light") {
  await page.addInitScript((t) => localStorage.setItem("ecosort-theme", t), theme);
  await page.goto(`./#${route}`);
}

/** Load the 20 demo checks from the empty Dashboard and wait until they are all in. */
export async function loadDemo(page: Page) {
  await page.goto("./#/dashboard");
  await page.getByTestId("load-demo").click();
  await expect(page.getByTestId("stat-grid")).toContainText("20", { timeout: 120_000 });
  await expect(page.getByTestId("clear-demo")).toBeVisible();
}
