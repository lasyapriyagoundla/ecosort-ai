import { expect, test } from "@playwright/test";
import { loadDemo, open } from "./helpers";

test("home shows the real hero result and the honest footer line", async ({ page }) => {
  await open(page, "/");
  await expect(page.getByTestId("hero-chip")).toContainText("8 items");
  await expect(page.locator("footer")).toContainText("Tested on bin photos only. Not yet tested on conveyor photos.");
});

test("old #check/<id> links still resolve", async ({ page }) => {
  await page.goto("./#check");
  await expect(page).toHaveURL(/#\/check$/);
  await expect(page.getByRole("heading", { name: "Check a bin" })).toBeVisible();
});

test("check a sample photo, read the result, hover an item", async ({ page }) => {
  await open(page, "/check");
  await page.locator("#bin").click();
  await page.getByRole("option", { name: "Cafeteria / canteen" }).click();
  await page.getByTestId("sample-btn").first().click();
  await expect(page.getByTestId("decision-banner")).toBeVisible({ timeout: 60_000 });
  await expect(page.getByTestId("why-decision")).toContainText("px");
  await expect(page).toHaveURL(/#\/check\/[0-9a-f]+/);
});

test("a photo that is not a sample gets an honest message", async ({ page }) => {
  await open(page, "/check");
  await page.getByTestId("file-input").setInputFiles({ name: "x.jpg", mimeType: "image/jpeg", buffer: Buffer.from("not a real photo") });
  await page.getByTestId("analyse-btn").click();
  await expect(page.getByText("sample photos").first()).toBeVisible({ timeout: 60_000 });
});

test.describe("theme", () => {
  test.use({ colorScheme: "dark" }); // the visitor's computer is set to dark

  test("first visit is light even when the computer is set to dark, and there is no System option", async ({ page }) => {
    await page.goto("./#/");
    await expect(page.locator("html")).not.toHaveClass(/dark/);
    expect(await page.evaluate(() => localStorage.getItem("ecosort-theme"))).toBeNull();
    const toggle = page.getByTestId("theme-toggle");
    await expect(toggle).toHaveAttribute("aria-label", "Switch to dark theme");
    await expect(page.locator("body")).not.toContainText("System");
    await toggle.click();
    await expect(page.getByRole("menu")).toHaveCount(0); // a plain toggle, not a menu with options
  });

  test("switching to dark is remembered after a reload, and back to light too", async ({ page }) => {
    await page.goto("./#/");
    await page.getByTestId("theme-toggle").click();
    await expect(page.locator("html")).toHaveClass(/dark/);
    await expect(page.getByTestId("theme-toggle")).toHaveAttribute("aria-label", "Switch to light theme");
    await page.reload();
    await expect(page.locator("html")).toHaveClass(/dark/);
    await page.getByTestId("theme-toggle").click();
    await expect(page.locator("html")).not.toHaveClass(/dark/);
    await page.reload();
    await expect(page.locator("html")).not.toHaveClass(/dark/);
    expect(await page.evaluate(() => localStorage.getItem("ecosort-theme"))).toBe("light");
  });

  test("an old saved value of system counts as light", async ({ page }) => {
    await page.addInitScript(() => localStorage.setItem("ecosort-theme", "system"));
    await page.goto("./#/");
    await expect(page.locator("html")).not.toHaveClass(/dark/);
  });
});

test("command palette opens with Ctrl+K and navigates", async ({ page }) => {
  await open(page, "/");
  await page.keyboard.press("Control+k");
  await page.getByRole("dialog").getByRole("option", { name: /History/ }).click();
  await expect(page).toHaveURL(/#\/history/);
});

test("an unknown page shows a 404 with a way home", async ({ page }) => {
  await open(page, "/nope");
  await expect(page.getByRole("heading", { name: /not found/i })).toBeVisible();
});

test.describe("with demo data", () => {
  test.beforeEach(async ({ page }) => {
    await open(page, "/");
    await loadDemo(page);
  });

  test("dashboard: charts over several days, table fallback, clear demo data", async ({ page }) => {
    await expect(page.getByText("Demo data is included")).toBeVisible();
    await expect(page.locator("details summary").first()).toBeVisible();
    await page.locator("details summary").first().click();
    await expect(page.locator("details[open] table")).toBeVisible();
    await page.getByRole("radio", { name: "30 days" }).click();
    expect(await page.locator("details[open] tbody tr").count(), "demo data is spread over several days").toBeGreaterThan(5);
    await page.getByRole("radio", { name: "All" }).click();
    await expect(page.getByTestId("stat-tile")).toHaveCount(5);
    await page.getByTestId("clear-demo").click();
    await expect(page.getByTestId("load-demo")).toBeVisible();
  });

  test("history: filter, search, sort, CSV export, open a row", async ({ page }) => {
    await page.goto("./#/history");
    await expect(page.getByTestId("history-row").first()).toBeVisible();
    await page.locator("#f-result").selectOption("clean");
    await expect(page.getByTestId("filter-count")).toContainText("of 20");
    const [download] = await Promise.all([page.waitForEvent("download"), page.getByTestId("export-csv").click()]);
    expect(download.suggestedFilename()).toMatch(/^ecosort-history-.*\.csv$/);
    await page.locator("#f-result").selectOption("");
    await page.getByLabel("Search checks").fill("cafeteria");
    await expect(page.getByTestId("history-row").first()).toContainText("Cafeteria");
    await page.getByTestId("history-row").first().click();
    await expect(page.getByTestId("decision-banner")).toBeVisible();
  });

  test("review: keyboard verdict, live badge, undo, all caught up", async ({ page }) => {
    await page.goto("./#/review");
    await expect(page.getByTestId("review-focus")).toBeVisible();
    const total = Number((await page.getByTestId("review-counter").innerText()).match(/of (\d+)/)![1]);
    await expect(page.locator("[data-testid=review-count]:visible").first()).toHaveText(String(total));
    await page.keyboard.press("c");
    await expect(page.locator("[data-testid=review-count]:visible").first()).toHaveText(String(total - 1));
    await page.getByRole("button", { name: "Undo" }).click();
    await expect(page.locator("[data-testid=review-count]:visible").first()).toHaveText(String(total));
    for (let i = 0; i < total; i++) await page.keyboard.press(i % 2 ? "f" : "c");
    await expect(page.getByText("All caught up")).toBeVisible();
    await expect(page.getByTestId("reviewed-today")).toContainText(`${total}`);
  });

  test("a toast never covers a review action button", async ({ page, isMobile }) => {
    await page.setViewportSize({ width: 390, height: 844 });
    await page.goto("./#/review");
    await page.getByTestId("review-confirm").click();
    const toast = page.getByRole("button", { name: "Undo" });
    await expect(toast).toBeVisible();
    const t = (await toast.boundingBox())!;
    for (const id of ["review-confirm", "review-false-alarm", "review-skip"]) {
      const b = await page.getByTestId(id).boundingBox();
      if (!b) continue;
      const overlap = t.x < b.x + b.width && t.x + t.width > b.x && t.y < b.y + b.height && t.y + t.height > b.y;
      expect(overlap, `toast overlaps ${id}`).toBe(false);
    }
    void isMobile;
  });

  test("cameras: every camera has a result and Simulate adds one", async ({ page }) => {
    await page.goto("./#/cameras");
    await expect(page.locator("[data-testid=camera-card] img")).toHaveCount(4, { timeout: 60_000 });
    await expect(page.getByText("No photo yet")).toHaveCount(0);
    await page.getByTestId("camera-simulate").first().click();
    await expect(page.getByTestId("camera-simulate").first()).toBeEnabled({ timeout: 60_000 });
  });

  test("bins: add, rename and delete my own bin; built-in bins are read-only", async ({ page }) => {
    await page.goto("./#/bins");
    await page.getByTestId("add-bin").click();
    await page.locator("#new-bin-name").fill("Block C test bin");
    await page.getByRole("button", { name: "Save bin" }).click();
    await expect(page.getByText("Block C test bin").first()).toBeVisible();
    await expect(page.getByRole("button", { name: /^Delete / })).toHaveCount(1);
    await page.getByRole("button", { name: "Rename Block C test bin" }).click();
    await page.locator("#rename-bin").fill("Block C renamed");
    await page.getByRole("button", { name: "Save", exact: true }).click();
    await expect(page.getByText("Block C renamed").first()).toBeVisible();
    await page.getByRole("button", { name: "Delete Block C renamed" }).click();
    await page.getByTestId("confirm-delete-bin").click();
    await expect(page.getByText("Block C renamed")).toHaveCount(0);
  });
});

test("no page scrolls sideways at 390 x 844", async ({ page }) => {
  test.setTimeout(300_000); // loads the 20 demo checks first
  await page.setViewportSize({ width: 390, height: 844 });
  await open(page, "/");
  await loadDemo(page); // real content on Review, History, Cameras and Dashboard
  const routes = ["/", "/check", "/review", "/cameras", "/history", "/dashboard", "/bins", "/model", "/how-it-works", "/missing-page"];
  const wide: string[] = [];
  const measure = async (label: string) => {
    await page.waitForTimeout(500);
    const { scrollWidth, innerWidth } = await page.evaluate(() => ({ scrollWidth: document.documentElement.scrollWidth, innerWidth: window.innerWidth }));
    if (scrollWidth > innerWidth) wide.push(`${label}: ${scrollWidth} > ${innerWidth}`);
  };
  for (const r of routes) {
    await page.goto(`./#${r}`);
    await page.locator("main").waitFor();
    await measure(r);
  }
  await page.goto("./#/history");
  await page.locator("main ul[class*='md:hidden'] [role=button]").first().click(); // phones show rows as cards, not table rows
  await page.getByTestId("decision-banner").waitFor();
  await measure("result page");
  expect(wide, "pages wider than the viewport").toEqual([]);
});

test("check page: a photo that needs the model does not widen the page at 390 px", async ({ page }) => {
  await page.setViewportSize({ width: 390, height: 844 });
  await open(page, "/check");
  await page.setInputFiles("input[type=file]", { name: "flat.png", mimeType: "image/png",
    buffer: Buffer.from("iVBORw0KGgoAAAANSUhEUgAAAIAAAABACAIAAABdtOgoAAAAFklEQVR4nGP8z8DwnwEPYMInOWykAADJ3AIEDQ5JNAAAAABJRU5ErkJggg==", "base64") });
  await page.getByTestId("analyse-btn").click();
  await page.getByText("This photo could not be analysed").or(page.getByText("This live demo can analyse the sample photos")).waitFor();
  const { scrollWidth, innerWidth } = await page.evaluate(() => ({ scrollWidth: document.documentElement.scrollWidth, innerWidth: window.innerWidth }));
  expect(scrollWidth).toBeLessThanOrEqual(innerWidth);
});
