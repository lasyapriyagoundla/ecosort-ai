"""Record the README demo video with a headless browser.

    python scripts/record_demo.py --base https://<your-site>.vercel.app      # the live site
    python scripts/record_demo.py --base http://localhost:8080              # the Docker stack
    python scripts/record_demo.py --base http://localhost:5173 --channel msedge   # npm run dev, using an installed browser

Writes <out>.webm, <out>.mp4 and a short <out>.gif. ffmpeg comes from the imageio-ffmpeg pip package,
so no system ffmpeg is needed.
Needs: pip install playwright imageio-ffmpeg && playwright install chromium
"""

from __future__ import annotations

import argparse
import shutil
import subprocess
import tempfile
import time
from pathlib import Path

from playwright.sync_api import Page, sync_playwright


def pause(seconds: float) -> None:
    time.sleep(seconds)


def slide(page: Page, values: list[int]) -> None:
    for v in values:
        page.eval_on_selector(  # React tracks the value setter, so use the native one, then fire a bubbling event
            "[data-testid=slide]",
            "(el, v) => { Object.getOwnPropertyDescriptor(HTMLInputElement.prototype, 'value').set.call(el, String(v));"
            " el.dispatchEvent(new Event('input', { bubbles: true })); }",
            v,
        )
        pause(0.04)


def run(base: str, out: Path, channel: str | None) -> None:
    out.parent.mkdir(parents=True, exist_ok=True)
    tmp = Path(tempfile.mkdtemp())
    with sync_playwright() as p:
        browser = p.chromium.launch(channel=channel) if channel else p.chromium.launch()
        ctx = browser.new_context(viewport={"width": 1280, "height": 720}, record_video_dir=str(tmp),
                                  record_video_size={"width": 1280, "height": 720})
        page = ctx.new_page()
        page.goto(f"{base}/#/check")
        page.wait_for_selector("[data-testid=sample-btn]")
        pause(2.5)
        page.click("#bin")
        page.get_by_role("option", name="Cafeteria / canteen").click()
        pause(0.8)
        page.locator("[data-testid=sample-btn]").nth(2).click()
        page.wait_for_selector("[data-testid=slide]", state="attached", timeout=60_000)
        pause(2.5)
        slide(page, list(range(100, -1, -2)))
        pause(0.8)
        slide(page, list(range(0, 101, 2)))
        pause(1.2)
        page.mouse.wheel(0, 500)
        pause(2.5)

        # Cameras: on a first visit each camera takes one demo photo by itself (browser mode).
        page.goto(f"{base}/#/cameras")
        page.wait_for_selector("[data-testid=camera-card]")
        page.wait_for_function("document.querySelectorAll('[data-testid=camera-card] img').length >= 4", timeout=60_000)
        pause(2.0)
        for i in (3, 1):
            button = page.locator("[data-testid=camera-simulate]").nth(i)
            button.click()
            page.wait_for_function("(i) => !document.querySelectorAll('[data-testid=camera-simulate]')[i].disabled", arg=i, timeout=60_000)
            pause(1.5)

        # Review: focus mode, one photo at a time, with the keyboard shortcuts.
        page.goto(f"{base}/#/review")
        page.wait_for_selector("main h1")
        pause(2.0)
        if page.locator("[data-testid=review-focus]").count():
            for key in ("c", "f"):
                if not page.locator("[data-testid=review-focus]").count():
                    break
                page.keyboard.press(key)
                pause(1.4)
        pause(1.0)

        page.goto(f"{base}/#/dashboard")
        page.wait_for_selector("[data-testid=stat-tile], [data-testid=load-demo]")
        pause(3.5)
        page.goto(f"{base}/#/model")
        page.wait_for_selector("[data-testid=stat-tile]")
        pause(2.5)
        page.mouse.wheel(0, 400)
        pause(2.5)
        video = page.video.path() if page.video else None
        ctx.close()
        browser.close()

    webm = out.with_suffix(".webm")
    shutil.move(video, webm)
    print("wrote", webm)
    import imageio_ffmpeg

    ffmpeg = imageio_ffmpeg.get_ffmpeg_exe()
    mp4, gif = out.with_suffix(".mp4"), out.with_suffix(".gif")
    subprocess.run([ffmpeg, "-y", "-loglevel", "error", "-i", str(webm), "-c:v", "libx264", "-preset", "veryfast",
                    "-crf", "26", "-pix_fmt", "yuv420p", "-movflags", "+faststart", str(mp4)], check=True)
    subprocess.run([ffmpeg, "-y", "-loglevel", "error", "-i", str(webm), "-t", "16",
                    "-vf", "fps=8,scale=760:-1:flags=lanczos,split[a][b];[a]palettegen=max_colors=96[p];[b][p]paletteuse",
                    str(gif)], check=True)
    print("wrote", mp4, "and", gif)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--base", default="http://localhost:8080")
    ap.add_argument("--out", default="docs/demo/ecosort-demo", type=Path)
    ap.add_argument("--channel", help="use an installed browser instead of the bundled Chromium, e.g. msedge or chrome")
    a = ap.parse_args()
    run(a.base.rstrip("/"), a.out, a.channel)
