"""Failure gallery for the README, from the notebook's own locked-test panels.

Each row: the photo, the expert answer, the model's answer (5-fold ensemble)
and the error map, cropped from test_evaluation/all_test_sample_panels.
Usage: python ml/tools/build_failure_gallery.py <results_dir> docs/images/failure_gallery.png
"""
import sys
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont

COLS = [(13, 181, 447, 425), (473, 181, 907, 425), (933, 181, 1367, 425), (1393, 181, 1827, 425)]
HEAD = ["Photo", "Expert answer (green organic, red non-organic)", "Model answer (same colours)",
        "Errors: red wrongly dry, blue missed dry, yellow other"]
CASES = [
    ("049", "Works: 3 large non-organic items (drawn as 2 pieces), non-organic IoU 98.17%."),
    ("058", "Crowded: 13 real items; the model drew 11 pieces, 5 of them false. Non-organic IoU 76.00%."),
    ("001", "Missed: one tiny 141-pixel item, nothing predicted. Small items are found 18% of the time."),
    ("022", "False alarm: clean organic bin, 6,316 px wrongly marked non-organic. Still flagged under the new rule."),
]


def font(size):
    for name in ("DejaVuSans.ttf", "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf"):
        try:
            return ImageFont.truetype(name, size)
        except OSError:
            continue
    return ImageFont.load_default()


def main(results: Path, out: Path) -> None:
    panels = results / "test_evaluation" / "all_test_sample_panels"
    w, h, pad, cap, head = 434, 244, 8, 34, 30
    canvas = Image.new("RGB", (4 * w + 5 * pad, head + len(CASES) * (h + cap + pad) + pad), "white")
    draw = ImageDraw.Draw(canvas)
    for i, text in enumerate(HEAD):
        draw.text((pad + i * (w + pad), 8), text, fill=(21, 32, 43), font=font(13))
    for r, (num, caption) in enumerate(CASES):
        panel = Image.open(next(panels.glob(f"test_{num}_*.png"))).convert("RGB")
        y = head + r * (h + cap + pad)
        for c, box in enumerate(COLS):
            canvas.paste(panel.crop(box), (pad + c * (w + pad), y))
        draw.text((pad, y + h + 7), caption, fill=(71, 84, 103), font=font(15))
    out.parent.mkdir(parents=True, exist_ok=True)
    canvas.save(out, optimize=True)
    print("wrote", out, canvas.size)


if __name__ == "__main__":
    main(Path(sys.argv[1]), Path(sys.argv[2]))
