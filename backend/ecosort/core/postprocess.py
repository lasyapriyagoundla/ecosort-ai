"""Turn a class mask into what people act on: shares, pieces, pick points, overlay.

Class ids follow the training notebook: 0 background, 1 organic (wet),
2 non-organic (dry). A "piece" is a connected group of non-organic pixels
(8-connectivity, the same as skimage `label(connectivity=2)` in the notebook)
with at least 20 pixels, the notebook's MIN_OBJ_PIXELS.
"""

from __future__ import annotations

import io
from dataclasses import asdict, dataclass

import cv2
import numpy as np
from PIL import Image
from scipy import ndimage

BACKGROUND, ORGANIC, NON_ORGANIC = 0, 1, 2
CLASS_NAMES = ("background", "organic", "non_organic")
MIN_PIECE_PX = 20
MAX_PIECES_REPORTED = 50

# Fixed project colours: grey background, green organic (wet), blue non-organic (dry)
COLOURS = {
    BACKGROUND: (120, 128, 140),
    ORGANIC: (34, 197, 94),
    NON_ORGANIC: (37, 99, 235),
}
_EIGHT_CONNECTED = np.ones((3, 3), dtype=bool)


@dataclass(frozen=True)
class Piece:
    id: int
    area_px: int
    share_of_photo_pct: float
    bbox: tuple[int, int, int, int]  # x, y, width, height in model-input pixels
    pick_point: tuple[int, int]  # x, y: the point deepest inside the piece
    mean_confidence: float | None = None

    def to_dict(self) -> dict:
        return asdict(self)


@dataclass(frozen=True)
class MaskSummary:
    width: int
    height: int
    shares_pct: dict[str, float]
    non_organic_px: int
    pieces: list[Piece]
    pieces_total: int  # may exceed len(pieces) when capped

    def to_dict(self) -> dict:
        data = asdict(self)
        data["pieces"] = [p.to_dict() for p in self.pieces]
        return data


def class_shares(mask: np.ndarray) -> dict[str, float]:
    counts = np.bincount(mask.ravel(), minlength=3)[:3]
    total = float(mask.size)
    return {name: round(100.0 * counts[i] / total, 3) for i, name in enumerate(CLASS_NAMES)}


def find_pieces(
    mask: np.ndarray,
    min_px: int = MIN_PIECE_PX,
    probs_non_organic: np.ndarray | None = None,
) -> list[Piece]:
    """Connected non-organic regions, largest first, with a robot-friendly pick point.

    The pick point is the pixel farthest from the piece's edge (distance
    transform maximum). For a gripper or suction cup this is safer than the
    centroid, which can fall outside an L- or ring-shaped item.
    """
    labels, n = ndimage.label(mask == NON_ORGANIC, structure=_EIGHT_CONNECTED)
    if n == 0:
        return []
    total = float(mask.size)
    slices = ndimage.find_objects(labels)
    found: list[tuple[int, int, tuple, tuple, float | None]] = []
    for idx, sl in enumerate(slices, start=1):
        if sl is None:
            continue
        region = labels[sl] == idx
        area = int(region.sum())
        if area < min_px:
            continue
        ys, xs = sl
        dist = ndimage.distance_transform_edt(np.pad(region, 1))[1:-1, 1:-1]
        py, px = np.unravel_index(int(np.argmax(dist)), dist.shape)
        conf = None
        if probs_non_organic is not None:
            conf = round(float(probs_non_organic[sl][region].mean()), 4)
        bbox = (int(xs.start), int(ys.start), int(xs.stop - xs.start), int(ys.stop - ys.start))
        found.append((area, idx, bbox, (int(xs.start + px), int(ys.start + py)), conf))
    found.sort(key=lambda item: (-item[0], item[2][1], item[2][0]))
    return [
        Piece(
            id=i,
            area_px=area,
            share_of_photo_pct=round(100.0 * area / total, 3),
            bbox=bbox,
            pick_point=pick,
            mean_confidence=conf,
        )
        for i, (area, _, bbox, pick, conf) in enumerate(found, start=1)
    ]


def summarize(mask: np.ndarray, probs_non_organic: np.ndarray | None = None) -> MaskSummary:
    if mask.ndim != 2 or mask.dtype != np.uint8:
        raise ValueError("mask must be a 2-D uint8 array of class ids")
    pieces = find_pieces(mask, probs_non_organic=probs_non_organic)
    return MaskSummary(
        width=int(mask.shape[1]),
        height=int(mask.shape[0]),
        shares_pct=class_shares(mask),
        non_organic_px=int((mask == NON_ORGANIC).sum()),
        pieces=pieces[:MAX_PIECES_REPORTED],
        pieces_total=len(pieces),
    )


def render_overlay(rgb: np.ndarray, mask: np.ndarray, pieces: list[Piece]) -> np.ndarray:
    """Colour organic lightly and non-organic strongly, then box and number each piece."""
    if rgb.shape[:2] != mask.shape:
        raise ValueError("photo and mask sizes differ")
    out = rgb.astype(np.float32).copy()
    for cls, alpha in ((ORGANIC, 0.3), (NON_ORGANIC, 0.65)):
        sel = mask == cls
        out[sel] = (1 - alpha) * out[sel] + alpha * np.array(COLOURS[cls], dtype=np.float32)
    out = out.clip(0, 255).astype(np.uint8)
    box_colour = (255, 214, 10)  # yellow boxes read well on both green and blue
    for p in pieces:
        x, y, w, h = p.bbox
        cv2.rectangle(out, (x - 3, y - 3), (x + w + 2, y + h + 2), box_colour, 2)
        label = str(p.id)
        (tw, th), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.6, 2)
        ly = max(y - 6, th + 4)
        cv2.rectangle(out, (x - 3, ly - th - 4), (x - 3 + tw + 6, ly + 2), box_colour, -1)
        cv2.putText(out, label, (x, ly - 1), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (21, 32, 43), 2, cv2.LINE_AA)
        cv2.circle(out, p.pick_point, 4, (255, 255, 255), -1)
        cv2.circle(out, p.pick_point, 4, (21, 32, 43), 1)
    return out


def encode_png(array: np.ndarray) -> bytes:
    buf = io.BytesIO()
    Image.fromarray(array).save(buf, format="PNG", compress_level=3)  # optimize=True costs ~0.5 s per overlay
    return buf.getvalue()


def decode_mask_png(data: bytes) -> np.ndarray:
    with Image.open(io.BytesIO(data)) as img:
        mask = np.asarray(img.convert("L"), dtype=np.uint8)
    if mask.max(initial=0) > 2:
        raise ValueError("mask PNG must hold class ids 0, 1 and 2 only")
    return mask
