"""Image decoding and resizing, identical to the training notebook.

Training resized every photo to 1152 x 648 with cv2.INTER_AREA and fed RGB
pixels to the model. The deployed service must do exactly the same, otherwise
the locked-test scores no longer describe what the service does.
"""

from __future__ import annotations

import io

import cv2
import numpy as np
from PIL import Image, ImageOps, UnidentifiedImageError

MODEL_W, MODEL_H = 1152, 648
MODEL_ASPECT = MODEL_W / MODEL_H
MIN_SIDE_PX = 64
ASPECT_TOLERANCE = 0.10  # warn when a photo is more than 10% off 16:9

Image.MAX_IMAGE_PIXELS = 60_000_000  # refuse decompression bombs


class InvalidImage(ValueError):
    """The uploaded bytes are not a usable photo."""


def decode_image(data: bytes) -> np.ndarray:
    """Decode JPEG/PNG/WebP bytes into an RGB uint8 array (H, W, 3).

    Phone photos carry their rotation in EXIF, so it is applied first.
    """
    if not data:
        raise InvalidImage("The file is empty.")
    try:
        with Image.open(io.BytesIO(data)) as img:
            img = ImageOps.exif_transpose(img)
            rgb = np.asarray(img.convert("RGB"), dtype=np.uint8)
    except (UnidentifiedImageError, OSError, Image.DecompressionBombError) as exc:
        raise InvalidImage("The file is not a readable JPEG, PNG or WebP photo.") from exc
    h, w = rgb.shape[:2]
    if min(h, w) < MIN_SIDE_PX:
        raise InvalidImage(f"The photo is too small ({w} x {h}); each side needs {MIN_SIDE_PX} px or more.")
    return rgb


def aspect_warning(rgb: np.ndarray) -> bool:
    """True when the photo is not close to 16:9 and will be stretched.

    The model was trained on 16:9 photos resized without padding, so the
    service resizes the same way. Very different shapes are flagged so the
    result can be read with care.
    """
    h, w = rgb.shape[:2]
    return abs((w / h) / MODEL_ASPECT - 1.0) > ASPECT_TOLERANCE


def to_model_input(rgb: np.ndarray) -> np.ndarray:
    """Resize to the training resolution (1152 x 648) with INTER_AREA."""
    if rgb.shape[:2] == (MODEL_H, MODEL_W):
        return np.ascontiguousarray(rgb)
    return cv2.resize(rgb, (MODEL_W, MODEL_H), interpolation=cv2.INTER_AREA)


def encode_jpeg(rgb: np.ndarray, quality: int = 90) -> bytes:
    buf = io.BytesIO()
    Image.fromarray(rgb).save(buf, format="JPEG", quality=quality)
    return buf.getvalue()

