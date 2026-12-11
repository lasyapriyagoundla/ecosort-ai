"""Unit tests for the parts that decide what a person is told. No web stack needed."""

from __future__ import annotations

import io
from pathlib import Path

import numpy as np
import pytest
from PIL import Image

from ecosort.core import metrics
from ecosort.core.decision import ContaminationRule, Decision, advice
from ecosort.core.pipeline import run_check
from ecosort.core.postprocess import (
    NON_ORGANIC,
    ORGANIC,
    class_shares,
    decode_mask_png,
    encode_png,
    find_pieces,
    render_overlay,
    summarize,
)
from ecosort.core.preprocess import (
    MODEL_H,
    MODEL_W,
    InvalidImage,
    aspect_warning,
    decode_image,
    to_model_input,
)
from ecosort.inference.mask2former import window_starts
from ecosort.inference.replay import ReplayPredictor
from ecosort.inference.stub import StubPredictor

ROOT = Path(__file__).resolve().parents[2]
SAMPLES = ROOT / "demo" / "samples"


def png_bytes(array: np.ndarray) -> bytes:
    buf = io.BytesIO()
    Image.fromarray(array).save(buf, format="PNG")
    return buf.getvalue()


# ---------------------------------------------------------------- decision rule
@pytest.mark.parametrize(
    ("px", "expected"),
    [(0, Decision.CLEAN), (19, Decision.CLEAN), (20, Decision.NEEDS_REVIEW), (449, Decision.NEEDS_REVIEW),
     (450, Decision.CONTAMINATED), (100_000, Decision.CONTAMINATED)],
)
def test_rule_boundaries(px, expected):
    assert ContaminationRule().decide(px) is expected


def test_rule_rejects_bad_thresholds():
    with pytest.raises(ValueError):
        ContaminationRule(clean_below_px=500, flag_at_px=450)


def test_advice_counts_items():
    assert "1 marked non-organic item " in advice(Decision.CONTAMINATED, 1)
    assert "3 marked non-organic items" in advice(Decision.CONTAMINATED, 3)


# ---------------------------------------------------------------- post-processing
def test_pieces_ignore_specks_and_sort_by_size():
    mask = np.zeros((100, 200), dtype=np.uint8)
    mask[10:20, 10:20] = NON_ORGANIC  # 100 px
    mask[50:80, 100:150] = NON_ORGANIC  # 1500 px
    mask[90:94, 190:194] = NON_ORGANIC  # 16 px: below the 20 px minimum
    pieces = find_pieces(mask)
    assert [p.area_px for p in pieces] == [1500, 100]
    assert pieces[0].id == 1 and pieces[0].bbox == (100, 50, 50, 30)


def test_diagonal_pixels_join_one_piece():
    """8-connectivity, like skimage label(connectivity=2) in the notebook."""
    mask = np.zeros((40, 40), dtype=np.uint8)
    mask[5:15, 5:15] = NON_ORGANIC
    mask[15:25, 15:25] = NON_ORGANIC  # touches the first block only at a corner
    assert len(find_pieces(mask)) == 1


def test_pick_point_is_inside_a_ring_shaped_piece():
    mask = np.zeros((60, 60), dtype=np.uint8)
    mask[10:50, 10:50] = NON_ORGANIC
    mask[18:42, 18:42] = 0  # hollow centre: the centroid would miss the item
    (piece,) = find_pieces(mask)
    x, y = piece.pick_point
    assert mask[y, x] == NON_ORGANIC


def test_shares_add_up():
    mask = np.zeros((10, 10), dtype=np.uint8)
    mask[:5] = ORGANIC
    mask[0, 0] = NON_ORGANIC
    shares = class_shares(mask)
    assert shares == {"background": 50.0, "organic": 49.0, "non_organic": 1.0}
    assert sum(shares.values()) == pytest.approx(100.0)


def test_mask_png_round_trip():
    mask = np.random.default_rng(0).integers(0, 3, size=(36, 64), dtype=np.uint8)
    assert np.array_equal(decode_mask_png(encode_png(mask)), mask)


def test_overlay_keeps_size():
    rgb = np.zeros((MODEL_H, MODEL_W, 3), dtype=np.uint8)
    mask = np.zeros((MODEL_H, MODEL_W), dtype=np.uint8)
    mask[100:200, 100:300] = NON_ORGANIC
    out = render_overlay(rgb, mask, summarize(mask).pieces)
    assert out.shape == rgb.shape and out.dtype == np.uint8


# ---------------------------------------------------------------- preprocessing
def test_resize_matches_training_resolution():
    rgb = np.zeros((1080, 1920, 3), dtype=np.uint8)
    assert to_model_input(rgb).shape == (MODEL_H, MODEL_W, 3)
    assert not aspect_warning(rgb)
    assert aspect_warning(np.zeros((1200, 1600, 3), dtype=np.uint8))  # 4:3 phone photo


def test_exif_rotation_is_applied():
    img = Image.new("RGB", (160, 90), "white")
    exif = img.getexif()
    exif[0x0112] = 6  # rotate 90 degrees
    buf = io.BytesIO()
    img.save(buf, format="JPEG", exif=exif.tobytes())
    assert decode_image(buf.getvalue()).shape[:2] == (160, 90)


@pytest.mark.parametrize("data", [b"", b"not an image", png_bytes(np.zeros((10, 10, 3), dtype=np.uint8))])
def test_bad_uploads_are_refused(data):
    with pytest.raises(InvalidImage):
        decode_image(data)


# ---------------------------------------------------------------- model port
def test_sliding_window_matches_notebook():
    """6 tiles of 512 px over 1152 x 648, as in the notebook."""
    assert window_starts(MODEL_H) == [0, 136]
    assert window_starts(MODEL_W) == [0, 320, 640]


def test_metrics_match_hand_computation():
    gt = np.array([[0, 1, 2, 2]])
    pred = np.array([[0, 1, 2, 1]])
    cm = metrics.confusion_matrix(gt, pred)
    s = metrics.summary(cm)
    assert s["IoU_nonorg"] == 50.0  # tp 1, fn 1, fp 0
    assert s["IoU_org"] == 50.0  # tp 1, fp 1
    assert s["IoU_bg"] == 100.0


# ---------------------------------------------------------------- end to end, no web stack
def test_pipeline_with_stub_model():
    rgb = np.zeros((648, 1152, 3), dtype=np.uint8)
    rgb[100:200, 100:400] = (20, 40, 230)  # blue patch -> "non-organic" in the stub
    out = run_check(png_bytes(rgb), StubPredictor(), ContaminationRule())
    assert out.decision is Decision.CONTAMINATED
    assert out.summary.pieces_total == 1
    assert out.summary.non_organic_px == 100 * 300
    assert out.overlay_png[:8] == b"\x89PNG\r\n\x1a\n"


@pytest.mark.skipif(not (SAMPLES / "manifest.json").exists(), reason="demo samples not built")
def test_replay_returns_the_saved_model_prediction():
    replay = ReplayPredictor(SAMPLES)
    for sample in replay.samples[:10]:
        data = (SAMPLES / sample["photo"]).read_bytes()
        out = run_check(data, replay, ContaminationRule())
        saved = np.asarray(Image.open(SAMPLES / sample["mask"]))
        assert out.summary.non_organic_px == int((saved == NON_ORGANIC).sum())


@pytest.mark.skipif(not (SAMPLES / "manifest.json").exists(), reason="demo samples not built")
def test_replay_refuses_unknown_photos():
    from ecosort.inference.base import UnknownImage

    noise = np.random.default_rng(1).integers(0, 255, size=(648, 1152, 3), dtype=np.uint8)
    with pytest.raises(UnknownImage):
        ReplayPredictor(SAMPLES).predict(noise)


@pytest.mark.skipif(not (SAMPLES / "manifest.json").exists(), reason="demo samples not built")
def test_tuned_rule_reproduces_locked_test_counts():
    """The numbers quoted in decision.py, recomputed from the saved predictions."""
    replay = ReplayPredictor(SAMPLES)
    rule = ContaminationRule()
    flagged_dirty = flagged_clean = review = clean_organic = dirty = 0
    for s in replay.samples:
        mask = np.asarray(Image.open(SAMPLES / s["mask"]))
        d = rule.decide(int((mask == NON_ORGANIC).sum()))
        review += d is Decision.NEEDS_REVIEW
        if s["truth_has_non_organic"]:
            dirty += 1
            flagged_dirty += d is Decision.CONTAMINATED
        elif s["img_type"] == "pure_organic":
            clean_organic += 1
            flagged_clean += d is Decision.CONTAMINATED
    assert (flagged_dirty, dirty) == (47, 48)
    assert (flagged_clean, clean_organic) == (4, 18)
    assert review == 3
