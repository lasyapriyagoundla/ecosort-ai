"""The deployed model must reproduce the reported locked-test score.

Skipped unless both the dataset and the converted checkpoint are present:

    ECOSORT_DATA_DIR=/path/to/dataset pytest -m gpu
"""

from __future__ import annotations

import os
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]
CHECKPOINT = Path(os.environ.get("CHECKPOINT_DIR", ROOT / "checkpoints" / "fold_0"))
DATA = os.environ.get("ECOSORT_DATA_DIR")

pytestmark = [
    pytest.mark.gpu,
    pytest.mark.skipif(not DATA, reason="set ECOSORT_DATA_DIR to the dataset root"),
    pytest.mark.skipif(not (CHECKPOINT / "model.safetensors").exists(), reason="converted checkpoint not found"),
]


def test_fold0_locked_test_score():
    pytest.importorskip("torch")
    sys.path.insert(0, str(ROOT / "ml"))
    from reproduce_locked_test import EXPECTED, TOLERANCE, run

    scores = run(Path(DATA), CHECKPOINT, "accurate", os.environ.get("DEVICE", "cuda"))
    for key, want in EXPECTED["accurate"].items():
        assert abs(scores[key] - want) <= TOLERANCE, f"{key}: got {scores[key]}, reported {want}"
