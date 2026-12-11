"""Segmentation metrics, ported from the training notebook (cell 7).

Used by the locked-test reproduction check so the deployed code is scored with
exactly the same formulas as the reported results.
"""

from __future__ import annotations

import numpy as np

NUM_CLASSES = 3


def confusion_matrix(gt: np.ndarray, pred: np.ndarray) -> np.ndarray:
    """3 x 3 matrix, rows = ground truth, columns = prediction."""
    valid = (gt >= 0) & (gt < NUM_CLASSES)
    k = NUM_CLASSES * gt[valid].astype(np.int64) + pred[valid].astype(np.int64)
    return np.bincount(k, minlength=NUM_CLASSES**2).reshape(NUM_CLASSES, NUM_CLASSES)


def iou_per_class(cm: np.ndarray) -> np.ndarray:
    cm = cm.astype(np.float64)
    tp = np.diag(cm)
    fp = cm.sum(axis=0) - tp
    fn = cm.sum(axis=1) - tp
    denom = tp + fp + fn
    return np.where(denom > 0, tp / np.where(denom > 0, denom, 1), 1.0)


def summary(cm: np.ndarray) -> dict[str, float]:
    ious = iou_per_class(cm)
    cm = cm.astype(np.float64)
    tp2 = cm[2, 2]
    prec2 = tp2 / cm[:, 2].sum() if cm[:, 2].sum() else 0.0
    rec2 = tp2 / cm[2, :].sum() if cm[2, :].sum() else 0.0
    return {
        "pixel_acc": round(100.0 * np.trace(cm) / cm.sum(), 2),
        "mIoU_3class": round(100.0 * ious.mean(), 2),
        "IoU_bg": round(100.0 * ious[0], 2),
        "IoU_org": round(100.0 * ious[1], 2),
        "IoU_nonorg": round(100.0 * ious[2], 2),
        "Prec_nonorg": round(100.0 * prec2, 2),
        "Rec_nonorg": round(100.0 * rec2, 2),
    }
