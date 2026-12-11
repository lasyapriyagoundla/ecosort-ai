"""The real model: Mask2Former Swin-L, fold_0 checkpoint.

Inference is a line-by-line port of the training notebook (cell 6,
`predict_full_image_probs`) so that the deployed service reproduces the
locked-test scores (fold_0: mIoU 96.41%, non-organic IoU 92.75%):

  * ImageNet mean/std normalisation of RGB in [0, 1]
  * 512 x 512 sliding window, stride 320, over the 1152 x 648 input (6 tiles)
  * semantic probabilities = softmax(class logits, no null class) x sigmoid(mask logits)
  * overlapping tiles averaged, probabilities renormalised per pixel
  * horizontal-flip test-time augmentation, averaged with the unflipped pass

Modes (`INFERENCE_MODE`):
  accurate  sliding window + flip, as reported (1,332 ms per photo on a T4)
  standard  sliding window, no flip (659.5 ms on a T4), accuracy not measured yet
  fast      one 512 x 512 pass on the resized photo (117.1 ms on a T4), accuracy not measured yet

`ml/benchmark_modes.py` measures the accuracy of the two faster modes.

torch and transformers are imported lazily so the API image stays small.
"""

from __future__ import annotations

import json
import time
from pathlib import Path

import numpy as np

from .base import Prediction

IMAGENET_MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32)
IMAGENET_STD = np.array([0.229, 0.224, 0.225], dtype=np.float32)
CROP, STRIDE, NUM_CLASSES = 512, 320, 3
ID2LABEL = {0: "background", 1: "organic", 2: "non_organic"}
MODES = ("accurate", "standard", "fast")


def window_starts(length: int, crop: int = CROP, stride: int = STRIDE) -> list[int]:
    """Tile start positions, exactly as in the notebook."""
    starts = list(range(0, max(1, length - crop + 1), stride))
    if starts[-1] + crop < length:
        starts.append(length - crop)
    return starts


class Mask2FormerPredictor:
    name = "mask2former-swin-l"

    def __init__(self, checkpoint_dir: str | Path, device: str = "cuda", mode: str = "accurate") -> None:
        if mode not in MODES:
            raise ValueError(f"mode must be one of {MODES}")
        import torch
        from safetensors.torch import load_file
        from transformers import Mask2FormerConfig, Mask2FormerForUniversalSegmentation

        self.torch = torch
        self.mode = mode
        ckpt_dir = Path(checkpoint_dir)
        weights = ckpt_dir / "model.safetensors"
        if not weights.exists():
            raise FileNotFoundError(
                f"{weights} not found. Convert your .pt file first: "
                "python ml/convert_checkpoint.py --ckpt mask2former_swinl_fold_0_best.pt --out checkpoints/fold_0"
            )
        meta_path = ckpt_dir / "metadata.json"
        self.metadata = json.loads(meta_path.read_text()) if meta_path.exists() else {}
        self.version = f"fold_{self.metadata.get('fold', 0)}-v1"

        config_path = ckpt_dir / "config.json"
        if config_path.exists():
            config = Mask2FormerConfig.from_json_file(str(config_path))
        else:  # first start only: fetch the base config (a few KB) and keep it next to the weights
            config = Mask2FormerConfig.from_pretrained(
                self.metadata.get("model_id", "facebook/mask2former-swin-large-ade-semantic")
            )
        # Setting id2label also sets num_labels (3), as in training
        config.id2label = dict(ID2LABEL)
        config.label2id = {v: k for k, v in ID2LABEL.items()}
        if not config_path.exists():
            try:
                config.to_json_file(str(config_path))
            except OSError:
                pass  # read-only model folder: download again next start

        model = Mask2FormerForUniversalSegmentation(config)
        state = {k: v.float() for k, v in load_file(str(weights)).items()}
        missing, unexpected = model.load_state_dict(state, strict=False)
        # relative_position_index buffers are rebuilt by the model, never saved, so ignore them
        missing = [k for k in missing if not k.endswith("relative_position_index")]
        if missing or unexpected:
            raise RuntimeError(
                "Checkpoint does not match this transformers version "
                f"(missing {len(missing)} keys, e.g. {missing[:3]}; unexpected {len(unexpected)}, e.g. {unexpected[:3]}). "
                "The fold_0 weights use transformers 5.x names (encoder.swin.*): install transformers>=5,<6."
            )

        if device == "cuda" and not torch.cuda.is_available():
            device = "cpu"
        self.device = torch.device(device)
        self.use_amp = self.device.type == "cuda"
        self.model = model.to(self.device).eval()

    # ---- notebook port -------------------------------------------------
    def _normalize(self, tile: np.ndarray):
        x = (tile.astype(np.float32) / 255.0 - IMAGENET_MEAN) / IMAGENET_STD
        return self.torch.from_numpy(x.transpose(2, 0, 1).copy())

    def _semantic_probs(self, pixel_values, out_h: int, out_w: int):
        torch = self.torch
        import torch.nn.functional as F

        with torch.no_grad(), torch.autocast(device_type=self.device.type, dtype=torch.float16, enabled=self.use_amp):
            outputs = self.model(pixel_values=pixel_values)
            class_probs = F.softmax(outputs.class_queries_logits, dim=-1)[..., :-1]
            mask_probs = outputs.masks_queries_logits.sigmoid()
            sem = torch.einsum("bqc,bqhw->bchw", class_probs, mask_probs)
            sem = F.interpolate(sem, size=(out_h, out_w), mode="bilinear", align_corners=False)
        sem = sem.float()
        return sem / (sem.sum(dim=1, keepdim=True) + 1e-8)

    def _sliding_pass(self, rgb: np.ndarray) -> np.ndarray:
        torch = self.torch
        h, w = rgb.shape[:2]
        ys, xs = window_starts(h), window_starts(w)
        coords = [(y, x) for y in ys for x in xs]
        batch = torch.stack([self._normalize(rgb[y : y + CROP, x : x + CROP]) for y, x in coords]).to(self.device)
        tile_probs = self._semantic_probs(batch, CROP, CROP)
        acc = torch.zeros((NUM_CLASSES, h, w), dtype=torch.float32, device=self.device)
        cnt = torch.zeros((1, h, w), dtype=torch.float32, device=self.device)
        for k, (y, x) in enumerate(coords):
            acc[:, y : y + CROP, x : x + CROP] += tile_probs[k]
            cnt[:, y : y + CROP, x : x + CROP] += 1.0
        return (acc / cnt).cpu().numpy()

    def _fast_pass(self, rgb: np.ndarray) -> np.ndarray:
        import cv2

        h, w = rgb.shape[:2]
        small = cv2.resize(rgb, (CROP, CROP))
        probs = self._semantic_probs(self._normalize(small).unsqueeze(0).to(self.device), h, w)
        return probs[0].cpu().numpy()

    def predict_probs(self, rgb: np.ndarray) -> np.ndarray:
        if self.mode == "fast":
            return self._fast_pass(rgb).astype(np.float32)
        probs = self._sliding_pass(rgb)
        if self.mode == "accurate":
            flipped = self._sliding_pass(np.ascontiguousarray(rgb[:, ::-1, :]))
            probs = 0.5 * (probs + flipped[:, :, ::-1])
        return probs.astype(np.float32)

    # ---- Predictor interface ---------------------------------------------
    def predict(self, rgb: np.ndarray) -> Prediction:
        t0 = time.perf_counter()
        probs = self.predict_probs(rgb)
        if self.device.type == "cuda":
            self.torch.cuda.synchronize()
        t1 = time.perf_counter()
        mask = np.argmax(probs, axis=0).astype(np.uint8)
        return Prediction(
            mask=mask,
            probs_non_organic=probs[2],
            non_organic_p995=round(float(np.percentile(probs[2], 99.5)), 4),
            model_version=self.version,
            mode=self.mode,
            timings_ms={"model": round(1000 * (t1 - t0), 1)},
        )

    def info(self) -> dict:
        return {
            "backend": "mask2former",
            "name": self.name,
            "version": self.version,
            "mode": self.mode,
            "device": str(self.device),
            "checkpoint": {k: self.metadata.get(k) for k in ("fold", "best_epoch", "sha256", "transformers_version")},
        }
