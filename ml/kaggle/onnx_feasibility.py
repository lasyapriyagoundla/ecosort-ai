# %% [markdown]
# # EcoSort AI: can fold_0 run in a web browser?
#
# This notebook does **no training**. It loads your trained `mask2former_swinl_fold_0_best.pt` and answers four questions:
#
# 1. **Reference:** does the checkpoint still score mIoU 96.41% / non-organic IoU 92.75% on the 67 locked-test photos? It also measures the `standard` and `fast` modes, which were "Not measured yet".
# 2. **Export:** does the model convert to ONNX, the format browsers can run?
# 3. **Parity:** does the ONNX model give the same answers as PyTorch?
# 4. **Size and speed:** how big is the 8-bit (INT8) version, how accurate is it, and how fast does it run on a CPU?
#
# ## Before you press Run All
# 1. **Add Input → your checkpoint.** Either the output of your training notebook, or a Kaggle dataset you upload containing `mask2former_swinl_fold_0_best.pt` (a `.zip` of it also works).
# 2. **Add Input → the TU Wien dataset** you trained on (`tuw-2024-smarttrashcan-organic-waste-dataset`).
# 3. **Settings → Accelerator → GPU T4**, and **Settings → Internet → On** (to install packages and download the base model config).
#
# Expected time: about 40–60 minutes. When it finishes, copy the **FINAL SUMMARY** block at the end and paste it into the chat.

# %%
# CELL 1: install. transformers 5.x is required: the checkpoint uses its parameter names (encoder.swin.*)
import subprocess, sys
subprocess.run([sys.executable, "-m", "pip", "install", "-q", "transformers>=5,<6", "onnx", "onnxruntime",
                "onnxscript", "onnxconverter-common"], check=True)

import gc, json, math, os, platform, time, traceback, zipfile
from pathlib import Path

import cv2
import numpy as np
import torch
import torch.nn.functional as F
import transformers
import onnx
import onnxruntime as ort
from transformers import Mask2FormerForUniversalSegmentation

VERSIONS = {"python": platform.python_version(), "torch": torch.__version__, "transformers": transformers.__version__,
            "onnx": onnx.__version__, "onnxruntime": ort.__version__}
print(VERSIONS)
assert int(transformers.__version__.split(".")[0]) == 5, "transformers 5.x is required; restart the session and rerun"

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print("GPU:", torch.cuda.get_device_name(0) if torch.cuda.is_available() else "NONE")
assert torch.cuda.is_available(), "Turn on Settings -> Accelerator -> GPU T4, then Run All again"

OUT = Path("/kaggle/working/ecosort_onnx")
OUT.mkdir(parents=True, exist_ok=True)
RESULTS = {"versions": VERSIONS, "gpu": torch.cuda.get_device_name(0), "cpu_threads": os.cpu_count()}

# %%
# CELL 2: settings, copied from the training notebook (cells 1, 5, 6)
MODEL_ID = "facebook/mask2former-swin-large-ade-semantic"
RESIZE_W, RESIZE_H, CS, STRIDE, NUM_CLASSES = 1152, 648, 512, 320, 3
IMAGENET_MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32)
IMAGENET_STD = np.array([0.229, 0.224, 0.225], dtype=np.float32)
REPORTED = {"mIoU_3class": 96.41, "IoU_nonorg": 92.75}  # fold_0 on the locked test, from the training notebook
TOLERANCE = 0.05
RULE_OLD, RULE_NEW = 20, 450

# The 67 locked-test photos (image path, mask path, type, has non-organic), from split_manifest.csv
LOCKED = __LOCKED_JSON__
print(len(LOCKED), "locked-test photos")

# %%
# CELL 3: find the checkpoint and the dataset under /kaggle/input
INPUT = Path("/kaggle/input")


def find_checkpoint() -> Path:
    hits = sorted(INPUT.rglob("mask2former_swinl_fold_0_best.pt"))
    if hits:
        return hits[0]
    for z in sorted(INPUT.rglob("*.zip")):
        with zipfile.ZipFile(z) as zf:
            if "mask2former_swinl_fold_0_best.pt" in zf.namelist():
                zf.extract("mask2former_swinl_fold_0_best.pt", "/kaggle/working")
                return Path("/kaggle/working/mask2former_swinl_fold_0_best.pt")
    raise FileNotFoundError("mask2former_swinl_fold_0_best.pt not found: Add Input -> your checkpoint")


def find_dataset_root() -> Path:
    first = Path(LOCKED[0][0]).name
    for hit in INPUT.rglob(first):
        root = hit.parents[2]  # .../images/<class>/<file>
        if (root / LOCKED[0][1]).exists():
            return root
    raise FileNotFoundError("TU Wien dataset not found: Add Input -> tuw-2024-smarttrashcan-organic-waste-dataset")


CKPT = find_checkpoint()
DATA = find_dataset_root()
print("checkpoint:", CKPT, f"({CKPT.stat().st_size / 1e6:.0f} MB)")
print("dataset   :", DATA)
missing = [p for row in LOCKED for p in row[:2] if not (DATA / p).exists()]
assert not missing, f"{len(missing)} locked-test files missing, e.g. {missing[:2]}"

# %%
# CELL 4: ground-truth masks, decoded exactly as in the training notebook (cell 2)
def parse_labelmap_rgb(labelmap_path):
    rgb_to_cls = {}
    if labelmap_path and os.path.exists(labelmap_path):
        with open(labelmap_path, "r", encoding="utf-8", errors="ignore") as f:
            for line in f:
                line = line.strip()
                if not line or line.startswith("#"):
                    continue
                if ":" in line:
                    parts = line.split(":")
                    name = parts[0].strip().lower()
                    rgb_vals = [int(x) for x in parts[1].split(",") if x.strip().isdigit()]
                else:
                    parts = [x.strip() for x in line.split(",")]
                    name = parts[0].lower()
                    rgb_vals = [int(x) for x in parts[1:4] if x.isdigit()]
                if len(rgb_vals) == 3:
                    rgb = tuple(rgb_vals)
                    if "non" in name or "inorg" in name or "dry" in name or "impur" in name:
                        rgb_to_cls[rgb] = 2
                    elif "org" in name or "wet" in name or "bio" in name:
                        rgb_to_cls[rgb] = 1
                    elif "back" in name or "bg" in name:
                        rgb_to_cls[rgb] = 0
    return rgb_to_cls


def decode_mask_to_3class(mask_path, rgb_to_cls):
    raw = cv2.imread(str(mask_path), cv2.IMREAD_UNCHANGED)
    if raw is None:
        raise FileNotFoundError(mask_path)
    if raw.ndim == 2:
        uniq = set(np.unique(raw).tolist())
        if uniq.issubset({0, 1, 2}):
            return raw.astype(np.uint8)
        out = np.zeros_like(raw, dtype=np.uint8)
        for idx, val in enumerate(sorted(uniq)[:3]):
            out[raw == val] = idx
        return out
    rgb = cv2.cvtColor(raw[:, :, :3], cv2.COLOR_BGR2RGB)
    out = np.zeros(rgb.shape[:2], dtype=np.uint8)
    if rgb_to_cls:
        for color, cls_id in rgb_to_cls.items():
            match = (rgb[:, :, 0] == color[0]) & (rgb[:, :, 1] == color[1]) & (rgb[:, :, 2] == color[2])
            out[match] = cls_id
    else:
        non_black = rgb.sum(axis=-1) > 15
        is_green = non_black & (rgb[:, :, 1] > rgb[:, :, 0]) & (rgb[:, :, 1] >= rgb[:, :, 2])
        out[is_green] = 1
        out[non_black & (~is_green)] = 2
    return out


labelmaps = sorted(INPUT.rglob("*labelmap*"))
RGB_TO_CLS = parse_labelmap_rgb(str(labelmaps[0]) if labelmaps else None)
print("labelmap:", labelmaps[0] if labelmaps else "none (colour fallback)", RGB_TO_CLS)

IMAGES, TRUTH = [], []
for img_rel, mask_rel, _, _ in LOCKED:
    bgr = cv2.imread(str(DATA / img_rel))
    IMAGES.append(cv2.resize(cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB), (RESIZE_W, RESIZE_H), interpolation=cv2.INTER_AREA))
    gt = decode_mask_to_3class(DATA / mask_rel, RGB_TO_CLS)
    TRUTH.append(cv2.resize(gt, (RESIZE_W, RESIZE_H), interpolation=cv2.INTER_NEAREST))
print("loaded", len(IMAGES), "photos and masks")

# %%
# CELL 5: inference and scoring shared by PyTorch and ONNX, so both are judged by identical code
def normalize_tile(rgb):
    x = (rgb.astype(np.float32) / 255.0 - IMAGENET_MEAN) / IMAGENET_STD
    return x.transpose(2, 0, 1)


def window_starts(length):
    starts = list(range(0, max(1, length - CS + 1), STRIDE))
    if starts[-1] + CS < length:
        starts.append(length - CS)
    return starts


def predict_probs(img, run_tiles, mode):
    """img (648, 1152, 3) uint8 RGB -> probs (3, 648, 1152). run_tiles: (N,3,512,512) float32 -> (N,3,512,512)."""
    H, W = img.shape[:2]
    if mode == "fast":  # one 512 x 512 pass on the resized photo, then back to full size
        p = run_tiles(normalize_tile(cv2.resize(img, (CS, CS)))[None])[0]
        return np.stack([cv2.resize(p[c], (W, H), interpolation=cv2.INTER_LINEAR) for c in range(NUM_CLASSES)])
    coords = [(y, x) for y in window_starts(H) for x in window_starts(W)]

    def one_pass(rgb):
        tp = run_tiles(np.stack([normalize_tile(rgb[y:y + CS, x:x + CS]) for y, x in coords]))
        acc = np.zeros((NUM_CLASSES, H, W), np.float32)
        cnt = np.zeros((1, H, W), np.float32)
        for k, (y, x) in enumerate(coords):
            acc[:, y:y + CS, x:x + CS] += tp[k]
            cnt[:, y:y + CS, x:x + CS] += 1.0
        return acc / cnt

    probs = one_pass(img)
    if mode == "accurate":
        probs = 0.5 * (probs + one_pass(np.ascontiguousarray(img[:, ::-1, :]))[:, :, ::-1])
    return probs


def confusion(gt, pred):
    k = 3 * gt.astype(np.int64).ravel() + pred.astype(np.int64).ravel()
    return np.bincount(k, minlength=9).reshape(3, 3)


def scores(cm):
    cm = cm.astype(np.float64)
    tp = np.diag(cm)
    denom = cm.sum(0) + cm.sum(1) - tp
    iou = np.where(denom > 0, tp / np.where(denom > 0, denom, 1), 1.0)
    return {"mIoU_3class": round(100 * iou.mean(), 2), "IoU_bg": round(100 * iou[0], 2),
            "IoU_org": round(100 * iou[1], 2), "IoU_nonorg": round(100 * iou[2], 2),
            "pixel_acc": round(100 * tp.sum() / cm.sum(), 2)}


def rule_rates(pred_px, threshold):
    """Image-level, as in the notebook: empty-bin photos left out."""
    rows = [(px, row[3]) for px, row in zip(pred_px, LOCKED) if row[2] != "empty_background"]
    flag = np.array([px >= threshold for px, _ in rows])
    dirty = np.array([d == 1 for _, d in rows])
    return {"threshold_px": threshold, "sensitivity": round(100 * (flag & dirty).sum() / dirty.sum(), 2),
            "specificity": round(100 * (~flag & ~dirty).sum() / (~dirty).sum(), 2),
            "clean_flagged": f"{int((flag & ~dirty).sum())} of {int((~dirty).sum())}"}


def evaluate(run_tiles, mode, limit=None, label=""):
    cm = np.zeros((3, 3), np.int64)
    pred_px, times = [], []
    n = len(IMAGES) if limit is None else limit
    for i in range(n):
        t0 = time.perf_counter()
        probs = predict_probs(IMAGES[i], run_tiles, mode)
        times.append(time.perf_counter() - t0)
        pred = probs.argmax(0).astype(np.uint8)
        cm += confusion(TRUTH[i], pred)
        pred_px.append(int((pred == 2).sum()))
        if (i + 1) % 10 == 0:
            print(f"  {label} {mode}: {i + 1}/{n} photos, {np.mean(times):.2f} s per photo")
    out = {**scores(cm), "photos": n, "seconds_per_photo": round(float(np.median(times)), 3)}
    if n == len(IMAGES):
        out["rule_old"] = rule_rates(pred_px, RULE_OLD)
        out["rule_new"] = rule_rates(pred_px, RULE_NEW)
    return out, pred_px

# %%
# CELL 6: build the model exactly as in training and load fold_0
def build_model():
    return Mask2FormerForUniversalSegmentation.from_pretrained(
        MODEL_ID, num_labels=NUM_CLASSES,
        id2label={0: "background", 1: "organic", 2: "non_organic"},
        label2id={"background": 0, "organic": 1, "non_organic": 2},
        ignore_mismatched_sizes=True,
    )


ckpt = torch.load(CKPT, map_location="cpu", weights_only=False)  # your own file
STATE = {k: v.float() for k, v in ckpt["state_dict_fp16"].items()}
print("checkpoint fold", ckpt.get("fold"), "best epoch", ckpt.get("best_epoch"), "tensors", len(STATE))
del ckpt

model = build_model()
missing_keys, unexpected_keys = model.load_state_dict(STATE, strict=False)
missing_keys = [k for k in missing_keys if not k.endswith("relative_position_index")]
print("missing:", missing_keys[:5], "unexpected:", unexpected_keys[:5])
assert not missing_keys and not unexpected_keys, "weights do not match this transformers version"
model.to(DEVICE).eval()
RESULTS["load"] = "ok"


class SemanticProbs(torch.nn.Module):
    """Model + the notebook's probability head: (N,3,512,512) normalised RGB -> (N,3,512,512) class probabilities."""

    def __init__(self, m):
        super().__init__()
        self.m = m

    def forward(self, pixel_values):
        out = self.m(pixel_values=pixel_values)
        class_probs = torch.softmax(out.class_queries_logits, dim=-1)[..., :-1]
        mask_probs = torch.sigmoid(out.masks_queries_logits)
        sem = torch.einsum("bqc,bqhw->bchw", class_probs, mask_probs)
        sem = F.interpolate(sem, size=(CS, CS), mode="bilinear", align_corners=False)
        return sem / (sem.sum(dim=1, keepdim=True) + 1e-8)


@torch.no_grad()
def torch_gpu_tiles(tiles):
    """As in the training notebook: FP16 autocast on the GPU."""
    with torch.autocast(device_type="cuda", dtype=torch.float16):
        out = model(pixel_values=torch.from_numpy(tiles).to(DEVICE))
        cp = F.softmax(out.class_queries_logits, dim=-1)[..., :-1]
        mp = out.masks_queries_logits.sigmoid()
        sem = F.interpolate(torch.einsum("bqc,bqhw->bchw", cp, mp), size=(CS, CS), mode="bilinear", align_corners=False)
    sem = sem.float()
    return (sem / (sem.sum(dim=1, keepdim=True) + 1e-8)).cpu().numpy()

# %%
# CELL 7 (STEP A): PyTorch on the GPU, all three modes. Accurate must reproduce 96.41 / 92.75.
RESULTS["pytorch_gpu"] = {}
for mode in ("accurate", "standard", "fast"):
    try:
        torch_gpu_tiles(np.zeros((1, 3, CS, CS), np.float32))  # warm-up
        res, px = evaluate(torch_gpu_tiles, mode, label="pytorch-gpu")
        RESULTS["pytorch_gpu"][mode] = res
        if mode == "accurate":
            RESULTS["fold0_pred_nonorg_px"] = px
        print(mode, res)
    except Exception as exc:
        RESULTS["pytorch_gpu"][mode] = {"error": repr(exc)}
        traceback.print_exc()

acc = RESULTS["pytorch_gpu"].get("accurate", {})
if "mIoU_3class" in acc:
    ok = all(abs(acc[k] - v) <= TOLERANCE for k, v in REPORTED.items())
    RESULTS["reproduces_reported"] = ok
    print("REPRODUCES REPORTED SCORE:" if ok else "DOES NOT MATCH REPORTED SCORE:",
          {k: acc[k] for k in REPORTED}, "reported", REPORTED)

# %%
# CELL 8 (STEP B): export to ONNX (FP32, CPU). Input: normalised 512 x 512 tiles. Output: class probabilities.
FP32 = OUT / "ecosort_fold0_fp32.onnx"
cpu_model = build_model()
cpu_model.load_state_dict(STATE, strict=False)
cpu_model.eval()
head = SemanticProbs(cpu_model).eval()
dummy = torch.randn(1, 3, CS, CS)
RESULTS["export"] = {}
try:
    t0 = time.perf_counter()
    with torch.no_grad():
        try:  # classic TorchScript exporter; batch size left dynamic
            torch.onnx.export(head, (dummy,), str(FP32), input_names=["pixel_values"], output_names=["probs"],
                              dynamic_axes={"pixel_values": {0: "batch"}, "probs": {0: "batch"}},
                              opset_version=17, do_constant_folding=True, dynamo=False)
            RESULTS["export"]["exporter"] = "torchscript, dynamic batch"
        except TypeError:  # older torch without the dynamo argument
            torch.onnx.export(head, (dummy,), str(FP32), input_names=["pixel_values"], output_names=["probs"],
                              dynamic_axes={"pixel_values": {0: "batch"}, "probs": {0: "batch"}},
                              opset_version=17, do_constant_folding=True)
            RESULTS["export"]["exporter"] = "torchscript, dynamic batch"
except Exception as first_error:
    print("classic exporter failed, trying the dynamo exporter (batch fixed at 1):", repr(first_error)[:300])
    try:
        with torch.no_grad():
            torch.onnx.export(head, (dummy,), str(FP32), input_names=["pixel_values"], output_names=["probs"],
                              opset_version=18, dynamo=True)
        RESULTS["export"]["exporter"] = "dynamo, batch 1"
    except Exception as second_error:
        RESULTS["export"]["error"] = [repr(first_error)[:500], repr(second_error)[:500]]
        traceback.print_exc()

if FP32.exists():
    onnx.checker.check_model(str(FP32))
    ops = sorted({n.op_type for n in onnx.load(str(FP32), load_external_data=False).graph.node})
    RESULTS["export"].update({"ok": True, "seconds": round(time.perf_counter() - t0, 1),
                              "size_mb": round(FP32.stat().st_size / 1e6, 1), "ops": ops})
    print("exported:", RESULTS["export"])
else:
    RESULTS["export"]["ok"] = False

# %%
# CELL 9: ONNX Runtime on the CPU, the same engine family the browser uses
def ort_session(path):
    so = ort.SessionOptions()
    so.intra_op_num_threads = os.cpu_count()
    so.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
    return ort.InferenceSession(str(path), so, providers=["CPUExecutionProvider"])


def ort_tiles_fn(sess):
    fixed = sess.get_inputs()[0].shape[0]
    fixed = fixed if isinstance(fixed, int) else None

    def run(tiles):
        tiles = np.ascontiguousarray(tiles, dtype=np.float32)
        if fixed is None:
            return sess.run(None, {"pixel_values": tiles})[0]
        return np.concatenate([sess.run(None, {"pixel_values": tiles[i:i + fixed]})[0]
                               for i in range(0, len(tiles), fixed)])
    return run


def tile_ms(run, repeats=5):
    x = np.random.default_rng(0).standard_normal((1, 3, CS, CS)).astype(np.float32)
    run(x)  # warm-up
    t = []
    for _ in range(repeats):
        t0 = time.perf_counter()
        run(x)
        t.append(time.perf_counter() - t0)
    return round(1000 * float(np.median(t)), 1)

# %%
# CELL 10 (STEP C): parity, ONNX FP32 vs PyTorch FP32 on the same CPU, 5 photos, fast mode
@torch.no_grad()
def torch_cpu_tiles(tiles):
    return head(torch.from_numpy(tiles)).numpy()


if FP32.exists():
    try:
        sess32 = ort_session(FP32)
        run32 = ort_tiles_fn(sess32)
        diffs, agree = [], []
        for i in range(5):
            p_t = predict_probs(IMAGES[i], torch_cpu_tiles, "fast")
            p_o = predict_probs(IMAGES[i], run32, "fast")
            diffs.append(float(np.abs(p_t - p_o).max()))
            agree.append(float((p_t.argmax(0) == p_o.argmax(0)).mean()))
        RESULTS["parity_fp32"] = {"max_prob_diff": round(max(diffs), 6), "min_pixel_agreement_pct": round(100 * min(agree), 4),
                                  "ort_cpu_ms_per_tile": tile_ms(run32),
                                  "torch_cpu_ms_per_tile": tile_ms(torch_cpu_tiles, repeats=3)}
        print("parity:", RESULTS["parity_fp32"])
    except Exception as exc:
        RESULTS["parity_fp32"] = {"error": repr(exc)[:500]}
        traceback.print_exc()

del cpu_model, head
gc.collect()

# %%
# CELL 11 (STEP D): INT8 (8-bit weights for the matrix multiplications), then score on all 67 photos
from onnxruntime.quantization import QuantType, quantize_dynamic

INT8 = OUT / "ecosort_fold0_int8.onnx"
RESULTS["int8"] = {}
if FP32.exists():
    try:
        quantize_dynamic(str(FP32), str(INT8), weight_type=QuantType.QInt8, op_types_to_quantize=["MatMul", "Gemm"])
        RESULTS["int8"]["size_mb"] = round(INT8.stat().st_size / 1e6, 1)
        run8 = ort_tiles_fn(ort_session(INT8))
        RESULTS["int8"]["ort_cpu_ms_per_tile"] = tile_ms(run8)
        print("int8 file:", RESULTS["int8"])
        RESULTS["int8"]["fast"], _ = evaluate(run8, "fast", label="onnx-int8")
        print("int8 fast:", RESULTS["int8"]["fast"])
        RESULTS["int8"]["accurate"], _ = evaluate(run8, "accurate", label="onnx-int8")  # about 20 minutes
        print("int8 accurate:", RESULTS["int8"]["accurate"])
    except Exception as exc:
        RESULTS["int8"]["error"] = repr(exc)[:500]
        traceback.print_exc()
    try:  # FP32 ONNX in fast mode: the baseline that INT8 fast is compared with
        RESULTS["fp32_onnx_fast"], _ = evaluate(ort_tiles_fn(ort_session(FP32)), "fast", label="onnx-fp32")
        print("fp32 onnx fast:", RESULTS["fp32_onnx_fast"])
    except Exception as exc:
        RESULTS["fp32_onnx_fast"] = {"error": repr(exc)[:500]}
        traceback.print_exc()

# %%
# CELL 12 (STEP E): FP16 file for WebGPU browsers. Made here, tested later in the browser
FP16 = OUT / "ecosort_fold0_fp16.onnx"
RESULTS["fp16"] = {}
if FP32.exists():
    try:
        from onnxconverter_common import float16

        m16 = float16.convert_float_to_float16(onnx.load(str(FP32)), keep_io_types=True)
        onnx.save(m16, str(FP16))
        RESULTS["fp16"] = {"size_mb": round(FP16.stat().st_size / 1e6, 1), "tested": "not yet (browser WebGPU test)"}
        del m16
    except Exception as exc:
        RESULTS["fp16"] = {"error": repr(exc)[:500]}
        traceback.print_exc()

# %%
# CELL 13: FINAL SUMMARY. Copy everything between the two lines and paste it into the chat
summary = {k: v for k, v in RESULTS.items() if k not in ("fold0_pred_nonorg_px",)}
if "export" in summary and "ops" in summary["export"]:
    summary["export"]["ops"] = ", ".join(summary["export"]["ops"])
(OUT / "results.json").write_text(json.dumps(RESULTS, indent=2))
print("=" * 30, "FINAL SUMMARY (copy from here)", "=" * 30)
print(json.dumps(summary, indent=1))
print("=" * 30, "END OF SUMMARY", "=" * 30)
for f in sorted(OUT.iterdir()):
    print(f"{f.name:40s} {f.stat().st_size / 1e6:8.1f} MB")
