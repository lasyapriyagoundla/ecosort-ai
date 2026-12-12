# Exported from mask2former-swin-l-segmentation.ipynb (Kaggle, Tesla T4). Code only; outputs and plots are in the notebook.
# Run on Kaggle with the TU Wien Smart Trash Can dataset attached. Not part of the app or CI.

# %% [CELL 1]
# ==============================================================================
# CELL 1: ENVIRONMENT SETUP, IMPORTS & MASTER CONFIGURATION
# ==============================================================================
import subprocess, sys

def install_if_missing(pkg, import_name=None):
    try:
        __import__(import_name or pkg)
    except ImportError:
        subprocess.check_call([sys.executable, "-m", "pip", "install", "-q", pkg])

install_if_missing("transformers>=4.40.0", "transformers")
install_if_missing("albumentations>=1.4.0", "albumentations")
install_if_missing("scikit-image", "skimage")
install_if_missing("timm", "timm")

import os, re, gc, json, time, math, glob, shutil, random, zipfile, warnings
from pathlib import Path
from datetime import datetime
from collections import defaultdict

import numpy as np
import pandas as pd
import cv2
from PIL import Image

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader

import albumentations as A
from transformers import Mask2FormerForUniversalSegmentation
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.metrics import (
    roc_auc_score, roc_curve, precision_recall_curve,
    cohen_kappa_score, matthews_corrcoef
)
from skimage.measure import label as cc_label

import matplotlib
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import seaborn as sns

warnings.filterwarnings("ignore")

# ------------------------ MASTER CONFIG ------------------------
CONFIG = {
    "PROJECT_NAME": "EcoSort_TUWien_Mask2Former_SwinL",
    "MODEL_ID": "facebook/mask2former-swin-large-ade-semantic",
    "SEED": 42,

    # Set True to test all 16 cells in ~4 minutes, then set False for full training!
    "QUICK_SANITY_CHECK": False,

    # Optional: set explicit path if auto-discovery needs guidance, else keep None
    "DATA_ROOT_OVERRIDE": None,

    # Splitting (Zero Leakage)
    "TEST_RATIO": 0.15,          # ~15% (~68 images) strictly locked hold-out test set
    "N_FOLDS": 5,                # 5-fold grouped CV on remaining ~85% (~382 images)
    "TIME_GROUP_GAP_MIN": 90,    # Consecutive bin photos within 90 min grouped together
    "DHASH_THRESHOLD": 10,       # Near-duplicate visual similarity threshold (Hamming dist <= 10)

    # Image & Training Specs (Matches SegFormer-B2 input resolution for fair comparison)
    "RESIZE_W": 1152,
    "RESIZE_H": 648,
    "CROP_SIZE": 512,
    "SLIDING_STRIDE": 320,       # Sliding window stride for exact-scale validation/test inference
    "NUM_CLASSES": 3,
    "CLASS_NAMES": ["Background", "Organic", "Non-Organic"],
    "EPOCHS": 25,                # Full run epochs per fold (2 if QUICK_SANITY_CHECK=True)
    "BATCH_SIZE": 2,             # Safe for 16 GB Kaggle T4/P100 with Swin-L
    "GRAD_ACCUM": 4,             # Effective batch size = 2 * 4 = 8 (matches SegFormer-B2)
    "LR_BACKBONE": 1.5e-5,       # Lower LR for pretrained Swin-L backbone
    "LR_HEAD": 1.5e-4,           # 10x higher LR for pixel & transformer decoder
    "WEIGHT_DECAY": 0.05,
    "WARMUP_EPOCHS": 2,
    "EARLY_STOP_PATIENCE": 8,
    "USE_AMP": True,
    "USE_TTA_HFLIP": True,       # Horizontal flip Test-Time Augmentation
    "NUM_WORKERS": 2,
    "MIN_OBJ_PIXELS": 20,        # Matches your SegFormer-B2 object-level audit threshold
    "SAVE_ALL_OOF_OVERLAYS": True,
    "SAVE_ALL_TEST_PANELS": True,
}

if CONFIG["QUICK_SANITY_CHECK"]:
    CONFIG["EPOCHS"] = 2
    CONFIG["EARLY_STOP_PATIENCE"] = 2

# Output Workspace Tree
OUT_DIR = Path("/kaggle/working/tuwien_mask2former_outputs")
for sub in [
    "manifest", "checkpoints", "training_logs",
    "oof_evaluation/dashboards",
    "oof_evaluation/visual_panels/best_cases",
    "oof_evaluation/visual_panels/average_cases",
    "oof_evaluation/visual_panels/worst_cases",
    "oof_evaluation/visual_panels/false_alarm_cases",
    "oof_evaluation/all_oof_sample_outputs",
    "test_evaluation/dashboards",
    "test_evaluation/visual_panels/best_cases",
    "test_evaluation/visual_panels/average_cases",
    "test_evaluation/visual_panels/worst_cases",
    "test_evaluation/visual_panels/false_alarm_cases",
    "test_evaluation/all_test_sample_panels",
    "benchmarks",
]:
    (OUT_DIR / sub).mkdir(parents=True, exist_ok=True)

def seed_everything(seed=42):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False

seed_everything(CONFIG["SEED"])
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# Save run config
with open(OUT_DIR / "manifest/run_config.json", "w") as f:
    json.dump(CONFIG, f, indent=2)

print("=" * 78)
print(f"PROJECT       : {CONFIG['PROJECT_NAME']}")
print(f"DEVICE        : {DEVICE} ({torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'CPU'})")
if torch.cuda.is_available():
    print(f"GPU VRAM      : {torch.cuda.get_device_properties(0).total_memory / 1e9:.2f} GB")
print(f"PYTORCH       : {torch.__version__} | AMP FP16: {CONFIG['USE_AMP']}")
print(f"SANITY MODE   : {CONFIG['QUICK_SANITY_CHECK']} (Epochs/fold = {CONFIG['EPOCHS']})")
print(f"EFFECTIVE BS  : {CONFIG['BATCH_SIZE']} x {CONFIG['GRAD_ACCUM']} = {CONFIG['BATCH_SIZE'] * CONFIG['GRAD_ACCUM']}")
print(f"OUTPUT FOLDER : {OUT_DIR}")
print("=" * 78)

# %% [CELL 2]
# ==============================================================================
# CELL 2: AUTO-DISCOVER TU WIEN DATASET, PAIR 450 IMAGES/MASKS & LABEL MAPPING
# ==============================================================================
def discover_tuwien_dataset(override_root=None):
    search_root = Path(override_root) if override_root else Path("/kaggle/input")
    all_pngs = list(search_root.rglob("*.png")) + list(search_root.rglob("*.jpg"))
    labelmaps = list(search_root.rglob("*labelmap*"))

    # Separate folders by typical TU Wien / CVAT naming conventions
    img_candidates, mask_candidates = [], []
    for p in all_pngs:
        parent_str = str(p.parent).lower()
        name_str = p.name.lower()
        if any(k in parent_str for k in ["segmentationclass", "mask", "label", "annot"]):
            mask_candidates.append(p)
        elif any(k in parent_str for k in ["jpegimages", "image", "img", "photo", "raw"]):
            img_candidates.append(p)

    # Fallback: match by identical file stems across two distinct folders
    if len(img_candidates) < 100 or len(mask_candidates) < 100:
        by_dir = defaultdict(list)
        for p in all_pngs:
            by_dir[p.parent].append(p)
        dirs_sorted = sorted(by_dir.items(), key=lambda x: len(x[1]), reverse=True)
        # Pick top two folders with matching stems
        for i in range(len(dirs_sorted)):
            for j in range(i + 1, len(dirs_sorted)):
                s1 = {p.stem: p for p in dirs_sorted[i][1]}
                s2 = {p.stem: p for p in dirs_sorted[j][1]}
                common = set(s1.keys()) & set(s2.keys())
                if len(common) >= 200:
                    d1_name = str(dirs_sorted[i][0]).lower()
                    if any(k in d1_name for k in ["mask", "seg", "label"]):
                        mask_candidates, img_candidates = dirs_sorted[i][1], dirs_sorted[j][1]
                    else:
                        img_candidates, mask_candidates = dirs_sorted[i][1], dirs_sorted[j][1]
                    break

    img_map = {p.stem: p for p in img_candidates}
    mask_map = {p.stem: p for p in mask_candidates}
    common_stems = sorted(set(img_map.keys()) & set(mask_map.keys()))

    pairs = [{"image_id": s, "image_path": str(img_map[s]), "mask_path": str(mask_map[s])} for s in common_stems]
    labelmap_path = str(labelmaps[0]) if labelmaps else None
    return pd.DataFrame(pairs), labelmap_path

def parse_labelmap_rgb(labelmap_path):
    """
    Parses CVAT labelmap.txt or labelmap.csv into {(R, G, B): class_id}.
    Class IDs: 0 = Background, 1 = Organic (Wet), 2 = Non-Organic (Dry).
    """
    rgb_to_cls = {}
    if labelmap_path and os.path.exists(labelmap_path):
        with open(labelmap_path, "r", encoding="utf-8", errors="ignore") as f:
            for line in f:
                line = line.strip()
                if not line or line.startswith("#"):
                    continue
                # Format A (CVAT): label:R,G,B:parts:actions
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
    raw = cv2.imread(mask_path, cv2.IMREAD_UNCHANGED)
    if raw is None:
        raise FileNotFoundError(f"Could not read mask: {mask_path}")
    # Case 1: Already single-channel class IDs (0, 1, 2)
    if raw.ndim == 2:
        uniq = set(np.unique(raw).tolist())
        if uniq.issubset({0, 1, 2}):
            return raw.astype(np.uint8)
        # Fallback if grayscale encoded (e.g., 0, 128, 255)
        out = np.zeros_like(raw, dtype=np.uint8)
        sorted_u = sorted(uniq)
        for idx, val in enumerate(sorted_u[:3]):
            out[raw == val] = idx
        return out

    # Case 2: 3-channel RGB mask
    rgb = cv2.cvtColor(raw[:, :, :3], cv2.COLOR_BGR2RGB)
    h, w, _ = rgb.shape
    out = np.zeros((h, w), dtype=np.uint8)
    if rgb_to_cls:
        for color, cls_id in rgb_to_cls.items():
            match = (rgb[:, :, 0] == color[0]) & (rgb[:, :, 1] == color[1]) & (rgb[:, :, 2] == color[2])
            out[match] = cls_id
    else:
        # Automatic color fallback (black=0, green-dominant=1, red/other=2)
        non_black = rgb.sum(axis=-1) > 15
        is_green = non_black & (rgb[:, :, 1] > rgb[:, :, 0]) & (rgb[:, :, 1] >= rgb[:, :, 2])
        is_nonorg = non_black & (~is_green)
        out[is_green] = 1
        out[is_nonorg] = 2
    return out

df_data, LABELMAP_PATH = discover_tuwien_dataset(CONFIG["DATA_ROOT_OVERRIDE"])
RGB_TO_CLS = parse_labelmap_rgb(LABELMAP_PATH)

assert len(df_data) > 0, "Dataset not found! Set CONFIG['DATA_ROOT_OVERRIDE'] in Cell 1."
print(f"Found {len(df_data)} paired image-mask files.")
print(f"Labelmap path : {LABELMAP_PATH}")
print(f"Color mapping : {RGB_TO_CLS}")

# Quick visual verification of 3 paired samples
fig, axes = plt.subplots(3, 3, figsize=(12, 8))
color_palette = np.array([[40, 40, 45], [46, 204, 113], [231, 76, 60]], dtype=np.uint8)
sample_idxs = np.linspace(0, len(df_data) - 1, 3, dtype=int)

for row, idx in enumerate(sample_idxs):
    rec = df_data.iloc[idx]
    img = cv2.cvtColor(cv2.imread(rec["image_path"]), cv2.COLOR_BGR2RGB)
    msk = decode_mask_to_3class(rec["mask_path"], RGB_TO_CLS)
    img_r = cv2.resize(img, (384, 216))
    msk_r = cv2.resize(msk, (384, 216), interpolation=cv2.INTER_NEAREST)
    vis = color_palette[msk_r]
    ovl = cv2.addWeighted(img_r, 0.55, vis, 0.45, 0)

    axes[row, 0].imshow(img_r); axes[row, 0].set_title(f"Raw: {rec['image_id'][:22]}"); axes[row, 0].axis("off")
    axes[row, 1].imshow(vis);   axes[row, 1].set_title(f"Decoded 3-Class Mask {np.unique(msk_r).tolist()}"); axes[row, 1].axis("off")
    axes[row, 2].imshow(ovl);   axes[row, 2].set_title("Overlay Verification"); axes[row, 2].axis("off")

plt.suptitle("CELL 2 VERIFICATION: Paired Raw Images & Decoded 3-Class Masks (Gray=Bg, Green=Org, Red=Non-Org)", fontweight="bold")
plt.tight_layout()
plt.show()

# %% [CELL 3]
# ==============================================================================
# CELL 3: FULL DATASET AUDIT (PIXEL SHARES, OBJECT SIZES, TIMESTAMPS, DHASH)
# ==============================================================================
def compute_dhash(img_rgb, hash_size=8):
    gray = cv2.cvtColor(img_rgb, cv2.COLOR_RGB2GRAY)
    resized = cv2.resize(gray, (hash_size + 1, hash_size), interpolation=cv2.INTER_AREA)
    diff = resized[:, 1:] > resized[:, :-1]
    return diff.flatten().astype(np.uint8)

def extract_timestamp(filename):
    # Handles formats like 2024-01-10_12%3A27%3A51.583661 or 2024-01-10_12-27-51
    clean = filename.replace("%3A", ":").replace("%20", "_")
    m = re.search(r"(\d{4}-\d{2}-\d{2})[_T ](\d{2})[:\-](\d{2})[:\-](\d{2})", clean)
    if m:
        try:
            return datetime.strptime(f"{m.group(1)} {m.group(2)}:{m.group(3)}:{m.group(4)}", "%Y-%m-%d %H:%M:%S")
        except ValueError:
            return None
    return None

audit_rows = []
dhashes = []
total_px = np.zeros(3, dtype=np.int64)

for idx, row in df_data.iterrows():
    img_bgr = cv2.imread(row["image_path"])
    img_rgb = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB)
    msk = decode_mask_to_3class(row["mask_path"], RGB_TO_CLS)

    # Resize to standard working resolution (1152x648) for consistent audit
    img_std = cv2.resize(img_rgb, (CONFIG["RESIZE_W"], CONFIG["RESIZE_H"]), interpolation=cv2.INTER_AREA)
    msk_std = cv2.resize(msk, (CONFIG["RESIZE_W"], CONFIG["RESIZE_H"]), interpolation=cv2.INTER_NEAREST)

    c0 = int((msk_std == 0).sum())
    c1 = int((msk_std == 1).sum())
    c2 = int((msk_std == 2).sum())
    tot = c0 + c1 + c2
    total_px += np.array([c0, c1, c2], dtype=np.int64)

    # Count connected non-organic pieces (>= MIN_OBJ_PIXELS)
    lbl = cc_label(msk_std == 2, connectivity=2)
    piece_areas = [int((lbl == i).sum()) for i in range(1, lbl.max() + 1) if (lbl == i).sum() >= CONFIG["MIN_OBJ_PIXELS"]]

    if c2 > 0:
        img_type = "contaminated"
    elif c1 > 0:
        img_type = "pure_organic"
    else:
        img_type = "empty_background"

    dhashes.append(compute_dhash(img_std))
    audit_rows.append({
        "idx": idx,
        "image_id": row["image_id"],
        "image_path": row["image_path"],
        "mask_path": row["mask_path"],
        "timestamp": extract_timestamp(row["image_id"]),
        "img_type": img_type,
        "has_non_organic": int(c2 > 0),
        "bg_pct": 100.0 * c0 / tot,
        "org_pct": 100.0 * c1 / tot,
        "nonorg_pct": 100.0 * c2 / tot,
        "nonorg_px": c2,
        "n_nonorg_pieces": len(piece_areas),
        "min_piece_px": min(piece_areas) if piece_areas else 0,
        "mean_brightness": float(img_std.mean()),
    })

df_audit = pd.DataFrame(audit_rows)
dhashes = np.stack(dhashes, axis=0)
df_audit.to_csv(OUT_DIR / "manifest/dataset_audit.csv", index=False)

shares = 100.0 * total_px / total_px.sum()
print("=" * 78)
print("TU WIEN DATASET AUDIT SUMMARY")
print("=" * 78)
print(f"Total Images          : {len(df_audit)}")
print(f"Image Categories      :\n{df_audit['img_type'].value_counts().to_string()}")
print("-" * 78)
print(f"Pixel Share -> Class 0 (Background)  : {shares[0]:.2f}%  (Paper ref: 63.30%)")
print(f"Pixel Share -> Class 1 (Organic/Wet) : {shares[1]:.2f}%  (Paper ref: 27.03%)")
print(f"Pixel Share -> Class 2 (Non-Org/Dry) : {shares[2]:.2f}%  (Paper ref:  9.67%)")
print(f"Timestamps parsed     : {df_audit['timestamp'].notna().sum()} / {len(df_audit)}")
print("=" * 78)

# %% [CELL 4]
# ==============================================================================
# CELL 4: ZERO-LEAKAGE GROUPING -> LOCKED TEST SET (~15%) + GROUPED 5-FOLD CV
# ==============================================================================
# Union-Find to group consecutive bin photos (timestamp proximity OR visual dHash similarity)
n = len(df_audit)
parent = list(range(n))

def find(x):
    while parent[x] != x:
        parent[x] = parent[parent[x]]
        x = parent[x]
    return x

def union(a, b):
    ra, rb = find(a), find(b)
    if ra != rb:
        parent[rb] = ra

# 1. Visual similarity edges (Hamming distance <= DHASH_THRESHOLD)
hamming_mat = np.abs(dhashes[:, None, :] - dhashes[None, :, :]).sum(axis=-1)
for i in range(n):
    for j in range(i + 1, n):
        if hamming_mat[i, j] <= CONFIG["DHASH_THRESHOLD"]:
            union(i, j)

# 2. Temporal proximity edges (consecutive bin photos within TIME_GROUP_GAP_MIN)
ts_valid = df_audit[df_audit["timestamp"].notna()].sort_values("timestamp")
ts_idxs = ts_valid["idx"].tolist()
ts_vals = ts_valid["timestamp"].tolist()
for k in range(len(ts_idxs) - 1):
    delta_min = (ts_vals[k + 1] - ts_vals[k]).total_seconds() / 60.0
    if delta_min <= CONFIG["TIME_GROUP_GAP_MIN"]:
        union(ts_idxs[k], ts_idxs[k + 1])

# Assign clean contiguous group IDs
root_to_gid = {}
group_ids = []
for i in range(n):
    r = find(i)
    if r not in root_to_gid:
        root_to_gid[r] = len(root_to_gid)
    group_ids.append(root_to_gid[r])

df_audit["group_id"] = group_ids

# Stratified Label for balanced splits (0=empty, 1=pure_organic, 2=low_nonorg, 3=high_nonorg)
med_nonorg = df_audit.loc[df_audit["has_non_organic"] == 1, "nonorg_pct"].median()
def make_strat_label(r):
    if r["img_type"] == "empty_background":
        return 0
    if r["img_type"] == "pure_organic":
        return 1
    return 2 if r["nonorg_pct"] <= med_nonorg else 3

df_audit["strat_label"] = df_audit.apply(make_strat_label, axis=1)

# STEP A: Carve out LOCKED HOLD-OUT TEST SET (~15% = ~68 images, WHOLE GROUPS ONLY)
# Use StratifiedGroupKFold with 7 splits (~14.3%) and pick the fold closest to target ratio & class balance
sgkf_test = StratifiedGroupKFold(n_splits=7, shuffle=True, random_state=CONFIG["SEED"])
best_test_idx, best_err = None, 1e9
global_nonorg_rate = df_audit["has_non_organic"].mean()

for _, cand_test_idx in sgkf_test.split(df_audit, df_audit["strat_label"], df_audit["group_id"]):
    ratio_err = abs(len(cand_test_idx) / n - CONFIG["TEST_RATIO"])
    rate_err = abs(df_audit.iloc[cand_test_idx]["has_non_organic"].mean() - global_nonorg_rate)
    score = ratio_err + 0.5 * rate_err
    if score < best_err:
        best_err = score
        best_test_idx = cand_test_idx

df_audit["split"] = "dev"
df_audit.loc[best_test_idx, "split"] = "locked_test"
df_audit["fold"] = -1  # -1 means LOCKED TEST SET (never used in CV training/val)

# STEP B: Assign Grouped 5-Fold CV on the remaining ~85% Development Set
dev_mask = df_audit["split"] == "dev"
df_dev_view = df_audit[dev_mask].copy().reset_index(drop=True)
sgkf_cv = StratifiedGroupKFold(n_splits=CONFIG["N_FOLDS"], shuffle=True, random_state=CONFIG["SEED"])

for f_idx, (_, val_pos) in enumerate(sgkf_cv.split(df_dev_view, df_dev_view["strat_label"], df_dev_view["group_id"])):
    val_orig_idxs = df_dev_view.loc[val_pos, "idx"].values
    df_audit.loc[df_audit["idx"].isin(val_orig_idxs), "fold"] = f_idx

# HARD LEAKAGE ASSERTIONS
test_groups = set(df_audit.loc[df_audit["split"] == "locked_test", "group_id"])
dev_groups = set(df_audit.loc[df_audit["split"] == "dev", "group_id"])
assert test_groups.isdisjoint(dev_groups), "LEAKAGE DETECTED between Dev and Locked Test!"
for f1 in range(CONFIG["N_FOLDS"]):
    g1 = set(df_audit.loc[df_audit["fold"] == f1, "group_id"])
    for f2 in range(f1 + 1, CONFIG["N_FOLDS"]):
        g2 = set(df_audit.loc[df_audit["fold"] == f2, "group_id"])
        assert g1.isdisjoint(g2), f"LEAKAGE DETECTED between Fold {f1} and Fold {f2}!"

# Save reusable manifest (use this EXACT CSV to re-run SegFormer-B2 for a 100% fair comparison!)
manifest_path = OUT_DIR / "manifest/split_manifest.csv"
df_audit.to_csv(manifest_path, index=False)

print("=" * 78)
print("ZERO-LEAKAGE SPLIT VERIFICATION PASSED!")
print("=" * 78)
print(f"Total Distinct Near-Duplicate Groups : {df_audit['group_id'].nunique()}")
print(f"LOCKED TEST SET (fold = -1)          : {(df_audit['fold'] == -1).sum()} images "
      f"({100*(df_audit['fold'] == -1).mean():.1f}%) | "
      f"Groups: {len(test_groups)} | Contaminated: {100*df_audit.loc[df_audit['fold']==-1,'has_non_organic'].mean():.1f}%")
print(f"DEV SET FOR 5-FOLD CV                : {(df_audit['fold'] >= 0).sum()} images "
      f"({100*(df_audit['fold'] >= 0).mean():.1f}%) | Groups: {len(dev_groups)}")
print("-" * 78)
summary_tbl = df_audit.groupby("fold").agg(
    n_images=("idx", "count"),
    n_groups=("group_id", "nunique"),
    contaminated_pct=("has_non_organic", lambda x: round(100 * x.mean(), 1)),
    mean_nonorg_px_pct=("nonorg_pct", lambda x: round(x.mean(), 2)),
)
summary_tbl.index = ["LOCKED_TEST" if i == -1 else f"CV_Fold_{i}" for i in summary_tbl.index]
display(summary_tbl)
print(f"Saved manifest -> {manifest_path}")

# %% [CELL 5]
# ==============================================================================
# CELL 5: PYTORCH DATASET, AUGMENTATIONS & MASK2FORMER TARGET COLLATION
# ==============================================================================
IMAGENET_MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32)
IMAGENET_STD  = np.array([0.229, 0.224, 0.225], dtype=np.float32)

def get_train_transforms(crop_size=512):
    return A.Compose([
        A.RandomScale(scale_limit=(-0.25, 0.35), p=0.7),
        A.PadIfNeeded(min_height=crop_size, min_width=crop_size, border_mode=cv2.BORDER_CONSTANT, value=0, mask_value=0),
        A.RandomCrop(height=crop_size, width=crop_size),
        A.HorizontalFlip(p=0.5),
        A.VerticalFlip(p=0.5),
        A.RandomRotate90(p=0.5),
        A.Affine(rotate=(-20, 20), shear=(-5, 5), border_mode=cv2.BORDER_CONSTANT, cval=0, cval_mask=0, p=0.4),
        A.ColorJitter(brightness=0.2, contrast=0.2, saturation=0.2, hue=0.05, p=0.5),
    ])

def normalize_img(img_rgb):
    x = img_rgb.astype(np.float32) / 255.0
    x = (x - IMAGENET_MEAN) / IMAGENET_STD
    return torch.from_numpy(x.transpose(2, 0, 1)).float()

class TUWienMask2FormerDataset(Dataset):
    """
    Loads images & 3-class masks resized to (RESIZE_W, RESIZE_H).
    During training, prioritizes crops that contain non-organic pixels (class 2)
    on 50% of contaminated images to counter the 9.67% class imbalance.
    """
    def __init__(self, df_subset, rgb_to_cls, is_train=True):
        self.df = df_subset.reset_index(drop=True)
        self.rgb_to_cls = rgb_to_cls
        self.is_train = is_train
        self.tfms = get_train_transforms(CONFIG["CROP_SIZE"]) if is_train else None

    def __len__(self):
        return len(self.df)

    def __getitem__(self, i):
        row = self.df.iloc[i]
        img = cv2.cvtColor(cv2.imread(row["image_path"]), cv2.COLOR_BGR2RGB)
        msk = decode_mask_to_3class(row["mask_path"], self.rgb_to_cls)

        img = cv2.resize(img, (CONFIG["RESIZE_W"], CONFIG["RESIZE_H"]), interpolation=cv2.INTER_AREA)
        msk = cv2.resize(msk, (CONFIG["RESIZE_W"], CONFIG["RESIZE_H"]), interpolation=cv2.INTER_NEAREST)

        if self.is_train:
            # Guided crop retry if image has non-organic waste so small dry items are seen frequently
            best_img, best_msk = None, None
            retries = 3 if row["has_non_organic"] == 1 else 1
            for _ in range(retries):
                aug = self.tfms(image=img, mask=msk)
                best_img, best_msk = aug["image"], aug["mask"]
                if (best_msk == 2).sum() >= CONFIG["MIN_OBJ_PIXELS"]:
                    break
            img, msk = best_img, best_msk

        pixel_values = normalize_img(img)
        msk_t = torch.from_numpy(msk.astype(np.int64))

        # Build Mask2Former binary mask_labels & class_labels directly (explicit, zero reduce_labels issues)
        unique_classes = torch.unique(msk_t)
        binary_masks = torch.stack([(msk_t == c).float() for c in unique_classes], dim=0)  # (K, H, W)
        class_labels = unique_classes.long()                                              # (K,)

        return {
            "pixel_values": pixel_values,
            "mask_labels": binary_masks,
            "class_labels": class_labels,
            "gt_mask": msk_t,
            "image_id": row["image_id"],
            "idx": int(row["idx"]),
            "raw_rgb": img,
        }

def m2f_collate_fn(batch):
    return {
        "pixel_values": torch.stack([b["pixel_values"] for b in batch], dim=0),
        "mask_labels": [b["mask_labels"] for b in batch],
        "class_labels": [b["class_labels"] for b in batch],
        "gt_mask": torch.stack([b["gt_mask"] for b in batch], dim=0),
        "image_id": [b["image_id"] for b in batch],
        "idx": [b["idx"] for b in batch],
    }

# Verify dataset & collate function immediately
tmp_ds = TUWienMask2FormerDataset(df_audit[df_audit["fold"] == 0].head(4), RGB_TO_CLS, is_train=True)
tmp_dl = DataLoader(tmp_ds, batch_size=2, collate_fn=m2f_collate_fn)
sample_batch = next(iter(tmp_dl))
print("CELL 5 VERIFICATION:")
print("  pixel_values shape :", tuple(sample_batch["pixel_values"].shape))
print("  mask_labels[0]     :", tuple(sample_batch["mask_labels"][0].shape), "classes:", sample_batch["class_labels"][0].tolist())
print("  mask_labels[1]     :", tuple(sample_batch["mask_labels"][1].shape), "classes:", sample_batch["class_labels"][1].tolist())

# %% [CELL 6]
# ==============================================================================
# CELL 6: MASK2FORMER + SWIN-L MODEL BUILDER & SLIDING-WINDOW TTA INFERENCE
# ==============================================================================
def build_mask2former_swinl():
    model = Mask2FormerForUniversalSegmentation.from_pretrained(
        CONFIG["MODEL_ID"],
        num_labels=CONFIG["NUM_CLASSES"],
        id2label={0: "background", 1: "organic", 2: "non_organic"},
        label2id={"background": 0, "organic": 1, "non_organic": 2},
        ignore_mismatched_sizes=True,
    )
    return model

def make_optimizer_and_scheduler(model, total_steps):
    backbone_params, head_params = [], []
    for name, p in model.named_parameters():
        if not p.requires_grad:
            continue
        if "pixel_level_module.encoder" in name:
            backbone_params.append(p)
        else:
            head_params.append(p)

    optimizer = torch.optim.AdamW([
        {"params": backbone_params, "lr": CONFIG["LR_BACKBONE"]},
        {"params": head_params,     "lr": CONFIG["LR_HEAD"]},
    ], weight_decay=CONFIG["WEIGHT_DECAY"])

    warmup_steps = max(1, int(total_steps * CONFIG["WARMUP_EPOCHS"] / max(1, CONFIG["EPOCHS"])))

    def lr_lambda(step):
        if step < warmup_steps:
            return float(step + 1) / float(warmup_steps)
        progress = float(step - warmup_steps) / float(max(1, total_steps - warmup_steps))
        return max(0.05, 0.5 * (1.0 + math.cos(math.pi * progress)))

    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda)
    return optimizer, scheduler

@torch.no_grad()
def forward_to_semantic_probs(model, pixel_values, out_h, out_w):
    """Converts Mask2Former query logits into calibrated (B, 3, H, W) pixel probabilities."""
    with torch.cuda.amp.autocast(enabled=CONFIG["USE_AMP"]):
        outputs = model(pixel_values=pixel_values)
        class_probs = F.softmax(outputs.class_queries_logits, dim=-1)[..., :-1]  # Drop null class -> (B, Q, C)
        mask_probs  = outputs.masks_queries_logits.sigmoid()                      # (B, Q, h, w)
        sem_scores  = torch.einsum("bqc,bqhw->bchw", class_probs, mask_probs)     # (B, C, h, w)
        sem_scores  = F.interpolate(sem_scores, size=(out_h, out_w), mode="bilinear", align_corners=False)
    sem_scores = sem_scores.float()
    probs = sem_scores / (sem_scores.sum(dim=1, keepdim=True) + 1e-8)
    return probs

@torch.no_grad()
def predict_full_image_probs(model, img_rgb, use_tta=True):
    """
    Exact-scale 512x512 sliding-window inference over 1152x648 image with smooth overlap blending
    + optional horizontal flip TTA. Returns numpy float32 array of shape (3, H, W).
    """
    H, W, _ = img_rgb.shape
    cs = CONFIG["CROP_SIZE"]
    stride = CONFIG["SLIDING_STRIDE"]

    ys = list(range(0, max(1, H - cs + 1), stride))
    if ys[-1] + cs < H:
        ys.append(H - cs)
    xs = list(range(0, max(1, W - cs + 1), stride))
    if xs[-1] + cs < W:
        xs.append(W - cs)

    def _run_pass(rgb_arr):
        acc = torch.zeros((CONFIG["NUM_CLASSES"], H, W), dtype=torch.float32, device=DEVICE)
        cnt = torch.zeros((1, H, W), dtype=torch.float32, device=DEVICE)
        tiles, coords = [], []
        for y in ys:
            for x in xs:
                tiles.append(normalize_img(rgb_arr[y:y+cs, x:x+cs]))
                coords.append((y, x))
        batch_t = torch.stack(tiles, dim=0).to(DEVICE)  # (6, 3, 512, 512)
        tile_probs = forward_to_semantic_probs(model, batch_t, cs, cs)
        for k, (y, x) in enumerate(coords):
            acc[:, y:y+cs, x:x+cs] += tile_probs[k]
            cnt[:, y:y+cs, x:x+cs] += 1.0
        return (acc / cnt).cpu().numpy()

    probs = _run_pass(img_rgb)
    if use_tta:
        probs_flip = _run_pass(np.ascontiguousarray(img_rgb[:, ::-1, :]))
        probs = 0.5 * (probs + probs_flip[:, :, ::-1])
    return probs.astype(np.float32)

# Verify model loading and parameter count
test_model = build_mask2former_swinl()
n_params = sum(p.numel() for p in test_model.parameters()) / 1e6
n_train  = sum(p.numel() for p in test_model.parameters() if p.requires_grad) / 1e6
print(f"CELL 6 VERIFICATION: Loaded {CONFIG['MODEL_ID']}")
print(f"  Total Parameters     : {n_params:.2f} M")
print(f"  Trainable Parameters : {n_train:.2f} M")
del test_model; gc.collect(); torch.cuda.empty_cache()

# %% [CELL 7]
# ==============================================================================
# CELL 7: COMPREHENSIVE EVALUATION METRICS ENGINE (PIXEL + IMAGE + OBJECT)
# ==============================================================================
def compute_confusion_matrix_3x3(gt_mask, pred_mask):
    valid = (gt_mask >= 0) & (gt_mask < 3)
    k = 3 * gt_mask[valid].astype(np.int64) + pred_mask[valid].astype(np.int64)
    return np.bincount(k, minlength=9).reshape(3, 3)

def metrics_from_cm(cm):
    """Computes Table 1A (per-class) and global pixel metrics from a 3x3 confusion matrix."""
    cm = cm.astype(np.float64)
    total = cm.sum()
    per_class = []
    ious, precs, recs, f1s, specs, baccs = [], [], [], [], [], []
    actual_shares, pred_shares = [], []

    for c in range(3):
        tp = cm[c, c]
        fn = cm[c, :].sum() - tp
        fp = cm[:, c].sum() - tp
        tn = total - (tp + fn + fp)

        iou  = tp / (tp + fp + fn) if (tp + fp + fn) > 0 else 1.0
        prec = tp / (tp + fp) if (tp + fp) > 0 else (1.0 if fn == 0 else 0.0)
        rec  = tp / (tp + fn) if (tp + fn) > 0 else (1.0 if fp == 0 else 0.0)
        f1   = 2 * tp / (2 * tp + fp + fn) if (2 * tp + fp + fn) > 0 else 1.0
        spec = tn / (tn + fp) if (tn + fp) > 0 else 1.0
        bacc = (tp + tn) / total if total > 0 else 1.0
        act_pct = 100.0 * (tp + fn) / total
        prd_pct = 100.0 * (tp + fp) / total

        ious.append(iou); precs.append(prec); recs.append(rec)
        f1s.append(f1); specs.append(spec); baccs.append(bacc)
        actual_shares.append(act_pct); pred_shares.append(prd_pct)

        per_class.append({
            "Class": f"{c}: {CONFIG['CLASS_NAMES'][c]}",
            "IoU %": round(100 * iou, 2),
            "F1 / Dice %": round(100 * f1, 2),
            "Precision %": round(100 * prec, 2),
            "Recall %": round(100 * rec, 2),
            "Specificity %": round(100 * spec, 2),
            "Binary Acc %": round(100 * bacc, 2),
            "Actual %": round(act_pct, 2),
            "Predicted %": round(prd_pct, 2),
            "Share Diff %": round(prd_pct - act_pct, 2),
            "Actual Pixels": int(tp + fn),
            "Predicted Pixels": int(tp + fp),
        })

    pixel_acc = 100.0 * np.trace(cm) / total
    miou_3 = 100.0 * np.mean(ious)
    waste_miou = 100.0 * np.mean(ious[1:])
    fwiou = sum((actual_shares[c] / 100.0) * (100.0 * ious[c]) for c in range(3))
    macc = 100.0 * np.mean(recs)
    macro_f1 = 100.0 * np.mean(f1s)

    # Cohen's Kappa from CM
    pe = sum(cm[c, :].sum() * cm[:, c].sum() for c in range(3)) / (total * total)
    po = np.trace(cm) / total
    kappa = 100.0 * (po - pe) / (1.0 - pe + 1e-12)

    # Non-Organic MCC
    tp2 = cm[2, 2]; fn2 = cm[2, :].sum() - tp2; fp2 = cm[:, 2].sum() - tp2; tn2 = total - (tp2 + fn2 + fp2)
    denom = math.sqrt((tp2 + fp2) * (tp2 + fn2) * (tn2 + fp2) * (tn2 + fn2)) + 1e-12
    mcc_nonorg = 100.0 * ((tp2 * tn2) - (fp2 * fn2)) / denom

    org_to_nonorg_far = 100.0 * cm[1, 2] / (cm[1, :].sum() + 1e-12)
    nonorg_to_org_miss = 100.0 * cm[2, 1] / (cm[2, :].sum() + 1e-12)

    global_dict = {
        "pixel_acc": round(pixel_acc, 2),
        "mAcc": round(macc, 2),
        "mIoU_3class": round(miou_3, 2),
        "waste_mIoU": round(waste_miou, 2),
        "fwIoU": round(fwiou, 2),
        "macro_F1": round(macro_f1, 2),
        "cohen_kappa": round(kappa, 2),
        "nonorg_MCC": round(mcc_nonorg, 2),
        "IoU_bg": round(100 * ious[0], 2),
        "IoU_org": round(100 * ious[1], 2),
        "IoU_nonorg": round(100 * ious[2], 2),
        "Prec_nonorg": round(100 * precs[2], 2),
        "Rec_nonorg": round(100 * recs[2], 2),
        "F1_nonorg": round(100 * f1s[2], 2),
        "org_to_nonorg_FAR": round(org_to_nonorg_far, 2),
        "nonorg_to_org_MissRate": round(nonorg_to_org_miss, 2),
    }
    return pd.DataFrame(per_class), global_dict

def evaluate_object_level_nonorg(gt_mask, pred_mask, min_px=20):
    """Connected-component object-level analysis for Non-Organic (Class 2) pieces."""
    gt_lbl = cc_label(gt_mask == 2, connectivity=2)
    pr_lbl = cc_label(pred_mask == 2, connectivity=2)

    gt_regions = [(gt_lbl == i) for i in range(1, gt_lbl.max() + 1) if (gt_lbl == i).sum() >= min_px]
    pr_regions = [(pr_lbl == i) for i in range(1, pr_lbl.max() + 1) if (pr_lbl == i).sum() >= min_px]

    n_gt, n_pr = len(gt_regions), len(pr_regions)
    gt_matched_50, gt_matched_any = 0, 0
    pr_matched_50 = 0
    small_gt, small_hit = 0, 0
    fp_on_org = 0

    gt_matched_flags = [False] * n_gt
    pr_matched_flags = [False] * n_pr

    for gi, gm in enumerate(gt_regions):
        area = int(gm.sum())
        is_small = area <= 500
        if is_small:
            small_gt += 1
        best_iou = 0.0
        best_pi = -1
        any_ovl = False
        for pi, pm in enumerate(pr_regions):
            inter = int((gm & pm).sum())
            if inter > 0:
                any_ovl = True
                union = int((gm | pm).sum())
                iou = inter / (union + 1e-12)
                if iou > best_iou:
                    best_iou = iou
                    best_pi = pi
        if any_ovl:
            gt_matched_any += 1
        if best_iou >= 0.5:
            gt_matched_50 += 1
            gt_matched_flags[gi] = True
            if best_pi >= 0:
                pr_matched_flags[best_pi] = True
            if is_small:
                small_hit += 1

    pr_matched_50 = sum(pr_matched_flags)
    fp_regions = n_pr - pr_matched_50
    for pi, pm in enumerate(pr_regions):
        if not pr_matched_flags[pi]:
            # Check if false predicted region overlaps organic waste
            if (pm & (gt_mask == 1)).sum() > 0:
                fp_on_org += 1

    return {
        "n_gt": n_gt, "n_pr": n_pr,
        "gt_hit_50": gt_matched_50, "gt_hit_any": gt_matched_any,
        "pr_hit_50": pr_matched_50, "fp_regions": fp_regions,
        "fp_on_org": fp_on_org,
        "small_gt": small_gt, "small_hit": small_hit,
    }

def evaluate_predictions_suite(df_subset, pred_probs_dict, split_name="OOF"):
    """
    Runs full Pixel + Image-Level + Object-Level + Per-Image + Failure Bucket evaluation.
    pred_probs_dict: {idx: np.ndarray(3, H, W) float32}
    """
    total_cm = np.zeros((3, 3), dtype=np.int64)
    per_image_rows = []
    obj_totals = defaultdict(int)
    bucket_single = {"gt": 0, "hit": 0}
    bucket_crowded = {"gt": 0, "hit": 0}

    img_y_true, img_y_score, img_y_pred = [], [], []

    for _, row in df_subset.iterrows():
        idx = int(row["idx"])
        gt = decode_mask_to_3class(row["mask_path"], RGB_TO_CLS)
        gt = cv2.resize(gt, (CONFIG["RESIZE_W"], CONFIG["RESIZE_H"]), interpolation=cv2.INTER_NEAREST)

        probs = pred_probs_dict[idx]  # (3, H, W)
        pred = np.argmax(probs, axis=0).astype(np.uint8)

        cm = compute_confusion_matrix_3x3(gt, pred)
        total_cm += cm
        _, g = metrics_from_cm(cm)
        obj = evaluate_object_level_nonorg(gt, pred, CONFIG["MIN_OBJ_PIXELS"])

        for k, v in obj.items():
            obj_totals[k] += v
        if obj["n_gt"] == 1:
            bucket_single["gt"] += obj["n_gt"]; bucket_single["hit"] += obj["gt_hit_50"]
        elif obj["n_gt"] > 6:
            bucket_crowded["gt"] += obj["n_gt"]; bucket_crowded["hit"] += obj["gt_hit_50"]

        # Image-level contamination (exclude empty background images for ROC/Acc)
        nonorg_prob_score = float(np.percentile(probs[2], 99.5))
        pred_has_nonorg = int((pred == 2).sum() >= CONFIG["MIN_OBJ_PIXELS"])
        if row["img_type"] != "empty_background":
            img_y_true.append(int(row["has_non_organic"]))
            img_y_score.append(nonorg_prob_score)
            img_y_pred.append(pred_has_nonorg)

        per_image_rows.append({
            "idx": idx,
            "image_id": row["image_id"],
            "fold": int(row["fold"]),
            "img_type": row["img_type"],
            "has_non_organic": int(row["has_non_organic"]),
            "gt_nonorg_px": int((gt == 2).sum()),
            "pred_nonorg_px": int((pred == 2).sum()),
            "pixel_acc": g["pixel_acc"],
            "mIoU_3class": g["mIoU_3class"],
            "fwIoU": g["fwIoU"],
            "macro_F1": g["macro_F1"],
            "IoU_bg": g["IoU_bg"],
            "IoU_org": g["IoU_org"],
            "IoU_nonorg": g["IoU_nonorg"],
            "Prec_nonorg": g["Prec_nonorg"],
            "Rec_nonorg": g["Rec_nonorg"],
            "n_gt_pieces": obj["n_gt"],
            "n_pred_pieces": obj["n_pr"],
            "fp_pieces": obj["fp_regions"],
            "nonorg_prob_p995": round(nonorg_prob_score, 4),
        })

    df_per_img = pd.DataFrame(per_image_rows).fillna(0.0)
    assert df_per_img.isna().sum().sum() == 0, "NaN found in per-image metrics!"

    df_table_1a, global_px = metrics_from_cm(total_cm)

    # Image-level metrics
    yt, ys, yp = np.array(img_y_true), np.array(img_y_score), np.array(img_y_pred)
    img_roc = 100.0 * roc_auc_score(yt, ys) if len(np.unique(yt)) > 1 else 0.0
    tp_i = int(((yt == 1) & (yp == 1)).sum())
    tn_i = int(((yt == 0) & (yp == 0)).sum())
    fp_i = int(((yt == 0) & (yp == 1)).sum())
    fn_i = int(((yt == 1) & (yp == 0)).sum())
    img_acc  = 100.0 * (tp_i + tn_i) / max(1, len(yt))
    img_sens = 100.0 * tp_i / max(1, tp_i + fn_i)
    img_spec = 100.0 * tn_i / max(1, tn_i + fp_i)
    img_bal  = 0.5 * (img_sens + img_spec)
    img_prec = 100.0 * tp_i / max(1, tp_i + fp_i)
    img_f1   = 2 * img_prec * img_sens / max(1e-8, img_prec + img_sens)

    # Object-level metrics
    obj_rec_50  = 100.0 * obj_totals["gt_hit_50"]  / max(1, obj_totals["n_gt"])
    obj_rec_any = 100.0 * obj_totals["gt_hit_any"] / max(1, obj_totals["n_gt"])
    obj_prec_50 = 100.0 * obj_totals["pr_hit_50"]  / max(1, obj_totals["n_pr"])
    fp_per_img  = obj_totals["fp_regions"] / max(1, len(df_subset))

    df_table_1b = pd.DataFrame([
        ("1. Pixel-Level (Global)", "Overall Pixel Accuracy", f"{global_px['pixel_acc']:.2f}%"),
        ("1. Pixel-Level (Global)", "Mean Class Accuracy (mAcc)", f"{global_px['mAcc']:.2f}%"),
        ("1. Pixel-Level (Global)", "3-Class Mean IoU (mIoU)", f"{global_px['mIoU_3class']:.2f}%"),
        ("1. Pixel-Level (Global)", "Waste-Only Mean IoU (Org + Non-Org)", f"{global_px['waste_mIoU']:.2f}%"),
        ("1. Pixel-Level (Global)", "Frequency-Weighted IoU (fwIoU)", f"{global_px['fwIoU']:.2f}%"),
        ("1. Pixel-Level (Global)", "Macro F1 / Dice Score (3-Class)", f"{global_px['macro_F1']:.2f}%"),
        ("1. Pixel-Level (Global)", "Multi-Class Cohen's Kappa", f"{global_px['cohen_kappa']:.2f}%"),
        ("1. Pixel-Level (Global)", "Non-Organic MCC", f"{global_px['nonorg_MCC']:.2f}%"),
        ("1. Pixel-Level (Global)", "Organic -> Non-Organic False Alarm Rate", f"{global_px['org_to_nonorg_FAR']:.2f}%"),
        ("1. Pixel-Level (Global)", "Non-Organic -> Organic Miss Rate", f"{global_px['nonorg_to_org_MissRate']:.2f}%"),
        ("2. Image-Level (Contamination)", "Image-Level ROC-AUC", f"{img_roc:.2f}%"),
        ("2. Image-Level (Contamination)", "Image-Level Classification Accuracy", f"{img_acc:.2f}%"),
        ("2. Image-Level (Contamination)", "Image-Level Balanced Accuracy", f"{img_bal:.2f}%"),
        ("2. Image-Level (Contamination)", "Image-Level Sensitivity (Recall)", f"{img_sens:.2f}%"),
        ("2. Image-Level (Contamination)", "Image-Level Specificity", f"{img_spec:.2f}%"),
        ("2. Image-Level (Contamination)", "Image-Level Precision | F1", f"Prec: {img_prec:.2f}% | F1: {img_f1:.2f}%"),
        ("3. Object-Level (Waste Pieces)", "Object Detection Recall (IoU >= 0.5)", f"{obj_rec_50:.2f}%"),
        ("3. Object-Level (Waste Pieces)", "Object Detection Recall (Any Overlap)", f"{obj_rec_any:.2f}%"),
        ("3. Object-Level (Waste Pieces)", "Object Detection Precision (IoU >= 0.5)", f"{obj_prec_50:.2f}%"),
        ("3. Object-Level (Waste Pieces)", "False-Alarm Pieces per Image", f"{fp_per_img:.2f} pieces/img"),
    ], columns=["Evaluation Level", "Metric Name", "Score / Value"])

    df_failure = pd.DataFrame([
        {"Failure Bucket": "Small Non-Organic Pieces (<=500 px)", "GT Pieces": obj_totals["small_gt"],
         "Detected (IoU>=0.5)": obj_totals["small_hit"],
         "Recall %": round(100 * obj_totals["small_hit"] / max(1, obj_totals["small_gt"]), 2)},
        {"Failure Bucket": "Single-Piece Images (n=1)", "GT Pieces": bucket_single["gt"],
         "Detected (IoU>=0.5)": bucket_single["hit"],
         "Recall %": round(100 * bucket_single["hit"] / max(1, bucket_single["gt"]), 2)},
        {"Failure Bucket": "Crowded Images (>6 pieces)", "GT Pieces": bucket_crowded["gt"],
         "Detected (IoU>=0.5)": bucket_crowded["hit"],
         "Recall %": round(100 * bucket_crowded["hit"] / max(1, bucket_crowded["gt"]), 2)},
        {"Failure Bucket": "False Predicted Regions Overlapping Organic", "GT Pieces": obj_totals["fp_regions"],
         "Detected (IoU>=0.5)": obj_totals["fp_on_org"],
         "Recall %": round(100 * obj_totals["fp_on_org"] / max(1, obj_totals["fp_regions"]), 2)},
    ])

    summary_scalars = {
        **global_px,
        "img_roc_auc": round(img_roc, 2), "img_acc": round(img_acc, 2),
        "img_bal_acc": round(img_bal, 2), "img_sens": round(img_sens, 2),
        "img_spec": round(img_spec, 2), "img_prec": round(img_prec, 2), "img_f1": round(img_f1, 2),
        "obj_rec_50": round(obj_rec_50, 2), "obj_rec_any": round(obj_rec_any, 2),
        "obj_prec_50": round(obj_prec_50, 2), "fp_per_img": round(fp_per_img, 2),
    }
    return {
        "cm": total_cm, "table_1a": df_table_1a, "table_1b": df_table_1b,
        "per_image": df_per_img, "failure_buckets": df_failure,
        "scalars": summary_scalars, "img_yt": yt, "img_ys": ys
    }

print("CELL 7 VERIFICATION: Metrics Engine loaded successfully (Pixel + Image + Object + Failure Buckets).")

# %% [CELL 8]
# ==============================================================================
# CELL 8: CONFUSION MATRIX DASHBOARD & 4-COLUMN ERROR PANEL PLOTTERS
# ==============================================================================
PALETTE_RGB = np.array([[40, 40, 45], [46, 204, 113], [231, 76, 60]], dtype=np.uint8)

def plot_confusion_dashboard(cm, table_1a, global_dict, title_str, save_path, show_plot=True):
    fig = plt.figure(figsize=(18, 9), facecolor="white")
    gs = fig.add_gridspec(2, 2, width_ratios=[1.05, 1.35], height_ratios=[1.05, 1.0], wspace=0.22, hspace=0.30)

    fig.suptitle(
        f"{title_str}\n"
        f"Overall Pixel Acc: {global_dict['pixel_acc']:.2f}%  |  "
        f"3-Class mIoU: {global_dict['mIoU_3class']:.2f}%  |  "
        f"Waste-Only mIoU: {global_dict['waste_mIoU']:.2f}%  |  "
        f"Macro F1: {global_dict['macro_F1']:.2f}%  |  "
        f"Non-Organic IoU: {global_dict['IoU_nonorg']:.2f}%",
        fontsize=13, fontweight="bold", y=0.98
    )

    # 1. Left: Normalized Pixel Confusion Matrix
    ax_cm = fig.add_subplot(gs[:, 0])
    cm_pct = 100.0 * cm / np.maximum(cm.sum(axis=1, keepdims=True), 1)
    annot = np.empty((3, 3), dtype=object)
    for r in range(3):
        for c in range(3):
            tag = "[CORRECT]" if r == c else "[ERROR]"
            annot[r, c] = f"{cm_pct[r, c]:.2f}%\n({int(cm[r, c]):,} px)\n{tag}"

    sns.heatmap(
        cm_pct, annot=annot, fmt="", cmap="Blues", cbar=False, ax=ax_cm,
        xticklabels=["Pred:\nBackground", "Pred:\nOrganic", "Pred:\nNon-Organic"],
        yticklabels=["Actual (GT):\nBackground", "Actual (GT):\nOrganic", "Actual (GT):\nNon-Organic"],
        annot_kws={"size": 10, "weight": "bold"}, linewidths=1, linecolor="#CBD5E1"
    )
    ax_cm.set_title("Pixel Confusion Matrix (Row % & Exact Pixel Counts)", fontsize=12, fontweight="bold", pad=12)

    # 2. Top-Right: Complete Per-Class Metrics Table
    ax_tbl = fig.add_subplot(gs[0, 1])
    ax_tbl.axis("off")
    cols = ["Class", "IoU %", "Precision %", "Recall %", "F1 / Dice %", "Specificity %", "Actual %", "Predicted %"]
    tbl_df = table_1a[cols].copy()
    macro_row = pd.DataFrame([{
        "Class": "Macro Average", "IoU %": global_dict["mIoU_3class"],
        "Precision %": round(table_1a["Precision %"].mean(), 2),
        "Recall %": global_dict["mAcc"], "F1 / Dice %": global_dict["macro_F1"],
        "Specificity %": round(table_1a["Specificity %"].mean(), 2),
        "Actual %": 100.0, "Predicted %": 100.0
    }])
    tbl_show = pd.concat([tbl_df, macro_row], ignore_index=True)

    table = ax_tbl.table(
        cellText=tbl_show.values, colLabels=tbl_show.columns,
        loc="center", cellLoc="center"
    )
    table.auto_set_font_size(False)
    table.set_fontsize(9.5)
    table.scale(1.0, 1.85)
    for (r, c), cell in table.get_celld().items():
        if r == 0:
            cell.set_facecolor("#1E293B"); cell.set_text_props(color="white", weight="bold")
        elif r == len(tbl_show):
            cell.set_facecolor("#F0FDF4"); cell.set_text_props(weight="bold")
        else:
            cell.set_facecolor("#FFFFFF" if r % 2 == 1 else "#F8FAFC")
    ax_tbl.set_title("Per-Class & Macro Segmentation Metrics", fontsize=12, fontweight="bold", pad=8)

    # 3. Bottom-Right: Actual vs Predicted Class Share Bar Chart
    ax_bar = fig.add_subplot(gs[1, 1])
    x = np.arange(3)
    w = 0.35
    act_vals = table_1a["Actual %"].values
    prd_vals = table_1a["Predicted %"].values
    b1 = ax_bar.bar(x - w/2, act_vals, w, label="Actual (GT %)", color="#334155")
    b2 = ax_bar.bar(x + w/2, prd_vals, w, label="Predicted %", color=["#64748B", "#2ECC71", "#E74C3C"])
    for bars in [b1, b2]:
        for bar in bars:
            h = bar.get_height()
            ax_bar.text(bar.get_x() + bar.get_width()/2, h + 1.0, f"{h:.1f}%", ha="center", va="bottom", fontsize=9, fontweight="bold")
    ax_bar.set_xticks(x); ax_bar.set_xticklabels(["Background", "Organic (Wet)", "Non-Organic (Dry)"], fontweight="bold")
    ax_bar.set_ylabel("Pixel Share (%)")
    ax_bar.set_ylim(0, max(act_vals.max(), prd_vals.max()) + 12)
    ax_bar.set_title("Actual vs. Predicted Pixel Distribution (%)", fontsize=11, fontweight="bold")
    ax_bar.legend()
    ax_bar.grid(axis="y", linestyle="--", alpha=0.4)

    plt.savefig(save_path, dpi=150, bbox_inches="tight", facecolor="white")
    if show_plot:
        plt.show()
    else:
        plt.close(fig)

def save_4col_visual_panel(img_rgb, gt_mask, pred_mask, tag_title, image_id, fold_label, save_path, show_plot=False):
    cm = compute_confusion_matrix_3x3(gt_mask, pred_mask)
    t1a, g = metrics_from_cm(cm)

    # Build blended overlays + Error Map (Red=FP NonOrg, Blue=Missed NonOrg, Yellow=Other error)
    gt_vis  = cv2.addWeighted(img_rgb, 0.50, PALETTE_RGB[gt_mask], 0.50, 0)
    pr_vis  = cv2.addWeighted(img_rgb, 0.50, PALETTE_RGB[pred_mask], 0.50, 0)
    err_vis = (img_rgb * 0.35).astype(np.uint8)
    fp_nonorg = (pred_mask == 2) & (gt_mask != 2)
    fn_nonorg = (gt_mask == 2) & (pred_mask != 2)
    other_err = (gt_mask != pred_mask) & (~fp_nonorg) & (~fn_nonorg)
    err_vis[other_err] = [255, 215, 0]   # Yellow
    err_vis[fn_nonorg] = [0, 145, 255]   # Blue = Missed Non-Organic
    err_vis[fp_nonorg] = [255, 25, 25]   # Red  = False Alarm Non-Organic

    fig = plt.figure(figsize=(18, 6.2), facecolor="white")
    gs = fig.add_gridspec(2, 4, height_ratios=[3.2, 1.15], hspace=0.18, wspace=0.06)

    fig.suptitle(
        f"{tag_title} | {image_id} | {fold_label}\n"
        f"Pixel Acc: {g['pixel_acc']:.2f}%  |  3-Class mIoU: {g['mIoU_3class']:.2f}%  |  "
        f"Macro F1: {g['macro_F1']:.2f}%  |  Non-Organic IoU: {g['IoU_nonorg']:.2f}%",
        fontsize=11.5, fontweight="bold", y=0.98
    )

    panels = [
        (img_rgb, "1. Original Camera Photo"),
        (gt_vis,  f"2. Ground Truth (Org:{t1a.loc[1,'Actual %']:.1f}% | NonOrg:{t1a.loc[2,'Actual %']:.1f}%)"),
        (pr_vis,  f"3. Mask2Former Pred (Org:{t1a.loc[1,'Predicted %']:.1f}% | NonOrg:{t1a.loc[2,'Predicted %']:.1f}%)"),
        (err_vis, f"4. Error Map (Red=FP | Blue=Missed Dry | Yel=Other)"),
    ]
    for col, (im, title) in enumerate(panels):
        ax = fig.add_subplot(gs[0, col])
        ax.imshow(im)
        ax.set_title(title, fontsize=9.5, fontweight="bold")
        ax.axis("off")

    ax_t = fig.add_subplot(gs[1, :])
    ax_t.axis("off")
    cols = ["Class", "Actual %", "Predicted %", "IoU %", "Precision %", "Recall %", "F1 / Dice %", "Specificity %"]
    tbl = ax_t.table(cellText=t1a[cols].values, colLabels=cols, loc="center", cellLoc="center")
    tbl.auto_set_font_size(False); tbl.set_fontsize(9); tbl.scale(1.0, 1.45)
    for (r, c), cell in tbl.get_celld().items():
        if r == 0:
            cell.set_facecolor("#1E293B"); cell.set_text_props(color="white", weight="bold")
        elif r == 2:
            cell.set_facecolor("#ECFDF5")
        elif r == 3:
            cell.set_facecolor("#FEF2F2")

    plt.savefig(save_path, dpi=130, bbox_inches="tight", facecolor="white")
    if show_plot:
        plt.show()
    else:
        plt.close(fig)

print("CELL 8 VERIFICATION: Dashboard & 4-Column Visual Panel plotters ready.")

# %% [CELL 9]
# ==============================================================================
# NEW CELL (BETWEEN CELL 8 & CELL 9): VERIFY FOLD 0 + RAM SPEED BOOST
# ==============================================================================
# 1. Confirm Fold 0 checkpoint & history are safe on disk
print("Saved Checkpoints  :", [p.name for p in (OUT_DIR / "checkpoints").glob("*.pt")])
print("Saved History CSVs :", [p.name for p in (OUT_DIR / "training_logs").glob("*.csv")])

# 2. Speed optimizations for Folds 1-4
torch.backends.cudnn.deterministic = False
torch.backends.cudnn.benchmark = True
CONFIG["EPOCHS"] = 16
CONFIG["EARLY_STOP_PATIENCE"] = 5

# 3. Pre-cache all 450 resized images & masks in RAM (~1.3 GB) to eliminate slow disk reads
print("Pre-caching all 450 images & masks into RAM...")
t0 = time.time()
IMG_CACHE, MSK_CACHE = {}, {}
for _, row in df_audit.iterrows():
    idx = int(row["idx"])
    img = cv2.cvtColor(cv2.imread(row["image_path"]), cv2.COLOR_BGR2RGB)
    msk = decode_mask_to_3class(row["mask_path"], RGB_TO_CLS)
    IMG_CACHE[idx] = cv2.resize(img, (CONFIG["RESIZE_W"], CONFIG["RESIZE_H"]), interpolation=cv2.INTER_AREA)
    MSK_CACHE[idx] = cv2.resize(msk, (CONFIG["RESIZE_W"], CONFIG["RESIZE_H"]), interpolation=cv2.INTER_NEAREST)
print(f"Done! Cached {len(IMG_CACHE)} images in {time.time() - t0:.1f}s.")

# 4. Faster Dataset (reads from RAM + runs ColorJitter only once after crop)
GEO_TFMS = A.Compose([
    A.RandomScale(scale_limit=(-0.25, 0.35), p=0.7),
    A.PadIfNeeded(min_height=CONFIG["CROP_SIZE"], min_width=CONFIG["CROP_SIZE"],
                  border_mode=cv2.BORDER_CONSTANT, value=0, mask_value=0),
    A.RandomCrop(height=CONFIG["CROP_SIZE"], width=CONFIG["CROP_SIZE"]),
    A.HorizontalFlip(p=0.5),
    A.VerticalFlip(p=0.5),
    A.RandomRotate90(p=0.5),
    A.Affine(rotate=(-20, 20), shear=(-5, 5), border_mode=cv2.BORDER_CONSTANT, cval=0, cval_mask=0, p=0.4),
])
COLOR_TFMS = A.ColorJitter(brightness=0.2, contrast=0.2, saturation=0.2, hue=0.05, p=0.5)

class FastTUWienDataset(Dataset):
    def __init__(self, df_subset, img_cache, msk_cache, is_train=True):
        self.df = df_subset.reset_index(drop=True)
        self.img_cache = img_cache
        self.msk_cache = msk_cache
        self.is_train = is_train

    def __len__(self):
        return len(self.df)

    def __getitem__(self, i):
        row = self.df.iloc[i]
        idx = int(row["idx"])
        img, msk = self.img_cache[idx], self.msk_cache[idx]

        if self.is_train:
            best_img, best_msk = None, None
            retries = 3 if row["has_non_organic"] == 1 else 1
            for _ in range(retries):
                aug = GEO_TFMS(image=img, mask=msk)
                best_img, best_msk = aug["image"], aug["mask"]
                if (best_msk == 2).sum() >= CONFIG["MIN_OBJ_PIXELS"]:
                    break
            img = COLOR_TFMS(image=best_img)["image"]
            msk = best_msk

        pixel_values = normalize_img(img)
        msk_t = torch.from_numpy(msk.astype(np.int64))
        unique_classes = torch.unique(msk_t)
        binary_masks = torch.stack([(msk_t == c).float() for c in unique_classes], dim=0)
        return {
            "pixel_values": pixel_values,
            "mask_labels": binary_masks,
            "class_labels": unique_classes.long(),
            "gt_mask": msk_t,
            "image_id": row["image_id"],
            "idx": idx,
        }

# %% [CELL 10]
# ==============================================================================
# CELL 9 (FIXED & FAST): 5-FOLD GROUPED CV WITH AUTO-RESUME
# ==============================================================================
dev_df = df_audit[df_audit["split"] == "dev"].copy().reset_index(drop=True)

oof_probs = {}
fold_rankings = []
all_histories = {}

for fold in range(CONFIG["N_FOLDS"]):
    print("\n" + "=" * 86)
    print(f"STARTING FOLD {fold} / {CONFIG['N_FOLDS'] - 1}")
    print("=" * 86)

    trn_df = dev_df[dev_df["fold"] != fold].reset_index(drop=True)
    val_df = dev_df[dev_df["fold"] == fold].reset_index(drop=True)
    assert set(trn_df["group_id"]).isdisjoint(set(val_df["group_id"])), "Fold group leakage!"

    print(f"Fold {fold} -> Train: {len(trn_df)} imgs ({trn_df['group_id'].nunique()} groups) | "
          f"Val: {len(val_df)} imgs ({val_df['group_id'].nunique()} groups)")

    ckpt_path = OUT_DIR / f"checkpoints/mask2former_swinl_fold_{fold}_best.pt"
    hist_path = OUT_DIR / f"training_logs/fold_{fold}_history.csv"

    trn_ds = FastTUWienDataset(trn_df, IMG_CACHE, MSK_CACHE, is_train=True)
    trn_dl = DataLoader(
        trn_ds, batch_size=CONFIG["BATCH_SIZE"], shuffle=True,
        num_workers=CONFIG["NUM_WORKERS"], pin_memory=True,
        persistent_workers=True, collate_fn=m2f_collate_fn, drop_last=True
    )

    model = build_mask2former_swinl().to(DEVICE)
    total_opt_steps = max(1, (len(trn_dl) // CONFIG["GRAD_ACCUM"]) * CONFIG["EPOCHS"])
    optimizer, scheduler = make_optimizer_and_scheduler(model, total_opt_steps)
    scaler = torch.cuda.amp.GradScaler(enabled=CONFIG["USE_AMP"])

    history = []
    best_score = -1.0
    best_epoch = 0
    best_val_probs = {}
    no_improve = 0

    # AUTO-RESUME: Skips Fold 0 training and loads your saved 96.56% checkpoint!
    if ckpt_path.exists() and hist_path.exists():
        print(f"  [AUTO-RESUME] Found {ckpt_path.name} -> Skipping training, running TTA OOF eval...")
        ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)
        model.load_state_dict({k: v.float() for k, v in ckpt["state_dict_fp16"].items()})
        model.to(DEVICE).eval()
        best_epoch = ckpt["best_epoch"]
        history = pd.read_csv(hist_path).to_dict("records")
        for _, vrow in val_df.iterrows():
            vidx = int(vrow["idx"])
            best_val_probs[vidx] = predict_full_image_probs(model, IMG_CACHE[vidx], use_tta=CONFIG["USE_TTA_HFLIP"])
    else:
        for epoch in range(1, CONFIG["EPOCHS"] + 1):
            t0 = time.time()
            model.train()
            optimizer.zero_grad(set_to_none=True)
            running_loss, n_steps = 0.0, 0

            for step, batch in enumerate(trn_dl):
                pv = batch["pixel_values"].to(DEVICE, non_blocking=True)
                ml = [m.to(DEVICE, non_blocking=True) for m in batch["mask_labels"]]
                cl = [c.to(DEVICE, non_blocking=True) for c in batch["class_labels"]]

                with torch.cuda.amp.autocast(enabled=CONFIG["USE_AMP"]):
                    outputs = model(pixel_values=pv, mask_labels=ml, class_labels=cl)
                    loss = outputs.loss / CONFIG["GRAD_ACCUM"]

                scaler.scale(loss).backward()
                running_loss += float(loss.item() * CONFIG["GRAD_ACCUM"])
                n_steps += 1

                if (step + 1) % CONFIG["GRAD_ACCUM"] == 0 or (step + 1) == len(trn_dl):
                    scaler.unscale_(optimizer)
                    torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                    scaler.step(optimizer)
                    scaler.update()
                    optimizer.zero_grad(set_to_none=True)
                    scheduler.step()

            avg_loss = running_loss / max(1, n_steps)

            # RAM-cached Validation
            model.eval()
            ep_cm = np.zeros((3, 3), dtype=np.int64)
            for _, vrow in val_df.iterrows():
                vidx = int(vrow["idx"])
                vprob = predict_full_image_probs(model, IMG_CACHE[vidx], use_tta=False)
                vpred = np.argmax(vprob, axis=0).astype(np.uint8)
                ep_cm += compute_confusion_matrix_3x3(MSK_CACHE[vidx], vpred)

            _, vg = metrics_from_cm(ep_cm)
            sel_score = 0.6 * vg["mIoU_3class"] + 0.4 * vg["IoU_nonorg"]
            elapsed = time.time() - t0

            history.append({
                "epoch": epoch, "train_loss": round(avg_loss, 4),
                "val_pixel_acc": vg["pixel_acc"], "val_mIoU_3class": vg["mIoU_3class"],
                "val_waste_mIoU": vg["waste_mIoU"], "val_IoU_org": vg["IoU_org"],
                "val_IoU_nonorg": vg["IoU_nonorg"], "val_F1_nonorg": vg["F1_nonorg"],
                "epoch_sec": round(elapsed, 1),
            })

            mark = ""
            if sel_score > best_score:
                best_score = sel_score
                best_epoch = epoch
                no_improve = 0
                mark = "  <-- NEW BEST (saved FP16)"
                fp16_state = {k: v.detach().cpu().half() for k, v in model.state_dict().items()}
                torch.save({
                    "fold": fold, "best_epoch": best_epoch, "best_val_metrics": vg,
                    "model_id": CONFIG["MODEL_ID"], "config": CONFIG,
                    "state_dict_fp16": fp16_state
                }, ckpt_path)
            else:
                no_improve += 1

            print(f"  Ep {epoch:02d}/{CONFIG['EPOCHS']:02d} | Loss: {avg_loss:.4f} | "
                  f"mIoU: {vg['mIoU_3class']:.2f}% | Org IoU: {vg['IoU_org']:.2f}% | "
                  f"Non-Org IoU: {vg['IoU_nonorg']:.2f}% | {elapsed:.0f}s{mark}")

            if no_improve >= CONFIG["EARLY_STOP_PATIENCE"]:
                print(f"  [EARLY STOP] No improvement for {CONFIG['EARLY_STOP_PATIENCE']} epochs.")
                break

        pd.DataFrame(history).to_csv(hist_path, index=False)

        ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)
        model.load_state_dict({k: v.float() for k, v in ckpt["state_dict_fp16"].items()})
        model.to(DEVICE).eval()
        for _, vrow in val_df.iterrows():
            vidx = int(vrow["idx"])
            best_val_probs[vidx] = predict_full_image_probs(model, IMG_CACHE[vidx], use_tta=CONFIG["USE_TTA_HFLIP"])

    oof_probs.update(best_val_probs)
    all_histories[fold] = pd.DataFrame(history)
    fold_eval = evaluate_predictions_suite(val_df, best_val_probs, split_name=f"Fold_{fold}")

    plot_confusion_dashboard(
        fold_eval["cm"], fold_eval["table_1a"], fold_eval["scalars"],
        title_str=f"MASK2FORMER + SWIN-L — VALIDATION FOLD {fold} (Best Epoch: {best_epoch} | Val Images: {len(val_df)})",
        save_path=OUT_DIR / f"oof_evaluation/dashboards/fold_{fold}_dashboard.png",
        show_plot=True
    )

    fold_rankings.append({
        "fold": fold, "val_images": len(val_df), "best_epoch": best_epoch,
        "pixel_acc": fold_eval["scalars"]["pixel_acc"],
        "mIoU_3class": fold_eval["scalars"]["mIoU_3class"],
        "waste_mIoU": fold_eval["scalars"]["waste_mIoU"],
        "IoU_bg": fold_eval["scalars"]["IoU_bg"],
        "IoU_org": fold_eval["scalars"]["IoU_org"],
        "IoU_nonorg": fold_eval["scalars"]["IoU_nonorg"],
        "Prec_nonorg": fold_eval["scalars"]["Prec_nonorg"],
        "Rec_nonorg": fold_eval["scalars"]["Rec_nonorg"],
        "F1_nonorg": fold_eval["scalars"]["F1_nonorg"],
        "obj_rec_50": fold_eval["scalars"]["obj_rec_50"],
        "obj_prec_50": fold_eval["scalars"]["obj_prec_50"],
    })

    del model, optimizer, scheduler, scaler, trn_dl, trn_ds
    gc.collect(); torch.cuda.empty_cache()

df_fold_rank = pd.DataFrame(fold_rankings).sort_values(["mIoU_3class", "IoU_nonorg"], ascending=False)
df_fold_rank.to_csv(OUT_DIR / "oof_evaluation/fold_ranking_table.csv", index=False)
print("\n5-FOLD PERFORMANCE RANKING (Mask2Former + Swin-L):")
display(df_fold_rank)

# %% [CELL 11]
# ==============================================================================
# CELL 10: TRAINING CURVES ACROSS ALL 5 FOLDS
# ==============================================================================
fig, axes = plt.subplots(1, 3, figsize=(18, 5), facecolor="white")
colors = ["#14532D", "#0284C7", "#D97706", "#7C3AED", "#DC2626"]

for f in range(CONFIG["N_FOLDS"]):
    h = all_histories[f]
    axes[0].plot(h["epoch"], h["train_loss"], marker="o", ms=3, color=colors[f], label=f"Fold {f}")
    axes[1].plot(h["epoch"], h["val_mIoU_3class"], marker="o", ms=3, color=colors[f], label=f"Fold {f}")
    axes[2].plot(h["epoch"], h["val_IoU_nonorg"], marker="o", ms=3, color=colors[f], label=f"Fold {f}")

axes[0].set_title("Training Loss per Epoch", fontweight="bold"); axes[0].set_xlabel("Epoch"); axes[0].set_ylabel("Loss")
axes[1].set_title("Validation 3-Class mIoU (%)", fontweight="bold"); axes[1].set_xlabel("Epoch"); axes[1].set_ylabel("mIoU %")
axes[2].set_title("Validation Non-Organic (Dry) IoU (%)", fontweight="bold"); axes[2].set_xlabel("Epoch"); axes[2].set_ylabel("IoU %")

for ax in axes:
    ax.grid(True, linestyle="--", alpha=0.4)
    ax.legend()

plt.suptitle("Mask2Former + Swin-L — 5-Fold Grouped Cross-Validation Learning Curves", fontsize=13, fontweight="bold")
plt.tight_layout()
plt.savefig(OUT_DIR / "training_logs/training_curves_all_folds.png", dpi=150, bbox_inches="tight")
plt.show()

# %% [CELL 12]
# ==============================================================================
# CELL 11: COMBINED 5-FOLD OUT-OF-FOLD (OOF) EVALUATION & CALIBRATION
# ==============================================================================
oof_eval = evaluate_predictions_suite(dev_df, oof_probs, split_name="OOF_Combined")

# Save Tables 1A, 1B, 1C, Per-Image CSV, Failure Buckets
oof_eval["table_1a"].to_csv(OUT_DIR / "oof_evaluation/oof_table_1a_per_class.csv", index=False)
oof_eval["table_1b"].to_csv(OUT_DIR / "oof_evaluation/oof_table_1b_summary_metrics.csv", index=False)
pd.DataFrame(
    oof_eval["cm"],
    index=["GT_Background", "GT_Organic", "GT_NonOrganic"],
    columns=["Pred_Background", "Pred_Organic", "Pred_NonOrganic"]
).to_csv(OUT_DIR / "oof_evaluation/oof_table_1c_confusion_matrix.csv")
oof_eval["per_image"].to_csv(OUT_DIR / "oof_evaluation/oof_per_image_metrics.csv", index=False)
oof_eval["failure_buckets"].to_csv(OUT_DIR / "oof_evaluation/oof_failure_buckets.csv", index=False)

# Plot Combined OOF Dashboard
plot_confusion_dashboard(
    oof_eval["cm"], oof_eval["table_1a"], oof_eval["scalars"],
    title_str=f"MASK2FORMER + SWIN-L — ALL 5 FOLDS COMBINED (OUT-OF-FOLD | Dev Images: {len(dev_df)})",
    save_path=OUT_DIR / "oof_evaluation/dashboards/oof_combined_dashboard.png",
    show_plot=True
)

# Threshold Sweep & ROC/PR Calibration Curves for Non-Organic Class
thresh_rows = []
for thr in np.linspace(0.10, 0.90, 17):
    cm_t = np.zeros((3, 3), dtype=np.int64)
    for _, row in dev_df.iterrows():
        gt = cv2.resize(decode_mask_to_3class(row["mask_path"], RGB_TO_CLS),
                        (CONFIG["RESIZE_W"], CONFIG["RESIZE_H"]), interpolation=cv2.INTER_NEAREST)
        pr_p = oof_probs[int(row["idx"])]
        pred = np.argmax(pr_p[:2], axis=0).astype(np.uint8)
        pred[pr_p[2] >= thr] = 2
        cm_t += compute_confusion_matrix_3x3(gt, pred)
    _, g_t = metrics_from_cm(cm_t)
    thresh_rows.append({"threshold": round(float(thr), 2), "IoU_nonorg": g_t["IoU_nonorg"],
                        "Prec_nonorg": g_t["Prec_nonorg"], "Rec_nonorg": g_t["Rec_nonorg"],
                        "F1_nonorg": g_t["F1_nonorg"], "mIoU_3class": g_t["mIoU_3class"]})
df_thresh = pd.DataFrame(thresh_rows)
df_thresh.to_csv(OUT_DIR / "oof_evaluation/oof_threshold_calibration.csv", index=False)

fig, axes = plt.subplots(1, 2, figsize=(14, 5), facecolor="white")
fpr, tpr, _ = roc_curve(oof_eval["img_yt"], oof_eval["img_ys"])
axes[0].plot(fpr, tpr, lw=2.5, color="#14532D", label=f"ROC-AUC = {oof_eval['scalars']['img_roc_auc']:.2f}%")
axes[0].plot([0, 1], [0, 1], "--", color="gray")
axes[0].set_title("OOF Image-Level Contamination ROC Curve", fontweight="bold")
axes[0].set_xlabel("False Positive Rate"); axes[0].set_ylabel("True Positive Rate"); axes[0].legend(); axes[0].grid(alpha=0.3)

axes[1].plot(df_thresh["threshold"], df_thresh["IoU_nonorg"], marker="o", label="Non-Org IoU %", color="#DC2626")
axes[1].plot(df_thresh["threshold"], df_thresh["Prec_nonorg"], marker="s", label="Non-Org Precision %", color="#0284C7")
axes[1].plot(df_thresh["threshold"], df_thresh["Rec_nonorg"], marker="^", label="Non-Org Recall %", color="#16A34A")
axes[1].set_title("Non-Organic Probability Threshold Sweep (OOF)", fontweight="bold")
axes[1].set_xlabel("Non-Organic Probability Threshold"); axes[1].set_ylabel("Score (%)"); axes[1].legend(); axes[1].grid(alpha=0.3)
plt.tight_layout()
plt.savefig(OUT_DIR / "oof_evaluation/oof_roc_pr_calibration.png", dpi=150, bbox_inches="tight")
plt.show()

print("\nTABLE 1A — OOF PER-CLASS SEGMENTATION METRICS:")
display(oof_eval["table_1a"])
print("\nTABLE 1B — OOF PIXEL, IMAGE & OBJECT-LEVEL METRICS:")
display(oof_eval["table_1b"])
print("\nOOF FAILURE ANALYSIS BUCKETS:")
display(oof_eval["failure_buckets"])

# %% [CELL 13]
# ==============================================================================
# CELL 12: UNTOUCHED LOCKED HOLD-OUT TEST EVALUATION (INDIVIDUAL + ENSEMBLE)
# ==============================================================================
test_df = df_audit[df_audit["split"] == "locked_test"].copy().reset_index(drop=True)
print(f"Evaluating on {len(test_df)} strictly untouched Locked Hold-Out Test images "
      f"({test_df['group_id'].nunique()} unseen groups)...")

# Pre-load resized test images once for fast inference across all 5 fold models
test_images_rgb = {}
for _, row in test_df.iterrows():
    im = cv2.cvtColor(cv2.imread(row["image_path"]), cv2.COLOR_BGR2RGB)
    test_images_rgb[int(row["idx"])] = cv2.resize(im, (CONFIG["RESIZE_W"], CONFIG["RESIZE_H"]), interpolation=cv2.INTER_AREA)

indiv_test_rows = []
ensemble_probs = {int(row["idx"]): np.zeros((3, CONFIG["RESIZE_H"], CONFIG["RESIZE_W"]), dtype=np.float32)
                  for _, row in test_df.iterrows()}

for fold in range(CONFIG["N_FOLDS"]):
    ckpt = torch.load(OUT_DIR / f"checkpoints/mask2former_swinl_fold_{fold}_best.pt", map_location="cpu", weights_only=False)
    model = build_mask2former_swinl()
    model.load_state_dict({k: v.float() for k, v in ckpt["state_dict_fp16"].items()})
    model.to(DEVICE).eval()

    fold_test_probs = {}
    for idx, img_rgb in test_images_rgb.items():
        p = predict_full_image_probs(model, img_rgb, use_tta=CONFIG["USE_TTA_HFLIP"])
        fold_test_probs[idx] = p
        ensemble_probs[idx] += p / CONFIG["N_FOLDS"]

    fe = evaluate_predictions_suite(test_df, fold_test_probs, split_name=f"LockedTest_Fold_{fold}")
    plot_confusion_dashboard(
        fe["cm"], fe["table_1a"], fe["scalars"],
        title_str=f"LOCKED TEST SET — INDIVIDUAL MODEL FOLD {fold} (Test Images: {len(test_df)})",
        save_path=OUT_DIR / f"test_evaluation/dashboards/test_fold_{fold}_dashboard.png",
        show_plot=False
    )

    indiv_test_rows.append({
        "model": f"Fold_{fold}_Single",
        "pixel_acc": fe["scalars"]["pixel_acc"],
        "mAcc": fe["scalars"]["mAcc"],
        "mIoU_3class": fe["scalars"]["mIoU_3class"],
        "waste_mIoU": fe["scalars"]["waste_mIoU"],
        "IoU_org": fe["scalars"]["IoU_org"],
        "IoU_nonorg": fe["scalars"]["IoU_nonorg"],
        "F1_nonorg": fe["scalars"]["F1_nonorg"],
        "img_roc_auc": fe["scalars"]["img_roc_auc"],
        "obj_rec_50": fe["scalars"]["obj_rec_50"],
        "obj_prec_50": fe["scalars"]["obj_prec_50"],
    })
    print(f"  [Way 1] Fold {fold} on Locked Test -> mIoU: {fe['scalars']['mIoU_3class']:.2f}% | "
          f"Non-Org IoU: {fe['scalars']['IoU_nonorg']:.2f}% | Obj Recall@0.5: {fe['scalars']['obj_rec_50']:.2f}%")

    del model; gc.collect(); torch.cuda.empty_cache()

# Way 1 Summary: Individual Fold Mean ± Std
df_indiv = pd.DataFrame(indiv_test_rows)
mean_row = {"model": "Individual_MEAN"}
std_row  = {"model": "Individual_STD"}
for col in df_indiv.columns[1:]:
    mean_row[col] = round(df_indiv[col].mean(), 2)
    std_row[col]  = round(df_indiv[col].std(), 2)

# Way 2: 5-Fold Probability Ensemble Evaluation
ens_eval = evaluate_predictions_suite(test_df, ensemble_probs, split_name="LockedTest_Ensemble")
ens_row = {
    "model": "5-Fold_ENSEMBLE",
    "pixel_acc": ens_eval["scalars"]["pixel_acc"],
    "mAcc": ens_eval["scalars"]["mAcc"],
    "mIoU_3class": ens_eval["scalars"]["mIoU_3class"],
    "waste_mIoU": ens_eval["scalars"]["waste_mIoU"],
    "IoU_org": ens_eval["scalars"]["IoU_org"],
    "IoU_nonorg": ens_eval["scalars"]["IoU_nonorg"],
    "F1_nonorg": ens_eval["scalars"]["F1_nonorg"],
    "img_roc_auc": ens_eval["scalars"]["img_roc_auc"],
    "obj_rec_50": ens_eval["scalars"]["obj_rec_50"],
    "obj_prec_50": ens_eval["scalars"]["obj_prec_50"],
}
df_test_summary = pd.concat([df_indiv, pd.DataFrame([mean_row, std_row, ens_row])], ignore_index=True)
df_test_summary.to_csv(OUT_DIR / "test_evaluation/test_individual_folds_summary.csv", index=False)

# Save Ensemble Tables 1A, 1B, 1C, Per-Image, Failure Buckets
ens_eval["table_1a"].to_csv(OUT_DIR / "test_evaluation/test_ensemble_table_1a_per_class.csv", index=False)
ens_eval["table_1b"].to_csv(OUT_DIR / "test_evaluation/test_ensemble_table_1b_summary_metrics.csv", index=False)
pd.DataFrame(
    ens_eval["cm"],
    index=["GT_Background", "GT_Organic", "GT_NonOrganic"],
    columns=["Pred_Background", "Pred_Organic", "Pred_NonOrganic"]
).to_csv(OUT_DIR / "test_evaluation/test_ensemble_table_1c_confusion_matrix.csv")
ens_eval["per_image"].to_csv(OUT_DIR / "test_evaluation/test_ensemble_per_image_metrics.csv", index=False)
ens_eval["failure_buckets"].to_csv(OUT_DIR / "test_evaluation/test_ensemble_failure_buckets.csv", index=False)

# Display Ensemble Confusion Matrix Dashboard
plot_confusion_dashboard(
    ens_eval["cm"], ens_eval["table_1a"], ens_eval["scalars"],
    title_str=f"MASK2FORMER + SWIN-L — LOCKED HOLD-OUT TEST SET (5-FOLD ENSEMBLE | {len(test_df)} Unseen Images)",
    save_path=OUT_DIR / "test_evaluation/dashboards/test_ensemble_dashboard.png",
    show_plot=True
)

print("\nLOCKED HOLD-OUT TEST SET: WAY 1 (INDIVIDUAL MEAN ± STD) vs. WAY 2 (5-FOLD ENSEMBLE):")
display(df_test_summary)
print("\nLOCKED TEST ENSEMBLE — COMPLETE METRICS (TABLE 1B):")
display(ens_eval["table_1b"])

# %% [CELL 14]
# ==============================================================================
# CELL 13: GENERATE VISUAL PANELS & SAVE EVERY SAMPLE OUTPUT (OOF + TEST)
# ==============================================================================
def select_and_export_cases(df_per_img, df_src, probs_dict, out_base_dir, prefix_tag, preview_count=2):
    src_map = df_src.set_index("idx")
    contam = df_per_img[df_per_img["has_non_organic"] == 1].sort_values("IoU_nonorg", ascending=False)
    pure   = df_per_img[df_per_img["has_non_organic"] == 0].sort_values("pred_nonorg_px", ascending=False)

    mid = len(contam) // 2
    selections = {
        "best_cases":        contam.head(6),
        "average_cases":     contam.iloc[max(0, mid - 3): mid + 3],
        "worst_cases":       contam.tail(6).sort_values("IoU_nonorg", ascending=True),
        "false_alarm_cases": pure.head(6),
    }

    for cat, sub_df in selections.items():
        cat_dir = out_base_dir / f"visual_panels/{cat}"
        for rank, (_, r) in enumerate(sub_df.iterrows(), 1):
            idx = int(r["idx"])
            srow = src_map.loc[idx]
            img = cv2.resize(cv2.cvtColor(cv2.imread(srow["image_path"]), cv2.COLOR_BGR2RGB),
                             (CONFIG["RESIZE_W"], CONFIG["RESIZE_H"]), interpolation=cv2.INTER_AREA)
            gt  = cv2.resize(decode_mask_to_3class(srow["mask_path"], RGB_TO_CLS),
                             (CONFIG["RESIZE_W"], CONFIG["RESIZE_H"]), interpolation=cv2.INTER_NEAREST)
            pred = np.argmax(probs_dict[idx], axis=0).astype(np.uint8)
            show_now = (rank <= preview_count and cat in ["best_cases", "worst_cases"])
            save_4col_visual_panel(
                img, gt, pred,
                tag_title=f"[{prefix_tag} {cat.upper()} #{rank}]",
                image_id=r["image_id"],
                fold_label=f"Fold {int(r['fold'])}" if int(r["fold"]) >= 0 else "Locked Test (Ensemble)",
                save_path=cat_dir / f"{cat}_{rank:02d}_{r['image_id']}.png",
                show_plot=show_now
            )

# 1. Curated Best/Avg/Worst/False-Alarm Panels for BOTH OOF and Locked Test
print("Generating curated 4-column panels for OOF & Locked Test Set...")
select_and_export_cases(oof_eval["per_image"], dev_df, oof_probs, OUT_DIR / "oof_evaluation", "OOF", preview_count=1)
select_and_export_cases(ens_eval["per_image"], test_df, ensemble_probs, OUT_DIR / "test_evaluation", "TEST", preview_count=1)

# 2. Save EVERY SINGLE Locked Test Sample Panel + Raw Mask PNG (~68 images)
if CONFIG["SAVE_ALL_TEST_PANELS"]:
    test_all_dir = OUT_DIR / "test_evaluation/all_test_sample_panels"
    for k, (_, row) in enumerate(test_df.iterrows(), 1):
        idx = int(row["idx"])
        img = test_images_rgb[idx]
        gt  = cv2.resize(decode_mask_to_3class(row["mask_path"], RGB_TO_CLS),
                         (CONFIG["RESIZE_W"], CONFIG["RESIZE_H"]), interpolation=cv2.INTER_NEAREST)
        pred = np.argmax(ensemble_probs[idx], axis=0).astype(np.uint8)
        save_4col_visual_panel(
            img, gt, pred,
            tag_title=f"[TEST SAMPLE {k:02d}/{len(test_df)}]",
            image_id=row["image_id"], fold_label="Locked Test (5-Fold Ensemble)",
            save_path=test_all_dir / f"test_{k:03d}_{row['image_id']}.png",
            show_plot=False
        )
        # Also save raw 3-class prediction mask PNG (0, 1, 2) for downstream robotic/audit scripts
        cv2.imwrite(str(test_all_dir / f"mask_{k:03d}_{row['image_id']}.png"), pred)
    print(f"Saved full 4-column panels & raw masks for ALL {len(test_df)} Locked Test images!")

# 3. Save compact overlay strip + raw mask PNG for EVERY SINGLE OOF image (~382 images)
if CONFIG["SAVE_ALL_OOF_OVERLAYS"]:
    oof_all_dir = OUT_DIR / "oof_evaluation/all_oof_sample_outputs"
    for _, row in dev_df.iterrows():
        idx = int(row["idx"])
        img = cv2.resize(cv2.cvtColor(cv2.imread(row["image_path"]), cv2.COLOR_BGR2RGB),
                         (CONFIG["RESIZE_W"], CONFIG["RESIZE_H"]), interpolation=cv2.INTER_AREA)
        gt  = cv2.resize(decode_mask_to_3class(row["mask_path"], RGB_TO_CLS),
                         (CONFIG["RESIZE_W"], CONFIG["RESIZE_H"]), interpolation=cv2.INTER_NEAREST)
        pred = np.argmax(oof_probs[idx], axis=0).astype(np.uint8)

        # Save lightweight 3-panel JPEG strip (Raw | GT | Pred) at 50% width so all 382 fit in ~25 MB
        w_s, h_s = 384, 216
        r_s = cv2.resize(img, (w_s, h_s))
        g_s = cv2.addWeighted(r_s, 0.5, cv2.resize(PALETTE_RGB[gt], (w_s, h_s), interpolation=cv2.INTER_NEAREST), 0.5, 0)
        p_s = cv2.addWeighted(r_s, 0.5, cv2.resize(PALETTE_RGB[pred], (w_s, h_s), interpolation=cv2.INTER_NEAREST), 0.5, 0)
        strip = np.concatenate([r_s, g_s, p_s], axis=1)
        cv2.imwrite(str(oof_all_dir / f"oof_f{int(row['fold'])}_{row['image_id']}.jpg"),
                    cv2.cvtColor(strip, cv2.COLOR_RGB2BGR), [int(cv2.IMWRITE_JPEG_QUALITY), 85])
        cv2.imwrite(str(oof_all_dir / f"mask_f{int(row['fold'])}_{row['image_id']}.png"), pred)
    print(f"Saved compact strips & raw masks for ALL {len(dev_df)} OOF images!")

# %% [CELL 15]
# ==============================================================================
# CELL 14: INFERENCE LATENCY (MS/IMG, FPS) & PEAK VRAM BENCHMARK
# ==============================================================================

ckpt0 = torch.load(OUT_DIR / "checkpoints/mask2former_swinl_fold_0_best.pt", map_location="cpu", weights_only=False)
bench_model = build_mask2former_swinl()
bench_model.load_state_dict({k: v.float() for k, v in ckpt0["state_dict_fp16"].items()})
bench_model.to(DEVICE).eval()

sample_img = next(iter(test_images_rgb.values()))

# Warmup
for _ in range(3):
    _ = predict_full_image_probs(bench_model, sample_img, use_tta=False)
if torch.cuda.is_available():
    torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats()

# Benchmark 1: Single-Pass Resized 512x512 (Fastest live mode)
t_512 = []
inp_512 = normalize_img(cv2.resize(sample_img, (512, 512))).unsqueeze(0).to(DEVICE)
for _ in range(20):
    t0 = time.perf_counter()
    _ = forward_to_semantic_probs(bench_model, inp_512, 512, 512)
    if torch.cuda.is_available(): torch.cuda.synchronize()
    t_512.append((time.perf_counter() - t0) * 1000.0)

# Benchmark 2: Sliding-Window 1152x648 (No TTA)
t_sw = []
for _ in range(10):
    t0 = time.perf_counter()
    _ = predict_full_image_probs(bench_model, sample_img, use_tta=False)
    if torch.cuda.is_available(): torch.cuda.synchronize()
    t_sw.append((time.perf_counter() - t0) * 1000.0)

# Benchmark 3: Sliding-Window 1152x648 (With H-Flip TTA)
t_tta = []
for _ in range(10):
    t0 = time.perf_counter()
    _ = predict_full_image_probs(bench_model, sample_img, use_tta=True)
    if torch.cuda.is_available(): torch.cuda.synchronize()
    t_tta.append((time.perf_counter() - t0) * 1000.0)

peak_vram_gb = torch.cuda.max_memory_allocated() / 1e9 if torch.cuda.is_available() else 0.0
n_params_m = sum(p.numel() for p in bench_model.parameters()) / 1e6

df_bench = pd.DataFrame([
    {"Mode": "Single Model (512x512 Direct)", "Latency (ms/img)": round(np.mean(t_512), 1),
     "Throughput (FPS)": round(1000.0 / np.mean(t_512), 2), "Peak VRAM (GB)": round(peak_vram_gb, 2), "Params (M)": round(n_params_m, 1)},
    {"Mode": "Single Model (1152x648 Sliding Window)", "Latency (ms/img)": round(np.mean(t_sw), 1),
     "Throughput (FPS)": round(1000.0 / np.mean(t_sw), 2), "Peak VRAM (GB)": round(peak_vram_gb, 2), "Params (M)": round(n_params_m, 1)},
    {"Mode": "Single Model (1152x648 SW + H-Flip TTA)", "Latency (ms/img)": round(np.mean(t_tta), 1),
     "Throughput (FPS)": round(1000.0 / np.mean(t_tta), 2), "Peak VRAM (GB)": round(peak_vram_gb, 2), "Params (M)": round(n_params_m, 1)},
    {"Mode": "5-Fold Ensemble (1152x648 SW + TTA)", "Latency (ms/img)": round(5 * np.mean(t_tta), 1),
     "Throughput (FPS)": round(1000.0 / (5 * np.mean(t_tta)), 2), "Peak VRAM (GB)": round(peak_vram_gb, 2), "Params (M)": round(5 * n_params_m, 1)},
])
df_bench.to_csv(OUT_DIR / "benchmarks/inference_speed_vram_benchmark.csv", index=False)
display(df_bench)

del bench_model; gc.collect(); torch.cuda.empty_cache()

# %% [CELL 16]
# ==============================================================================
# CELL 15: MASTER LEADERBOARD COMPARISON & EXECUTIVE README GENERATOR
# ==============================================================================
indiv_mean = df_test_summary[df_test_summary["model"] == "Individual_MEAN"].iloc[0]
indiv_std  = df_test_summary[df_test_summary["model"] == "Individual_STD"].iloc[0]

df_leaderboard = pd.DataFrame([
    {
        "Experiment": "1. TU Wien Paper (Wolling et al., IoT 2024)",
        "Model": "Mask2Former + Swin-L (MMSeg)",
        "Evaluation Split": "Single fixed 360/45/45 split (45 test)",
        "Pixel Acc %": "98.24 (mAcc)",
        "3-Class mIoU %": "96.43",
        "Non-Org IoU %": "Not reported",
        "Obj Recall@0.5 %": "Not reported",
    },
    {
        "Experiment": "2. Your Previous Baseline (SegFormer-B2)",
        "Model": "SegFormer-B2 (ADE20K)",
        "Evaluation Split": "Grouped 5-Fold OOF (all 450 imgs)",
        "Pixel Acc %": "97.71",
        "3-Class mIoU %": "91.98",
        "Non-Org IoU %": "83.65",
        "Obj Recall@0.5 %": "43.21",
    },
    {
        "Experiment": "3. NEW Mask2Former + Swin-L (5-Fold OOF)",
        "Model": "Mask2Former + Swin-L (HF)",
        "Evaluation Split": f"Grouped 5-Fold OOF ({len(dev_df)} dev imgs)",
        "Pixel Acc %": f"{oof_eval['scalars']['pixel_acc']:.2f}",
        "3-Class mIoU %": f"{oof_eval['scalars']['mIoU_3class']:.2f}",
        "Non-Org IoU %": f"{oof_eval['scalars']['IoU_nonorg']:.2f}",
        "Obj Recall@0.5 %": f"{oof_eval['scalars']['obj_rec_50']:.2f}",
    },
    {
        "Experiment": "4. NEW Mask2Former + Swin-L (Locked Test — Individual)",
        "Model": "Mask2Former + Swin-L (Single Fold)",
        "Evaluation Split": f"Untouched Locked Test ({len(test_df)} imgs, Mean ± Std)",
        "Pixel Acc %": f"{indiv_mean['pixel_acc']:.2f} ± {indiv_std['pixel_acc']:.2f}",
        "3-Class mIoU %": f"{indiv_mean['mIoU_3class']:.2f} ± {indiv_std['mIoU_3class']:.2f}",
        "Non-Org IoU %": f"{indiv_mean['IoU_nonorg']:.2f} ± {indiv_std['IoU_nonorg']:.2f}",
        "Obj Recall@0.5 %": f"{indiv_mean['obj_rec_50']:.2f} ± {indiv_std['obj_rec_50']:.2f}",
    },
    {
        "Experiment": "5. NEW Mask2Former + Swin-L (Locked Test — 5-Fold Ensemble)",
        "Model": "Mask2Former + Swin-L (5-Model Vote)",
        "Evaluation Split": f"Untouched Locked Test ({len(test_df)} imgs, Ensemble)",
        "Pixel Acc %": f"{ens_eval['scalars']['pixel_acc']:.2f}",
        "3-Class mIoU %": f"{ens_eval['scalars']['mIoU_3class']:.2f}",
        "Non-Org IoU %": f"{ens_eval['scalars']['IoU_nonorg']:.2f}",
        "Obj Recall@0.5 %": f"{ens_eval['scalars']['obj_rec_50']:.2f}",
    },
])
df_leaderboard.to_csv(OUT_DIR / "benchmarks/final_comparison_leaderboard.csv", index=False)

readme_md = f"""# EcoSort AI — Mask2Former + Swin-L (TU Wien Dataset) Results

## 1. Leakage-Free Split Design
- **Total Dataset:** {len(df_audit)} images grouped into {df_audit['group_id'].nunique()} near-duplicate/time clusters.
- **Locked Hold-Out Test Set:** {len(test_df)} images ({test_df['group_id'].nunique()} whole groups) — never seen during training, checkpointing, or CV.
- **5-Fold Grouped CV Set:** {len(dev_df)} images ({dev_df['group_id'].nunique()} whole groups) — strictly zero overlap with Locked Test or across folds.
- **Reusability:** Use `manifest/split_manifest.csv` directly in your SegFormer-B2 notebook for a 100% identical train/val/test comparison.

## 2. Headline Comparison Table
{df_leaderboard.to_markdown(index=False)}

## 3. Inference Speed & Deployment Trade-Off
{df_bench.to_markdown(index=False)}

## 4. Folder Contents
- `checkpoints/`: 5 best FP16 fold checkpoints (`mask2former_swinl_fold_0_best.pt` ... `fold_4_best.pt`).
- `oof_evaluation/`: Per-fold & combined OOF confusion matrix dashboards, Tables 1A/1B/1C, threshold calibration, failure buckets, curated panels, and outputs for all {len(dev_df)} OOF images.
- `test_evaluation/`: Individual Fold Mean ± Std and 5-Fold Ensemble results on the {len(test_df)} untouched test images, dashboards, and full 4-column panels for every single test image.
"""
(OUT_DIR / "README_SUMMARY.md").write_text(readme_md, encoding="utf-8")

print("MASTER COMPARISON LEADERBOARD:")
display(df_leaderboard)
print("\nSaved README_SUMMARY.md successfully.")

# %% [CELL 17]
# ==============================================================================
# CELL 16: PACKAGE EVERYTHING INTO DOWNLOADABLE ZIP ARCHIVES
# ==============================================================================
ZIP_COMPLETE = Path("/kaggle/working/tuwien_mask2former_swinl_COMPLETE_with_checkpoints.zip")
ZIP_REPORTS  = Path("/kaggle/working/tuwien_mask2former_swinl_REPORTS_ONLY.zip")

def make_zip(src_dir, zip_path, include_checkpoints=True):
    file_count = 0
    with zipfile.ZipFile(zip_path, "w", compression=zipfile.ZIP_DEFLATED, compresslevel=4) as zf:
        for fp in sorted(src_dir.rglob("*")):
            if fp.is_dir():
                continue
            rel = fp.relative_to(src_dir)
            if (not include_checkpoints) and rel.parts[0] == "checkpoints":
                continue
            zf.write(fp, arcname=str(rel))
            file_count += 1
    size_mb = zip_path.stat().st_size / (1024 * 1024)
    return file_count, size_mb

n_rep, mb_rep = make_zip(OUT_DIR, ZIP_REPORTS, include_checkpoints=False)
n_all, mb_all = make_zip(OUT_DIR, ZIP_COMPLETE, include_checkpoints=True)

print("=" * 82)
print("EXPORT COMPLETE — READY FOR KAGGLE DOWNLOAD")
print("=" * 82)
print(f"1. COMPLETE ZIP (with all 5 FP16 Checkpoints + ALL OOF & Test samples):")
print(f"   Path  : {ZIP_COMPLETE}")
print(f"   Files : {n_all} files | Size: {mb_all:.1f} MB ({mb_all/1024:.2f} GB)")
print("-" * 82)
print(f"2. LIGHTWEIGHT REPORTS-ONLY ZIP (CSVs, Dashboards, Visual Panels, No Checkpoints):")
print(f"   Path  : {ZIP_REPORTS}")
print(f"   Files : {n_rep} files | Size: {mb_rep:.1f} MB")
print("=" * 82)

# %% [CELL 18]
import os
from IPython.display import FileLink, display

os.chdir("/kaggle/working")

print("1. Download ALL Reports, Dashboards, CSVs & Sample Panels (84.6 MB):")
display(FileLink("tuwien_mask2former_swinl_REPORTS_ONLY.zip"))

print("\n2. Download Individual FP16 Checkpoints (~400 MB each):")
for f in range(5):
    rel_path = f"tuwien_mask2former_outputs/checkpoints/mask2former_swinl_fold_{f}_best.pt"
    if os.path.exists(rel_path):
        display(FileLink(rel_path))

print("\n3. Direct Link to Full 2.08 GB Complete ZIP:")
display(FileLink("tuwien_mask2former_swinl_COMPLETE_with_checkpoints.zip"))

# %% [CELL 19]


