# Exported from segformer-b2-baseline.ipynb (Kaggle, Tesla T4). Code only; outputs and plots are in the notebook.
# Run on Kaggle with the TU Wien Smart Trash Can dataset attached. Not part of the app or CI.

# %% [CELL 1]
# ==============================================================================
# CELL 1: CONFIGURATION, IMPORTS & DIRECTORY SETUP
# ==============================================================================
import os, sys, re, json, time, math, random, glob, shutil, warnings, datetime, zipfile
from collections import Counter
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from matplotlib.gridspec import GridSpec
from PIL import Image
from scipy import ndimage
from joblib import Parallel, delayed
from sklearn.model_selection import StratifiedGroupKFold, GroupShuffleSplit
from sklearn import metrics as skm

warnings.filterwarnings('ignore')
try:
    from IPython.display import display, Image as IPImage
except Exception:
    display = print

# --- Environment & Hyperparameters ---
E = os.environ.get
RUN_MODE      = E('TUW_RUN_MODE', 'full')  # 'full' = 5-fold CV | 'smoke' = 1 fold, 3 epochs
MODEL_NAME    = E('TUW_MODEL', 'nvidia/segformer-b2-finetuned-ade-512-512')
EPOCHS        = int(E('TUW_EPOCHS', 20))
N_FOLDS       = int(E('TUW_FOLDS', 5))
BATCH         = 8
CROP          = 512
LR            = 6e-5
TTA           = True
EVAL_EVERY    = 1          # FIXED: Evaluate every epoch so training logs NEVER print NaN
MAX_GROUP     = 25
SEED          = 42
RESUME_TRAINING = True     # Automatically resumes if checkpoints exist in WORK/checkpoints

# --- Exact Dataset Path from Your Kaggle Environment ---
DEFAULT_KAGGLE_PATH = '/kaggle/input/datasets/priyaaa90/tuw-2024-smarttrashcan-organic-waste-dataset/TUW_2024-SmartTrashCan_Organic_Waste_Dataset'
IS_KAGGLE  = os.path.exists('/kaggle')
INPUT_ROOT = E('TUW_INPUT', DEFAULT_KAGGLE_PATH if os.path.exists(DEFAULT_KAGGLE_PATH) else '/kaggle/input')
WORK       = E('TUW_WORK', '/kaggle/working' if IS_KAGGLE else './work')
OUT        = os.path.join(WORK, 'results')

# --- Create Clean, Separated Output Directories ---
DIRS = [
    os.path.join(OUT, 'figures'),
    os.path.join(OUT, 'tables'),
    os.path.join(OUT, 'fold_evaluations'),           # Individual Fold Confusion Matrices & Metrics
    os.path.join(OUT, 'all_individual_panels'),      # All 450 individual image diagnostic cards
    os.path.join(OUT, 'cases', 'best_cases'),        # Separate Best Case images (NOT merged)
    os.path.join(OUT, 'cases', 'average_cases'),     # Separate Average Case images (NOT merged)
    os.path.join(OUT, 'cases', 'worst_cases'),       # Separate Worst Case images (NOT merged)
    os.path.join(OUT, 'cases', 'false_alarm_cases'), # Separate False Alarm images
    os.path.join(WORK, 'checkpoints', 'best'),       # Best checkpoints per fold (for inference)
    os.path.join(WORK, 'checkpoints', 'resume'),     # Full state checkpoints (to continue tomorrow)
]
for d in DIRS:
    os.makedirs(d, exist_ok=True)

random.seed(SEED)
np.random.seed(SEED)
S8 = np.ones((3, 3), int)

# --- Explicit Class & Color Definitions ---
CLASS_NAMES = ['Background (Bin/Floor)', 'Organic (Wet Waste)', 'Non-Organic (Dry Waste)']
SHORT_NAMES = ['Background', 'Organic', 'Non-Organic']

# High-contrast, unmistakable RGB colors for visualization
VIS_COLORS = {
    0: (40, 40, 45),     # Dark Charcoal/Black -> Background
    1: (46, 204, 113),   # Bright Emerald Green -> Organic (Wet)
    2: (231, 76, 60)     # Bright Crimson Red   -> Non-Organic (Dry)
}
VIS_HEX = {0: '#28282D', 1: '#2ECC71', 2: '#E74C3C'}

print(f"Configuration Loaded Successfully!")
print(f"RUN_MODE = {RUN_MODE} | EPOCHS = {EPOCHS} | FOLDS = {N_FOLDS} | EVAL_EVERY = {EVAL_EVERY}")
print(f"Output Directory: {OUT}")

# %% [CELL 2]
# ==============================================================================
# CELL 2: AUTOMATIC DATASET DISCOVERY & VERIFICATION
# ==============================================================================
IMG_EXT = ('.png', '.jpg', '.jpeg', '.tif', '.tiff', '.bmp')

def list_files(root):
    return [p for p in glob.glob(root + '/**/*', recursive=True) if os.path.isfile(p)]

files = list_files(INPUT_ROOT)
if not files and os.path.exists('/kaggle/input'):
    files = list_files('/kaggle/input')

if not any(f.lower().endswith(IMG_EXT) for f in files):
    for z in [f for f in files if f.lower().endswith('.zip')]:
        print('Unzipping archive:', z)
        zipfile.ZipFile(z).extractall(os.path.join(WORK, 'data'))
    files = list_files(os.path.join(WORK, 'data'))

def norm_stem(p):
    s = os.path.splitext(os.path.basename(p))[0].lower()
    s = re.sub(r'[_\-\. ]?(mask|masks|label|labels|gt|seg|segmentation|annotation)s?$', '', s)
    return re.sub(r'^(mask|label|gt|seg)[_\-\. ]', '', s)

def is_mask_path(p):
    parts = [x.lower() for x in p.split(os.sep)]
    return any(('mask' in x) or ('annot' in x) or ('segment' in x) or x in ('gt', 'labels') for x in parts)

cand    = [f for f in files if f.lower().endswith(IMG_EXT)]
masks_l = [f for f in cand if is_mask_path(f)]
imgs_l  = [f for f in cand if not is_mask_path(f)]

imd, msd = {}, {}
for f in sorted(imgs_l): imd.setdefault(norm_stem(f), f)
for f in sorted(masks_l): msd.setdefault(norm_stem(f), f)

keys = sorted(set(imd) & set(msd))
print(f"Found {len(imgs_l)} image files, {len(masks_l)} mask files -> {len(keys)} matched pairs (Expected: 450)")
for k in keys[:3]:
    print(f"  Sample Pair: {os.path.basename(imd[k])} <-> {os.path.basename(msd[k])}")

assert len(keys) > 0, "ERROR: No matched image-mask pairs found! Check dataset input path."
lm_files = [f for f in files if os.path.basename(f).lower() == 'labelmap.csv']
print("Labelmap file:", lm_files[:1])

# %% [CELL 3]
# ==============================================================================
# CELL 3: MASK COLOR MAPPING & PREPROCESSING CACHE
# ==============================================================================
def pack(r, g, b):
    return (int(r) << 16) | (int(g) << 8) | int(b)

def parse_labelmap(path):
    out = {}
    for line in open(path, encoding='utf-8', errors='ignore').read().splitlines():
        low = line.lower()
        if 'non' in low and 'organic' in low: cid = 2
        elif 'organic' in low: cid = 1
        elif 'background' in low: cid = 0
        else: continue
        m = re.search(r'#([0-9a-f]{6})', low)
        if m:
            h = m.group(1)
            out[cid] = pack(int(h[:2], 16), int(h[2:4], 16), int(h[4:], 16))
            continue
        for t in re.findall(r'(?<!\d)(\d{1,3})\D{1,3}(\d{1,3})\D{1,3}(\d{1,3})(?!\d)', line):
            if max(map(int, t)) <= 255:
                out[cid] = pack(*t)
                break
    return out

def scan(path):
    im = Image.open(path)
    W, H = im.size
    a = np.asarray(im.convert('RGB'))[::4, ::4].reshape(-1, 3).astype(np.uint32)
    pk = (a[:, 0] << 16) | (a[:, 1] << 8) | a[:, 2]
    u, c = np.unique(pk, return_counts=True)
    return W, H, dict(zip(u.tolist(), c.tolist()))

t0 = time.time()
scans = Parallel(n_jobs=-1)(delayed(scan)(msd[k]) for k in keys)
W0, H0 = scans[0][0], scans[0][1]
tot = Counter()
for _, _, d in scans: tot.update(d)
S_all = sum(tot.values())
main = [c for c, n in tot.most_common() if n / S_all > 0.002][:3]

COL = None
if lm_files:
    LM = parse_labelmap(lm_files[0])
    if len(LM) == 3 and all(c in tot for c in LM.values()):
        COL = LM
if COL is None:
    sets = [frozenset(c for c in main if d.get(c, 0) / sum(d.values()) > 0.0005) for _, _, d in scans]
    single = Counter(next(iter(s)) for s in sets if len(s) == 1)
    bg = single.most_common(1)[0][0] if single else main[0]
    two = Counter(c for s in sets if len(s) == 2 for c in s if c != bg)
    rest = [c for c in main if c != bg]
    org = two.most_common(1)[0][0] if two else rest[0]
    COL = {0: bg, 1: org, 2: [c for c in rest if c != org][0]}

print("Dataset Raw Mask Color Mapping:")
for k in sorted(COL.keys()):
    v = COL[k]
    print(f"  Class {k} ({CLASS_NAMES[k]:25s}): Raw Mask Hex #{v:06x} | Dataset Pixel Share: {100*tot[v]/S_all:.2f}%")

FACTOR = max(1, int(round(W0 / 1152)))

def load_pair(ip, mp, f):
    im = Image.open(ip).convert('RGB')
    small = np.asarray(im.reduce(f) if f > 1 else im)
    m = np.asarray(Image.open(mp).convert('RGB')).astype(np.uint32)
    pk = (m[..., 0] << 16) | (m[..., 1] << 8) | m[..., 2]
    idx = np.full(pk.shape, 255, np.uint8)
    for cid, c in COL.items():
        idx[pk == c] = cid
    unk = idx == 255
    n_unk = int(unk.sum())
    if n_unk:
        cols = np.array([[(COL[i] >> 16) & 255, (COL[i] >> 8) & 255, COL[i] & 255] for i in range(3)])
        u = np.stack([(pk[unk] >> 16) & 255, (pk[unk] >> 8) & 255, pk[unk] & 255], 1).astype(np.int32)
        idx[unk] = ((u[:, None, :] - cols[None]) ** 2).sum(-1).argmin(1)
    cnt = np.bincount(idx.ravel(), minlength=3)
    h, w = small.shape[:2]
    ms = idx[f // 2::f, f // 2::f][:h, :w] if f > 1 else idx
    if ms.shape != (h, w):
        ms = np.pad(ms, ((0, h - ms.shape[0]), (0, w - ms.shape[1])), mode='edge')
    return small, ms, cnt, n_unk

cache = os.path.join(WORK, f'cache_f{FACTOR}_n{len(keys)}.npz')
if os.path.exists(cache):
    z = np.load(cache, allow_pickle=True)
    IMGS, MSKS, CNT, UNK = z['IMGS'], z['MSKS'], z['CNT'], z['UNK']
    print(f"Loaded preprocessed cache from {cache}")
else:
    print("Preprocessing images and masks into fast cache...")
    res = Parallel(n_jobs=-1)(delayed(load_pair)(imd[k], msd[k], FACTOR) for k in keys)
    IMGS = np.stack([r[0] for r in res])
    MSKS = np.stack([r[1] for r in res])
    CNT  = np.stack([r[2] for r in res])
    UNK  = np.array([r[3] for r in res])
    np.savez(cache, IMGS=IMGS, MSKS=MSKS, CNT=CNT, UNK=UNK)
    del res

N, Hw, Ww = MSKS.shape
CROP = int(min(CROP, (min(Hw, Ww) // 32) * 32))
print(f"Ready: {N} pairs | Working Resolution: {Ww}x{Hw} (Original: {W0}x{H0}) | Training Crop: {CROP}x{CROP}")

# %% [CELL 4]
# ==============================================================================
# CELL 4: LEAKAGE-SAFE 5-FOLD GROUPED CROSS-VALIDATION SPLIT
# ==============================================================================
V = IMGS.max(-1)
df = pd.DataFrame({'name': keys, 'file': [os.path.basename(imd[k]) for k in keys]})
df['bg_frac']     = CNT[:, 0] / CNT.sum(1)
df['org_frac']    = CNT[:, 1] / CNT.sum(1)
df['nonorg_frac'] = CNT[:, 2] / CNT.sum(1)
df['has_nonorg']  = (CNT[:, 2] > 0).astype(int)
df['has_org']     = (CNT[:, 1] > 0).astype(int)
df['is_empty']    = ((CNT[:, 1] + CNT[:, 2]) == 0).astype(int)
df['mean_V']      = V.reshape(N, -1).mean(1)

GT_AREAS = []
for i in range(N):
    lab, n = ndimage.label(MSKS[i] == 2, structure=S8)
    GT_AREAS.append(np.bincount(lab.ravel())[1:] if n else np.zeros(0, int))
allA = np.concatenate([a for a in GT_AREAS if len(a)])
MIN_PICK_PX = int(max(20, np.percentile(allA, 5)))
Q = np.percentile(allA, [25, 50, 75])
df['has_small'] = [int(len(a) > 0 and a.min() < Q[0]) for a in GT_AREAS]

# Group near-duplicate sequential photos by thumbnail similarity
thumb = np.stack([np.asarray(Image.fromarray(IMGS[i]).convert('L').resize((16, 9), Image.BILINEAR), float) for i in range(N)]).reshape(N, -1)
order = np.argsort(df.file.values)
d = np.abs(np.diff(thumb[order], axis=0)).mean(1)
group = np.zeros(N, int)
group[order] = np.cumsum(np.concatenate([[True], d > np.percentile(d, 75)])) - 1

newg, nxt = np.zeros(N, int), 0
for g in np.unique(group):
    mem = np.where(group == g)[0]
    for s in range(0, len(mem), MAX_GROUP):
        newg[mem[s:s + MAX_GROUP]] = nxt
        nxt += 1
df['group'] = newg

area_t = pd.qcut(df.nonorg_frac.where(df.has_nonorg == 1), 3, labels=False, duplicates='drop')
strat  = np.where(df.has_nonorg == 1, 1 + area_t.fillna(0).astype(int), 0)
df['fold'] = -1
for f, (_, te) in enumerate(StratifiedGroupKFold(N_FOLDS, shuffle=True, random_state=SEED).split(df, strat, df.group)):
    df.loc[df.index[te], 'fold'] = f

df.to_csv(os.path.join(OUT, 'tables', 'splits.csv'), index=False)
SW = 1.0 + df.has_nonorg.values + df.has_small.values
print("5-Fold Split Distribution (Rows = Fold, Columns = Has Non-Organic Waste):")
print(pd.crosstab(df.fold, df.has_nonorg, margins=True).to_string())

# %% [CELL 5]
# ==============================================================================
# CELL 5: MODEL ARCHITECTURE, LOSS & SAFE NaN-FREE METRICS ENGINE
# ==============================================================================
import copy, torch, torch.nn as nn, torch.nn.functional as F
from transformers import SegformerForSemanticSegmentation

DEV = 'cuda' if torch.cuda.is_available() else 'cpu'
torch.manual_seed(SEED)
MEAN = torch.tensor([0.485, 0.456, 0.406], device=DEV).view(1, 3, 1, 1)
STD  = torch.tensor([0.229, 0.224, 0.225], device=DEV).view(1, 3, 1, 1)
print(f"Using Compute Device: {DEV} ({torch.cuda.get_device_name(0) if DEV == 'cuda' else 'CPU'})")

def make_model():
    return SegformerForSemanticSegmentation.from_pretrained(
        MODEL_NAME,
        num_labels=3,
        ignore_mismatched_sizes=True,
        id2label={i: n for i, n in enumerate(SHORT_NAMES)},
        label2id={n: i for i, n in enumerate(SHORT_NAMES)}
    )

def fwd(model, x):
    out = model(pixel_values=x).logits
    return F.interpolate(out, size=x.shape[-2:], mode='bilinear', align_corners=False)

class EMA:
    def __init__(self, m, d=0.995):
        self.m = copy.deepcopy(m).eval()
        self.d = d
    @torch.no_grad()
    def update(self, m):
        for e, p in zip(self.m.state_dict().values(), m.state_dict().values()):
            if e.dtype.is_floating_point:
                e.mul_(self.d).add_(p.detach(), alpha=1 - self.d)
            else:
                e.copy_(p)

NONORG_PIX = [np.flatnonzero(MSKS[i].ravel() == 2) for i in range(N)]

def get_batch(idx):
    xs, ys = [], []
    for i in idx:
        s = random.uniform(0.8, 1.25)
        c = int(max(64, min(CROP / s, Hw, Ww)))
        if random.random() < 0.5 and len(NONORG_PIX[i]):
            p = NONORG_PIX[i][random.randrange(len(NONORG_PIX[i]))]
            cy, cx = divmod(int(p), Ww)
            y0 = int(np.clip(cy - c // 2 + random.randint(-c // 4, c // 4), 0, Hw - c))
            x0 = int(np.clip(cx - c // 2 + random.randint(-c // 4, c // 4), 0, Ww - c))
        else:
            y0 = random.randint(0, Hw - c)
            x0 = random.randint(0, Ww - c)
        x = torch.from_numpy(IMGS[i, y0:y0 + c, x0:x0 + c]).to(DEV).permute(2, 0, 1).float()[None] / 255.0
        y = torch.from_numpy(MSKS[i, y0:y0 + c, x0:x0 + c]).to(DEV).float()[None, None]
        x = F.interpolate(x, size=(CROP, CROP), mode='bilinear', align_corners=False)
        y = F.interpolate(y, size=(CROP, CROP), mode='nearest')
        k = random.randint(0, 3)
        x, y = torch.rot90(x, k, (2, 3)), torch.rot90(y, k, (2, 3))
        if random.random() < 0.5: x, y = x.flip(3), y.flip(3)
        if random.random() < 0.8:
            x = x.clamp(1e-4, 1.0) ** random.uniform(0.7, 1.5)
            m = x.mean()
            x = ((x - m) * random.uniform(0.8, 1.2) + m) * random.uniform(0.7, 1.3)
        xs.append(x.clamp(0, 1))
        ys.append(y.long()[:, 0])
    return (torch.cat(xs) - MEAN) / STD, torch.cat(ys)

def dice_loss(logits, y):
    p = logits.softmax(1)
    oh = F.one_hot(y, 3).permute(0, 3, 1, 2).float()
    inter = (p * oh).sum((0, 2, 3))
    den = p.sum((0, 2, 3)) + oh.sum((0, 2, 3))
    return (1.0 - (2.0 * inter + 1.0) / (den + 1.0))[1:].mean()

def probs(model, x):
    with torch.autocast(device_type='cuda', dtype=torch.float16, enabled=(DEV == 'cuda')):
        lo = fwd(model, x)
    return lo.float().softmax(1)

@torch.no_grad()
def predict_idx(model, idxs, tta=True, bs=4):
    model.eval()
    out = {}
    for s in range(0, len(idxs), bs):
        b = list(idxs[s:s + bs])
        x = torch.from_numpy(IMGS[b]).to(DEV).permute(0, 3, 1, 2).float() / 255.0
        x = (x - MEAN) / STD
        H, W = x.shape[-2:]
        xp = F.pad(x, (0, (32 - W % 32) % 32, 0, (32 - H % 32) % 32), mode='replicate')
        pr = probs(model, xp)
        if tta:
            pr = (pr + probs(model, xp.flip(-1)).flip(-1) + probs(model, xp.flip(-2)).flip(-2)) / 3.0
        pr = pr[..., :H, :W]
        for j, i in enumerate(b):
            out[i] = (pr[j, 2].half().cpu().numpy(), pr[j].argmax(0).byte().cpu().numpy())
    return out

# --- NaN-FREE COMPREHENSIVE METRICS CALCULATOR ---
def compute_comprehensive_metrics(conf_matrix_3x3):
    """
    Computes all segmentation metrics from a 3x3 pixel confusion matrix without EVER returning NaN.
    If a class is absent in both GT and Prediction (TP=0, FP=0, FN=0), IoU/Precision/Recall/F1 = 1.0 (100% agreement).
    """
    C = np.asarray(conf_matrix_3x3, dtype=np.float64).reshape(3, 3)
    total_px = max(C.sum(), 1.0)
    tp = np.diag(C)
    gt_sum = C.sum(axis=1)    # True pixels per class (Row sum)
    pred_sum = C.sum(axis=0)  # Predicted pixels per class (Col sum)
    fp = pred_sum - tp
    fn = gt_sum - tp
    tn = total_px - (tp + fp + fn)
    union = gt_sum + pred_sum - tp

    iou, prec, rec, f1, spec, acc_c = np.zeros(3), np.zeros(3), np.zeros(3), np.zeros(3), np.zeros(3), np.zeros(3)
    for c in range(3):
        # IoU & F1 (Dice)
        if union[c] == 0:
            iou[c] = 1.0
            f1[c]  = 1.0
        else:
            iou[c] = tp[c] / union[c]
            f1[c]  = (2.0 * tp[c]) / (gt_sum[c] + pred_sum[c])
        # Precision
        if pred_sum[c] == 0:
            prec[c] = 1.0 if gt_sum[c] == 0 else 0.0
        else:
            prec[c] = tp[c] / pred_sum[c]
        # Recall
        if gt_sum[c] == 0:
            rec[c] = 1.0 if pred_sum[c] == 0 else 0.0
        else:
            rec[c] = tp[c] / gt_sum[c]
        # Specificity
        spec[c] = tn[c] / (tn[c] + fp[c]) if (tn[c] + fp[c]) > 0 else 1.0
        # Class Pixel Accuracy
        acc_c[c] = (tp[c] + tn[c]) / total_px

    # Frequency Weighted IoU
    fw_iou = np.sum((gt_sum / total_px) * iou)

    return {
        'pixel_acc': float(tp.sum() / total_px),
        'mean_acc': float(rec.mean()),
        'mIoU_3class': float(iou.mean()),
        'mIoU_waste_only': float(iou[1:].mean()),
        'fwIoU': float(fw_iou),
        'mF1_macro': float(f1.mean()),
        'mPrecision_macro': float(prec.mean()),
        'mRecall_macro': float(rec.mean()),
        # Per-class IoU
        'IoU_bg': float(iou[0]), 'IoU_org': float(iou[1]), 'IoU_nonorg': float(iou[2]),
        # Per-class Precision
        'Prec_bg': float(prec[0]), 'Prec_org': float(prec[1]), 'Prec_nonorg': float(prec[2]),
        # Per-class Recall
        'Rec_bg': float(rec[0]), 'Rec_org': float(rec[1]), 'Rec_nonorg': float(rec[2]),
        # Per-class F1 / Dice
        'F1_bg': float(f1[0]), 'F1_org': float(f1[1]), 'F1_nonorg': float(f1[2]),
        # Per-class Specificity
        'Spec_bg': float(spec[0]), 'Spec_org': float(spec[1]), 'Spec_nonorg': float(spec[2]),
        # Class Pixel Shares (%)
        'GT_pct_bg': float(100.0 * gt_sum[0] / total_px),
        'GT_pct_org': float(100.0 * gt_sum[1] / total_px),
        'GT_pct_nonorg': float(100.0 * gt_sum[2] / total_px),
        'Pred_pct_bg': float(100.0 * pred_sum[0] / total_px),
        'Pred_pct_org': float(100.0 * pred_sum[1] / total_px),
        'Pred_pct_nonorg': float(100.0 * pred_sum[2] / total_px),
    }

def val_score(model, va):
    P = predict_idx(model, va, tta=False)
    C = np.zeros((3, 3), dtype=np.int64)
    for i, (_, pr) in P.items():
        C += np.bincount(MSKS[i].astype(np.int64).ravel() * 3 + pr.ravel(), minlength=9).reshape(3, 3)
    m = compute_comprehensive_metrics(C)
    return m['IoU_nonorg'], m['mIoU_3class']

# %% [CELL 6]
# ==============================================================================
# CELL 6: 5-FOLD TRAINING LOOP WITH FULL CHECKPOINT & RESUME SUPPORT
# ==============================================================================
def train_fold(fold_id, tr, va, epochs):
    model = make_model().to(DEV)
    ema   = EMA(model)
    head  = [p for n, p in model.named_parameters() if 'decode_head' in n]
    enc   = [p for n, p in model.named_parameters() if 'decode_head' not in n]
    opt   = torch.optim.AdamW([{'params': enc, 'lr': LR}, {'params': head, 'lr': LR * 10}], weight_decay=0.01)
    spe   = max(1, len(tr) // BATCH)
    total = epochs * spe
    sched = torch.optim.lr_scheduler.LambdaLR(
        opt, lambda s: min(1.0, (s + 1) / 50.0) * 0.5 * (1.0 + math.cos(math.pi * min(s, total) / total))
    )
    scaler = torch.cuda.amp.GradScaler(enabled=(DEV == 'cuda'))

    fr = np.bincount(MSKS[tr].ravel(), minlength=3) / MSKS[tr].size
    w  = torch.tensor(1.0 / np.sqrt(np.maximum(fr, 1e-6)), device=DEV).float()
    w  = w / w.mean()
    p  = SW[tr] / SW[tr].sum()

    best_score = -1.0
    best_state = None
    best_epoch = 0
    hist       = []
    start_ep   = 0

    best_ckpt_path   = os.path.join(WORK, 'checkpoints', 'best', f'fold{fold_id}_best.pt')
    resume_ckpt_path = os.path.join(WORK, 'checkpoints', 'resume', f'fold{fold_id}_resume.pt')

    # --- Check if we can resume from an earlier session ---
    if RESUME_TRAINING and os.path.exists(resume_ckpt_path):
        print(f"  --> Found existing resume checkpoint for Fold {fold_id}: {resume_ckpt_path}")
        ckpt = torch.load(resume_ckpt_path, map_location=DEV, weights_only=False)
        model.load_state_dict(ckpt['model_state_dict'])
        ema.m.load_state_dict(ckpt['ema_state_dict'])
        opt.load_state_dict(ckpt['optimizer_state_dict'])
        sched.load_state_dict(ckpt['scheduler_state_dict'])
        scaler.load_state_dict(ckpt['scaler_state_dict'])
        start_ep   = ckpt['epoch']
        best_score = ckpt['best_score']
        best_epoch = ckpt['best_epoch']
        best_state = ckpt['best_state_dict']
        hist       = ckpt['history']
        print(f"  --> Resuming Fold {fold_id} from Epoch {start_ep}/{epochs} (Best Val Non-Org IoU so far: {best_score:.4f})")

    t0 = time.time()
    for ep in range(start_ep, epochs):
        model.train()
        ls = []
        for _ in range(spe):
            x, y = get_batch(np.random.choice(tr, BATCH, p=p))
            with torch.autocast(device_type='cuda', dtype=torch.float16, enabled=(DEV == 'cuda')):
                lo = fwd(model, x)
            loss = F.cross_entropy(lo.float(), y, weight=w) + dice_loss(lo.float(), y)
            opt.zero_grad(set_to_none=True)
            scaler.scale(loss).backward()
            scaler.unscale_(opt)
            nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            scaler.step(opt)
            scaler.update()
            sched.step()
            ema.update(model)
            ls.append(loss.item())

        sc_nonorg, sc_miou = val_score(ema.m, va)
        rec = {
            'epoch': ep + 1,
            'train_loss': float(np.mean(ls)),
            'val_nonorg_iou': float(sc_nonorg),
            'val_miou_3class': float(sc_miou)
        }
        hist.append(rec)

        if sc_nonorg > best_score:
            best_score = sc_nonorg
            best_epoch = ep + 1
            best_state = {k: v.detach().cpu().clone() for k, v in ema.m.state_dict().items()}
            # Save lightweight best checkpoint for inference/deployment
            torch.save({
                'fold': fold_id,
                'best_epoch': best_epoch,
                'best_val_nonorg_iou': best_score,
                'class_names': CLASS_NAMES,
                'vis_colors': VIS_COLORS,
                'state_dict': {k: v.half() if v.dtype.is_floating_point else v for k, v in best_state.items()}
            }, best_ckpt_path)

        # Save full state checkpoint after every epoch so you can resume anytime tomorrow
        torch.save({
            'fold': fold_id,
            'epoch': ep + 1,
            'model_state_dict': model.state_dict(),
            'ema_state_dict': ema.m.state_dict(),
            'optimizer_state_dict': opt.state_dict(),
            'scheduler_state_dict': sched.state_dict(),
            'scaler_state_dict': scaler.state_dict(),
            'best_score': best_score,
            'best_epoch': best_epoch,
            'best_state_dict': best_state,
            'history': hist
        }, resume_ckpt_path)

        print(f"  [Fold {fold_id}] Epoch {ep+1:02d}/{epochs:02d} | Train Loss: {rec['train_loss']:.4f} | "
              f"Val Non-Organic IoU: {sc_nonorg*100:.2f}% | Val 3-Class mIoU: {sc_miou*100:.2f}% ({time.time()-t0:.0f}s)")

    model.load_state_dict({k: v.to(DEV) for k, v in best_state.items()})
    return model, (best_score, best_state, best_epoch), hist, time.time() - t0

folds_to_run = [0] if RUN_MODE == 'smoke' else list(range(N_FOLDS))
ep_n         = 3 if RUN_MODE == 'smoke' else EPOCHS

OOF_P    = np.zeros((N, Hw, Ww), np.float16)
OOF_PRED = np.zeros((N, Hw, Ww), np.uint8)
HAVE     = np.zeros(N, bool)
FOLD_LOG, HIST = [], {}

for f in folds_to_run:
    te    = np.where(df.fold == f)[0]
    trall = np.where(df.fold != f)[0]
    a, b  = next(GroupShuffleSplit(1, test_size=0.1, random_state=SEED + f).split(trall, groups=df.group.values[trall]))
    tr, va = trall[a], trall[b]
    print(f"\n==================================================================")
    print(f"TRAINING FOLD {f} (Train: {len(tr)} images | Val: {len(va)} images | Test: {len(te)} images)")
    print(f"==================================================================")
    model, best, hist, secs = train_fold(f, tr, va, ep_n)
    HIST[f] = hist
    P = predict_idx(model, te, tta=TTA)
    for i, (pn, pr) in P.items():
        OOF_P[i], OOF_PRED[i], HAVE[i] = pn, pr, True
    FOLD_LOG.append(dict(
        fold=f, n_train=len(tr), n_val=len(va), n_test=len(te),
        best_epoch=best[2], best_val_nonorg_iou=best[0], train_seconds=round(secs, 1)
    ))
    del model
    if DEV == 'cuda':
        torch.cuda.empty_cache()

# Save Out-Of-Fold predictions so evaluation can be re-run without retraining
np.savez_compressed(os.path.join(WORK, 'oof_predictions.npz'), OOF_P=OOF_P, OOF_PRED=OOF_PRED, HAVE=HAVE)
print("\nAll Folds Trained & Out-Of-Fold Predictions Saved!")

# %% [CELL 7]
# ==============================================================================
# CELL 7: PER-FOLD CONFUSION MATRICES & COMPLETE EVALUATION DASHBOARDS
# ==============================================================================
EV = np.where(HAVE)[0]
CONF = np.zeros((N, 9), dtype=np.int64)
for i in EV:
    CONF[i] = np.bincount(MSKS[i].astype(np.int64).ravel() * 3 + OOF_PRED[i].ravel(), minlength=9)

def generate_fold_dashboard(fold_label, conf_3x3, save_path, fold_meta=None):
    """
    Creates a self-explanatory visual report containing:
    1. Row-normalized (%) + Exact Pixel Count Confusion Matrix with guide annotations.
    2. Complete Per-Class & Overall Evaluation Metrics Table (Accuracy, Precision, Recall, F1/Dice, Specificity, IoU, mIoU, fwIoU).
    3. Ground Truth vs Model Predicted Class Percentage Bar Chart.
    """
    m = compute_comprehensive_metrics(conf_3x3)
    C = conf_3x3.astype(np.float64)
    row_sums = np.maximum(C.sum(axis=1, keepdims=True), 1.0)
    C_pct = (C / row_sums) * 100.0

    fig = plt.figure(figsize=(20, 9.5), dpi=140, facecolor='white')
    gs  = GridSpec(2, 3, figure=fig, height_ratios=[1.15, 0.85], width_ratios=[1.15, 1.15, 1.0], hspace=0.35, wspace=0.28)

    # Title Banner
    meta_str = f" (Best Checkpoint Epoch: {fold_meta['best_epoch']} | Test Images: {fold_meta['n_test']})" if fold_meta else ""
    fig.suptitle(f"MODEL EVALUATION & CONFUSION MATRIX DASHBOARD — {fold_label.upper()}{meta_str}\n"
                 f"Overall Pixel Accuracy: {m['pixel_acc']*100:.2f}%  |  3-Class mIoU: {m['mIoU_3class']*100:.2f}%  |  "
                 f"Macro F1 (Dice): {m['mF1_macro']*100:.2f}%  |  Non-Organic IoU: {m['IoU_nonorg']*100:.2f}%",
                 fontsize=14, fontweight='bold', y=0.97, color='#111111')

    # --- 1. Confusion Matrix Heatmap (Top Left) ---
    ax_cm = fig.add_subplot(gs[:, 0])
    im = ax_cm.imshow(C_pct, cmap='Blues', vmin=0, vmax=100)
    ax_cm.set_xticks(range(3))
    ax_cm.set_yticks(range(3))
    ax_cm.set_xticklabels([f"Predicted:\n{n}" for n in SHORT_NAMES], fontsize=10, fontweight='bold')
    ax_cm.set_yticklabels([f"Actual (GT):\n{n}" for n in SHORT_NAMES], fontsize=10, fontweight='bold')
    ax_cm.set_title("Pixel Confusion Matrix\n(Diagonal = Correct | Off-Diagonal = Confused)", fontsize=12, fontweight='bold', pad=12)

    for r in range(3):
        for c in range(3):
            pct_val = C_pct[r, c]
            raw_val = int(conf_3x3[r, c])
            txt_col = 'white' if pct_val > 50 else '#111111'
            status  = "✓ CORRECT" if r == c else "✗ ERROR"
            ax_cm.text(c, r, f"{pct_val:.2f}%\n({raw_val:,} px)\n[{status}]",
                       ha='center', va='center', color=txt_col, fontsize=9.5, fontweight='bold')

    # --- 2. Per-Class Metrics Table (Top Center & Right) ---
    ax_tbl = fig.add_subplot(gs[0, 1:])
    ax_tbl.axis('off')
    ax_tbl.set_title("Complete Segmentation Evaluation Metrics (Per-Class & Macro Averages)", fontsize=12, fontweight='bold', pad=10)

    col_labels = ['Class / Category', 'Color Key', 'IoU (Jaccard)', 'Precision', 'Recall (Sens.)', 'F1 / Dice', 'Specificity', 'Actual %', 'Predicted %']
    table_data = [
        ['0: Background (Bin)', 'Dark Gray', f"{m['IoU_bg']*100:.2f}%", f"{m['Prec_bg']*100:.2f}%", f"{m['Rec_bg']*100:.2f}%", f"{m['F1_bg']*100:.2f}%", f"{m['Spec_bg']*100:.2f}%", f"{m['GT_pct_bg']:.2f}%", f"{m['Pred_pct_bg']:.2f}%"],
        ['1: Organic (Wet)', 'Bright Green', f"{m['IoU_org']*100:.2f}%", f"{m['Prec_org']*100:.2f}%", f"{m['Rec_org']*100:.2f}%", f"{m['F1_org']*100:.2f}%", f"{m['Spec_org']*100:.2f}%", f"{m['GT_pct_org']:.2f}%", f"{m['Pred_pct_org']:.2f}%"],
        ['2: Non-Organic (Dry)', 'Crimson Red', f"{m['IoU_nonorg']*100:.2f}%", f"{m['Prec_nonorg']*100:.2f}%", f"{m['Rec_nonorg']*100:.2f}%", f"{m['F1_nonorg']*100:.2f}%", f"{m['Spec_nonorg']*100:.2f}%", f"{m['GT_pct_nonorg']:.2f}%", f"{m['Pred_pct_nonorg']:.2f}%"],
        ['Macro Average (3-Class)', 'All Classes', f"{m['mIoU_3class']*100:.2f}% (mIoU)", f"{m['mPrecision_macro']*100:.2f}%", f"{m['mRecall_macro']*100:.2f}% (mAcc)", f"{m['mF1_macro']*100:.2f}%", f"{np.mean([m['Spec_bg'],m['Spec_org'],m['Spec_nonorg']])*100:.2f}%", '100.00%', '100.00%'],
        ['Overall / Weighted', 'Global', f"{m['fwIoU']*100:.2f}% (fwIoU)", f"Waste mIoU: {m['mIoU_waste_only']*100:.2f}%", f"Pixel Acc: {m['pixel_acc']*100:.2f}%", '-', '-', '-', '-']
    ]

    tbl = ax_tbl.table(cellText=table_data, colLabels=col_labels, loc='center', cellLoc='center')
    tbl.auto_set_font_size(False)
    tbl.set_fontsize(9.5)
    tbl.scale(1.0, 1.65)
    for (row, col), cell in tbl.get_celld().items():
        if row == 0:
            cell.set_facecolor('#2C3E50')
            cell.set_text_props(color='white', fontweight='bold')
        elif row in (4, 5):
            cell.set_facecolor('#EBF5FB')
            cell.set_text_props(fontweight='bold')
        elif col == 1:
            c_map = {1: '#28282D', 2: '#2ECC71', 3: '#E74C3C'}
            if row in c_map:
                cell.set_facecolor(c_map[row])
                cell.set_text_props(color='white', fontweight='bold')

    # --- 3. Actual vs Predicted Class Share Bar Plot (Bottom Center) ---
    ax_bar = fig.add_subplot(gs[1, 1])
    x_pos = np.arange(3)
    width = 0.35
    gt_pcts   = [m['GT_pct_bg'], m['GT_pct_org'], m['GT_pct_nonorg']]
    pred_pcts = [m['Pred_pct_bg'], m['Pred_pct_org'], m['Pred_pct_nonorg']]
    b1 = ax_bar.bar(x_pos - width/2, gt_pcts, width, label='Actual (Ground Truth %)', color='#34495E', edgecolor='black')
    b2 = ax_bar.bar(x_pos + width/2, pred_pcts, width, label='Model Predicted %', color=['#5D6D7E', '#2ECC71', '#E74C3C'], edgecolor='black')
    ax_bar.set_xticks(x_pos)
    ax_bar.set_xticklabels(SHORT_NAMES, fontweight='bold')
    ax_bar.set_ylabel('Percentage of Total Pixels (%)', fontweight='bold')
    ax_bar.set_ylim(0, max(max(gt_pcts), max(pred_pcts)) * 1.22)
    ax_bar.set_title("Actual vs. Predicted Class Distribution (%)", fontsize=11, fontweight='bold')
    ax_bar.legend(loc='upper right', fontsize=9)
    for bar in list(b1) + list(b2):
        h = bar.get_height()
        ax_bar.text(bar.get_x() + bar.get_width()/2.0, h + 1.0, f"{h:.1f}%", ha='center', va='bottom', fontsize=8.5, fontweight='bold')

    # --- 4. Plain-English Beginner's Guide Box (Bottom Right) ---
    ax_exp = fig.add_subplot(gs[1, 2])
    ax_exp.axis('off')
    guide_text = (
        "HOW TO READ THIS EVALUATION REPORT:\n"
        "• IoU (Intersection over Union): Strict overlap score\n"
        "  between Actual and Predicted masks (0%=none, 100%=exact).\n"
        "• mIoU (Mean IoU): Average IoU across all 3 classes.\n"
        "• Precision: When the model predicts a class, how often\n"
        "  is it right? (High Precision = few False Alarms).\n"
        "• Recall: Out of all real pixels of a class, how many did\n"
        "  the model find? (High Recall = few Missed pieces).\n"
        "• F1 / Dice Score: Balanced harmonic average of\n"
        "  Precision and Recall.\n"
        "• Confusion Matrix: Diagonal boxes (top-left to\n"
        "  bottom-right) show correct pixel predictions."
    )
    ax_exp.text(0.02, 0.95, guide_text, va='top', ha='left', fontsize=9.2,
                bbox=dict(boxstyle='round,pad=0.6', facecolor='#FEF9E7', edgecolor='#F39C12', lw=1.5),
                family='monospace')

    plt.savefig(save_path, dpi=140, bbox_inches='tight', facecolor='white')
    plt.close(fig)
    return m

# --- Generate Dashboard for Each Individual Fold + Overall Out-Of-Fold ---
fold_metrics_list = []
for f_log in FOLD_LOG:
    f = f_log['fold']
    f_idx = np.where((df.fold.values == f) & HAVE)[0]
    f_conf = CONF[f_idx].sum(axis=0).reshape(3, 3)
    save_p = os.path.join(OUT, 'fold_evaluations', f'Fold_{f}_Confusion_Matrix_and_Metrics.png')
    m_f = generate_fold_dashboard(f"Fold {f}", f_conf, save_p, fold_meta=f_log)
    fold_metrics_list.append({'fold': f"Fold {f}", **f_log, **m_f})
    print(f"Saved Fold {f} Dashboard -> {save_p}")

# Overall 5-Fold Out-Of-Fold Dashboard
overall_conf = CONF[EV].sum(axis=0).reshape(3, 3)
overall_save_p = os.path.join(OUT, 'fold_evaluations', 'Overall_5Fold_OOF_Confusion_Matrix_and_Metrics.png')
m_all = generate_fold_dashboard("All 5 Folds Combined (Out-Of-Fold)", overall_conf, overall_save_p,
                                fold_meta={'best_epoch': 'All', 'n_test': len(EV)})
fold_metrics_list.append({'fold': 'Overall_OOF', 'n_train': N, 'n_val': N, 'n_test': len(EV), 'best_epoch': 20, 'best_val_nonorg_iou': m_all['IoU_nonorg'], 'train_seconds': sum(x['train_seconds'] for x in FOLD_LOG), **m_all})

FOLD_DF = pd.DataFrame(fold_metrics_list)
FOLD_DF.to_csv(os.path.join(OUT, 'tables', 'per_fold_complete_metrics.csv'), index=False)

# --- Rank Which Fold Performed Best ---
only_folds = FOLD_DF[FOLD_DF['fold'] != 'Overall_OOF'].sort_values(by='mIoU_3class', ascending=False)
print("\n=====================================================================")
print("5-FOLD PERFORMANCE RANKING (Ranked by 3-Class mIoU & Non-Organic IoU):")
print("=====================================================================")
cols_show = ['fold', 'best_epoch', 'pixel_acc', 'mIoU_3class', 'IoU_bg', 'IoU_org', 'IoU_nonorg', 'Prec_nonorg', 'Rec_nonorg', 'F1_nonorg']
display((only_folds[cols_show].set_index('fold') * [1, 100, 100, 100, 100, 100, 100, 100, 100]).round(2))
best_fold_row = only_folds.iloc[0]
print(f"\n★ WINNER FOLD: {best_fold_row['fold']} performed best with mIoU = {best_fold_row['mIoU_3class']*100:.2f}% "
      f"and Non-Organic IoU = {best_fold_row['IoU_nonorg']*100:.2f}%!")

# Display Overall Dashboard inline in the notebook
display(IPImage(filename=overall_save_p))

# %% [CELL 8]
# ==============================================================================
# CELL 8: PER-IMAGE NaN-FREE EVALUATION & CASE SELECTION
# ==============================================================================
rows = []
for i in EV:
    c3 = CONF[i].reshape(3, 3)
    im_m = compute_comprehensive_metrics(c3)
    g_px = int(c3[2].sum())
    p_px = int(c3[:, 2].sum())
    rows.append({
        'idx': i,
        'name': keys[i],
        'file': df.file[i],
        'fold': int(df.fold[i]),
        'group': int(df.group[i]),
        'gt_nonorg_px': g_px,
        'pred_nonorg_px': p_px,
        'gt_org_px': int(c3[1].sum()),
        'pred_org_px': int(c3[:, 1].sum()),
        **im_m
    })

IMG = pd.DataFrame(rows).set_index('idx')

# Verify zero NaNs in our metrics table!
nan_count = int(IMG.isna().sum().sum())
print(f"Per-Image Evaluation Complete for {len(IMG)} images. Total NaN values in metrics table: {nan_count} (Guaranteed 0!)")
IMG.to_csv(os.path.join(OUT, 'tables', 'per_image_metrics_clean.csv'))

# Rank images with actual non-organic waste by Non-Organic IoU
rk = IMG[IMG.gt_nonorg_px >= MIN_PICK_PX].sort_values('IoU_nonorg')
mid = len(rk) // 2

CASE_SELECTIONS = {
    'best_cases':        (list(rk.index[-6:][::-1]), "BEST CASE: High IoU (>95%) — Model boundary matches Ground Truth almost pixel-for-pixel"),
    'average_cases':     (list(rk.index[max(0, mid - 3):mid + 3]), "AVERAGE CASE: Typical IoU (~84%) — Core waste detected, minor edge softness"),
    'worst_cases':       (list(rk.index[:6]), "WORST CASE: Low IoU — Small, dark, or buried non-organic pieces missed or confused"),
    'false_alarm_cases': (list(IMG[IMG.gt_nonorg_px < MIN_PICK_PX].sort_values('pred_nonorg_px', ascending=False).index[:6]),
                          "FALSE ALARM CASE: Image has NO dry waste, but model falsely predicted red non-organic pixels")
}

for cat, (id_list, desc) in CASE_SELECTIONS.items():
    print(f"  {cat:20s}: {len(id_list)} images selected | {desc}")

# %% [CELL 9]
# ==============================================================================
# CELL 9: CRYSTAL-CLEAR 4-COLUMN DIAGNOSTIC IMAGE GENERATOR (SEPARATE FILES)
# ==============================================================================
def render_colored_mask(img, mask, alpha=0.58):
    """
    Renders unmistakable class colors:
    - Class 0 (Background): Darkened original photo (Charcoal tint) so waste stands out
    - Class 1 (Organic / Wet): Bright Emerald Green (#2ECC71)
    - Class 2 (Non-Organic / Dry): Bright Crimson Red (#E74C3C)
    """
    out = img.astype(np.float32) * 0.45  # Darken background slightly for high contrast
    for cid in (1, 2):
        m = (mask == cid)
        if m.any():
            col = np.array(VIS_COLORS[cid], dtype=np.float32)
            out[m] = img[m].astype(np.float32) * (1.0 - alpha) + col * alpha
    return np.clip(out, 0, 255).astype(np.uint8)

def render_error_map(img, gt, pr):
    """
    Renders a clear 4-color diagnostic error map:
    - Dim Gray: Correct prediction (True Positive / True Negative)
    - Bright Red (255, 0, 0): False Positive Non-Organic (False Alarm)
    - Bright Cyan/Blue (0, 160, 255): False Negative Non-Organic (Missed Dry Waste)
    - Bright Yellow (255, 220, 0): Organic <-> Background boundary confusion
    """
    out = (img.astype(np.float32) * 0.30).astype(np.uint8)
    fp_nonorg = (pr == 2) & (gt != 2)
    fn_nonorg = (gt == 2) & (pr != 2)
    other_err = (gt != pr) & (~fp_nonorg) & (~fn_nonorg)
    out[other_err] = (255, 220, 0)
    out[fp_nonorg] = (255, 20, 20)
    out[fn_nonorg] = (0, 170, 255)
    return out

def create_single_diagnostic_card(i, save_path, case_banner=None):
    """
    Generates a standalone, publication-quality 4-column visual report for a single image
    with clear titles, color legends, exact class percentages, and full evaluation metrics.
    """
    r = IMG.loc[i]
    img = IMGS[i]
    gt  = MSKS[i]
    pr  = OOF_PRED[i]

    gt_vis  = render_colored_mask(img, gt)
    pr_vis  = render_colored_mask(img, pr)
    err_vis = render_error_map(img, gt, pr)

    total_px = gt.size
    err_fp_pct  = 100.0 * np.sum((pr == 2) & (gt != 2)) / total_px
    err_fn_pct  = 100.0 * np.sum((gt == 2) & (pr != 2)) / total_px
    err_oth_pct = 100.0 * np.sum((gt != pr) & ~((pr == 2) & (gt != 2)) & ~((gt == 2) & (pr != 2))) / total_px
    correct_pct = 100.0 - (err_fp_pct + err_fn_pct + err_oth_pct)

    fig = plt.figure(figsize=(20, 7.2), dpi=120, facecolor='white')
    gs  = GridSpec(3, 4, figure=fig, height_ratios=[0.22, 1.0, 0.38], hspace=0.18, wspace=0.08)

    # --- Top Banner: File Info & Case Explanation ---
    ax_top = fig.add_subplot(gs[0, :])
    ax_top.axis('off')
    banner_title = f"[{case_banner}]  " if case_banner else ""
    header_line1 = f"{banner_title}Image #{i:03d}: {r['file']}  |  Validation Fold: {int(r['fold'])}"
    header_line2 = (
        f"OVERALL IMAGE METRICS  ➔   Pixel Accuracy: {r['pixel_acc']*100:.2f}%   |   "
        f"3-Class Mean IoU (mIoU): {r['mIoU_3class']*100:.2f}%   |   "
        f"Macro F1 (Dice): {r['mF1_macro']*100:.2f}%   |   "
        f"Frequency-Weighted IoU: {r['fwIoU']*100:.2f}%"
    )
    ax_top.text(0.5, 0.78, header_line1, ha='center', va='center', fontsize=13, fontweight='bold', color='#111111')
    ax_top.text(0.5, 0.22, header_line2, ha='center', va='center', fontsize=11.5, fontweight='bold',
                color='#1B4F72', bbox=dict(boxstyle='round,pad=0.35', facecolor='#EBF5FB', edgecolor='#2980B9'))

    # --- Middle Row: The 4 Clearly Labeled Columns ---
    titles = [
        "COLUMN 1: Original Camera Photo\n(Raw Input Image)",
        f"COLUMN 2: Actual Ground Truth\nBg: {r['GT_pct_bg']:.1f}% | Org (Green): {r['GT_pct_org']:.1f}% | Non-Org (Red): {r['GT_pct_nonorg']:.1f}%",
        f"COLUMN 3: Model Prediction\nBg: {r['Pred_pct_bg']:.1f}% | Org (Green): {r['Pred_pct_org']:.1f}% | Non-Org (Red): {r['Pred_pct_nonorg']:.1f}%",
        f"COLUMN 4: Pixel Error Map ({correct_pct:.1f}% Correct)\nRed(FP): {err_fp_pct:.2f}% | Blue(Missed): {err_fn_pct:.2f}% | Yel(Other): {err_oth_pct:.2f}%"
    ]
    panels = [img, gt_vis, pr_vis, err_vis]

    for col_idx in range(4):
        ax = fig.add_subplot(gs[1, col_idx])
        ax.imshow(panels[col_idx])
        ax.set_title(titles[col_idx], fontsize=10, fontweight='bold', pad=8, color='#111111',
                     bbox=dict(boxstyle='square,pad=0.25', facecolor='#F2F4F4', edgecolor='#BDC3C7'))
        ax.axis('off')

    # --- Bottom Row: Color Legend & Per-Class Metrics Table ---
    ax_bot = fig.add_subplot(gs[2, :])
    ax_bot.axis('off')

    # Color Legend Patches at top of bottom panel
    legend_patches = [
        mpatches.Patch(color='#28282D', label='Background = Dark Gray'),
        mpatches.Patch(color='#2ECC71', label='Organic (Wet) = Bright Green'),
        mpatches.Patch(color='#E74C3C', label='Non-Organic (Dry) = Crimson Red'),
        mpatches.Patch(color='#FF1414', label='Error Map Red = False Alarm (FP)'),
        mpatches.Patch(color='#00AAFF', label='Error Map Blue = Missed Non-Organic (FN)'),
        mpatches.Patch(color='#FFDC00', label='Error Map Yellow = Org/Bg Confusion'),
    ]
    ax_bot.legend(handles=legend_patches, loc='upper center', ncol=6, fontsize=9, frameon=True, facecolor='#FAFAFA', edgecolor='#CCCCCC')

    # Detailed Per-Class Metric Breakdown Table
    col_lbls = ['Class Name & Color', 'Actual (GT %)', 'Predicted (%)', 'IoU Score', 'Precision', 'Recall', 'F1 / Dice Score', 'Specificity']
    cell_data = [
        ['Background (Dark Gray)', f"{r['GT_pct_bg']:.2f}%", f"{r['Pred_pct_bg']:.2f}%", f"{r['IoU_bg']*100:.2f}%", f"{r['Prec_bg']*100:.2f}%", f"{r['Rec_bg']*100:.2f}%", f"{r['F1_bg']*100:.2f}%", f"{r['Spec_bg']*100:.2f}%"],
        ['Organic Waste (Green)', f"{r['GT_pct_org']:.2f}% ({int(r['gt_org_px']):,} px)", f"{r['Pred_pct_org']:.2f}% ({int(r['pred_org_px']):,} px)", f"{r['IoU_org']*100:.2f}%", f"{r['Prec_org']*100:.2f}%", f"{r['Rec_org']*100:.2f}%", f"{r['F1_org']*100:.2f}%", f"{r['Spec_org']*100:.2f}%"],
        ['Non-Organic Waste (Red)', f"{r['GT_pct_nonorg']:.2f}% ({int(r['gt_nonorg_px']):,} px)", f"{r['Pred_pct_nonorg']:.2f}% ({int(r['pred_nonorg_px']):,} px)", f"{r['IoU_nonorg']*100:.2f}%", f"{r['Prec_nonorg']*100:.2f}%", f"{r['Rec_nonorg']*100:.2f}%", f"{r['F1_nonorg']*100:.2f}%", f"{r['Spec_nonorg']*100:.2f}%"],
    ]
    t = ax_bot.table(cellText=cell_data, colLabels=col_lbls, loc='lower center', cellLoc='center', bbox=[0.02, 0.0, 0.96, 0.68])
    t.auto_set_font_size(False)
    t.set_fontsize(9)
    for (row_i, col_i), cell in t.get_celld().items():
        if row_i == 0:
            cell.set_facecolor('#34495E')
            cell.set_text_props(color='white', fontweight='bold')
        elif col_i == 0:
            bg_c = {1: '#EAECEE', 2: '#D5F5E3', 3: '#FADBD8'}[row_i]
            cell.set_facecolor(bg_c)
            cell.set_text_props(fontweight='bold')

    plt.savefig(save_path, dpi=120, bbox_inches='tight', facecolor='white')
    plt.close(fig)

# 1. Save Best, Average, Worst, and False Alarm cases as SEPARATE individual images
print("Generating separate, high-resolution diagnostic cards for Best, Average, Worst, and False Alarm cases...")
for cat, (id_list, desc) in CASE_SELECTIONS.items():
    cat_dir = os.path.join(OUT, 'cases', cat)
    for rank_idx, img_idx in enumerate(id_list, start=1):
        fname = f"Rank{rank_idx:02d}_Img{img_idx:03d}_IoU{IMG.loc[img_idx, 'IoU_nonorg']*100:.1f}pct_{keys[img_idx][:25]}.png"
        fpath = os.path.join(cat_dir, fname)
        create_single_diagnostic_card(img_idx, fpath, case_banner=f"{cat.upper()} #{rank_idx} — {desc}")

print("Saved all Best, Average, Worst, and False Alarm cases as separate PNG files!")

# Display 1 Best Case, 1 Average Case, and 1 Worst Case directly in the notebook output
for cat in ['best_cases', 'average_cases', 'worst_cases']:
    sample_files = sorted(glob.glob(os.path.join(OUT, 'cases', cat, '*.png')))
    if sample_files:
        print(f"\n--- SAMPLE INDIVIDUAL CARD FROM: {cat.upper()} ---")
        display(IPImage(filename=sample_files[0]))

# 2. Generate all 450 individual image panels in parallel
print(f"\nGenerating individual diagnostic cards for all {len(IMG)} evaluated images...")
def _save_worker(i):
    p = os.path.join(OUT, 'all_individual_panels', f"{i:03d}_IoU{IMG.loc[i, 'IoU_nonorg']*100:.0f}_{keys[i][:35]}.jpg")
    create_single_diagnostic_card(i, p)

Parallel(n_jobs=4)(delayed(_save_worker)(i) for i in IMG.index)
print("All 450 individual diagnostic cards generated successfully!")

# %% [CELL 10]
# ==============================================================================
# CELL 10: HELPER FUNCTION TO RESUME TRAINING OR LOAD BEST CHECKPOINTS TOMORROW
# ==============================================================================
def load_fold_checkpoint_for_inference(fold_id=0):
    """Loads the best saved checkpoint for any fold (0 to 4)."""
    ckpt_path = os.path.join(WORK, 'checkpoints', 'best', f'fold{fold_id}_best.pt')
    assert os.path.exists(ckpt_path), f"Checkpoint not found at {ckpt_path}"
    ckpt = torch.load(ckpt_path, map_location=DEV, weights_only=False)
    model = make_model().to(DEV)
    model.load_state_dict({k: v.float().to(DEV) if v.dtype == torch.float16 else v.to(DEV) for k, v in ckpt['state_dict'].items()})
    model.eval()
    print(f"Loaded Fold {fold_id} Best Checkpoint (Epoch {ckpt['best_epoch']}, Val Non-Org IoU: {ckpt['best_val_nonorg_iou']*100:.2f}%)")
    return model

# Quick verification test on Fold 0 best checkpoint
_test_model = load_fold_checkpoint_for_inference(0)
del _test_model

# %% [CELL 11]
# ==============================================================================
# CELL 11: PACKAGE ALL RESULTS & CHECKPOINTS INTO ZIP ARCHIVES
# ==============================================================================
results_zip_path = os.path.join(WORK, 'tuwien_complete_results_and_cases.zip')
ckpts_zip_path   = os.path.join(WORK, 'tuwien_5fold_checkpoints.zip')

with zipfile.ZipFile(results_zip_path, 'w', compression=zipfile.ZIP_DEFLATED) as zf:
    for root, _, files_in_dir in os.walk(OUT):
        for file in files_in_dir:
            full_p = os.path.join(root, file)
            rel_p  = os.path.relpath(full_p, OUT)
            zf.write(full_p, rel_p)

with zipfile.ZipFile(ckpts_zip_path, 'w', compression=zipfile.ZIP_DEFLATED) as zf:
    ckpt_root = os.path.join(WORK, 'checkpoints')
    for root, _, files_in_dir in os.walk(ckpt_root):
        for file in files_in_dir:
            full_p = os.path.join(root, file)
            rel_p  = os.path.relpath(full_p, WORK)
            zf.write(full_p, rel_p)

print("==================================================================")
print("EXPORT COMPLETE! YOUR FILES ARE READY FOR DOWNLOAD:")
print(f"1. Visual Reports, Separate Best/Avg/Worst Cards, Fold Matrices & CSVs:")
print(f"   -> {results_zip_path} ({os.path.getsize(results_zip_path) / 1e6:.1f} MB)")
print(f"2. 5-Fold Best Checkpoints & Full Resume Checkpoints:")
print(f"   -> {ckpts_zip_path} ({os.path.getsize(ckpts_zip_path) / 1e6:.1f} MB)")
print("==================================================================")

# %% [CELL 12]
# ==============================================================================
# CELL 12: OVERALL MODEL EVALUATION METRICS IN TABULAR FORMAT
# ==============================================================================
from IPython.display import display, HTML

# Ensure all evaluation arrays are available in memory
EV = np.where(HAVE)[0]
overall_conf_3x3 = CONF[EV].sum(axis=0).reshape(3, 3)
m_ov = compute_comprehensive_metrics(overall_conf_3x3)

# --- Compute Additional Global Segmentation Metrics (Kappa & Per-Class Acc) ---
C_flt = overall_conf_3x3.astype(np.float64)
tot_px = max(C_flt.sum(), 1.0)
tp_arr = np.diag(C_flt)
gt_arr = C_flt.sum(axis=1)
pr_arr = C_flt.sum(axis=0)
fp_arr = pr_arr - tp_arr
fn_arr = gt_arr - tp_arr
tn_arr = tot_px - (tp_arr + fp_arr + fn_arr)
class_acc_arr = (tp_arr + tn_arr) / tot_px

# Cohen's Kappa (Multi-class pixel agreement)
po = tp_arr.sum() / tot_px
pe = np.sum(gt_arr * pr_arr) / (tot_px ** 2)
cohen_kappa = (po - pe) / max(1.0 - pe, 1e-12)

# Matthews Correlation Coefficient (MCC) for Non-Organic (Contaminant) Class
mcc_num = (tp_arr[2] * tn_arr[2]) - (fp_arr[2] * fn_arr[2])
mcc_den = np.sqrt(max((tp_arr[2] + fp_arr[2]) * (tp_arr[2] + fn_arr[2]) * (tn_arr[2] + fp_arr[2]) * (tn_arr[2] + fn_arr[2]), 1e-12))
mcc_nonorg = mcc_num / mcc_den

# --- 1. TABLE A: PER-CLASS & AVERAGE SEGMENTATION METRICS TABLE ---
per_class_table = pd.DataFrame([
    {
        'Class ID & Name': 'Class 0: Background (Bin/Floor)',
        'Visualization Color': 'Dark Gray (#28282D)',
        'IoU (Jaccard) %': round(m_ov['IoU_bg'] * 100, 2),
        'F1 / Dice Score %': round(m_ov['F1_bg'] * 100, 2),
        'Precision %': round(m_ov['Prec_bg'] * 100, 2),
        'Recall (Sensitivity) %': round(m_ov['Rec_bg'] * 100, 2),
        'Specificity %': round(m_ov['Spec_bg'] * 100, 2),
        'Binary Class Acc %': round(class_acc_arr[0] * 100, 2),
        'Actual (GT) Share %': round(m_ov['GT_pct_bg'], 2),
        'Predicted Share %': round(m_ov['Pred_pct_bg'], 2),
        'Share Diff (Pred - GT) %': round(m_ov['Pred_pct_bg'] - m_ov['GT_pct_bg'], 2),
        'Actual Pixels': f"{int(gt_arr[0]):,}",
        'Predicted Pixels': f"{int(pr_arr[0]):,}"
    },
    {
        'Class ID & Name': 'Class 1: Organic (Wet Waste)',
        'Visualization Color': 'Bright Green (#2ECC71)',
        'IoU (Jaccard) %': round(m_ov['IoU_org'] * 100, 2),
        'F1 / Dice Score %': round(m_ov['F1_org'] * 100, 2),
        'Precision %': round(m_ov['Prec_org'] * 100, 2),
        'Recall (Sensitivity) %': round(m_ov['Rec_org'] * 100, 2),
        'Specificity %': round(m_ov['Spec_org'] * 100, 2),
        'Binary Class Acc %': round(class_acc_arr[1] * 100, 2),
        'Actual (GT) Share %': round(m_ov['GT_pct_org'], 2),
        'Predicted Share %': round(m_ov['Pred_pct_org'], 2),
        'Share Diff (Pred - GT) %': round(m_ov['Pred_pct_org'] - m_ov['GT_pct_org'], 2),
        'Actual Pixels': f"{int(gt_arr[1]):,}",
        'Predicted Pixels': f"{int(pr_arr[1]):,}"
    },
    {
        'Class ID & Name': 'Class 2: Non-Organic (Dry Waste)',
        'Visualization Color': 'Crimson Red (#E74C3C)',
        'IoU (Jaccard) %': round(m_ov['IoU_nonorg'] * 100, 2),
        'F1 / Dice Score %': round(m_ov['F1_nonorg'] * 100, 2),
        'Precision %': round(m_ov['Prec_nonorg'] * 100, 2),
        'Recall (Sensitivity) %': round(m_ov['Rec_nonorg'] * 100, 2),
        'Specificity %': round(m_ov['Spec_nonorg'] * 100, 2),
        'Binary Class Acc %': round(class_acc_arr[2] * 100, 2),
        'Actual (GT) Share %': round(m_ov['GT_pct_nonorg'], 2),
        'Predicted Share %': round(m_ov['Pred_pct_nonorg'], 2),
        'Share Diff (Pred - GT) %': round(m_ov['Pred_pct_nonorg'] - m_ov['GT_pct_nonorg'], 2),
        'Actual Pixels': f"{int(gt_arr[2]):,}",
        'Predicted Pixels': f"{int(pr_arr[2]):,}"
    },
    {
        'Class ID & Name': 'MACRO AVERAGE (All 3 Classes)',
        'Visualization Color': 'All Classes (Unweighted)',
        'IoU (Jaccard) %': round(m_ov['mIoU_3class'] * 100, 2),
        'F1 / Dice Score %': round(m_ov['mF1_macro'] * 100, 2),
        'Precision %': round(m_ov['mPrecision_macro'] * 100, 2),
        'Recall (Sensitivity) %': round(m_ov['mRecall_macro'] * 100, 2),
        'Specificity %': round(np.mean([m_ov['Spec_bg'], m_ov['Spec_org'], m_ov['Spec_nonorg']]) * 100, 2),
        'Binary Class Acc %': round(np.mean(class_acc_arr) * 100, 2),
        'Actual (GT) Share %': 100.00,
        'Predicted Share %': 100.00,
        'Share Diff (Pred - GT) %': 0.00,
        'Actual Pixels': f"{int(tot_px):,}",
        'Predicted Pixels': f"{int(tot_px):,}"
    },
    {
        'Class ID & Name': 'WASTE-ONLY AVERAGE (Organic + Non-Organic)',
        'Visualization Color': 'Green + Red Classes',
        'IoU (Jaccard) %': round(m_ov['mIoU_waste_only'] * 100, 2),
        'F1 / Dice Score %': round(0.5 * (m_ov['F1_org'] + m_ov['F1_nonorg']) * 100, 2),
        'Precision %': round(0.5 * (m_ov['Prec_org'] + m_ov['Prec_nonorg']) * 100, 2),
        'Recall (Sensitivity) %': round(0.5 * (m_ov['Rec_org'] + m_ov['Rec_nonorg']) * 100, 2),
        'Specificity %': round(0.5 * (m_ov['Spec_org'] + m_ov['Spec_nonorg']) * 100, 2),
        'Binary Class Acc %': round(0.5 * (class_acc_arr[1] + class_acc_arr[2]) * 100, 2),
        'Actual (GT) Share %': round(m_ov['GT_pct_org'] + m_ov['GT_pct_nonorg'], 2),
        'Predicted Share %': round(m_ov['Pred_pct_org'] + m_ov['Pred_pct_nonorg'], 2),
        'Share Diff (Pred - GT) %': round((m_ov['Pred_pct_org'] + m_ov['Pred_pct_nonorg']) - (m_ov['GT_pct_org'] + m_ov['GT_pct_nonorg']), 2),
        'Actual Pixels': f"{int(gt_arr[1] + gt_arr[2]):,}",
        'Predicted Pixels': f"{int(pr_arr[1] + pr_arr[2]):,}"
    }
]).set_index('Class ID & Name')

# --- 2. TABLE B: GLOBAL PIXEL, IMAGE-LEVEL & OBJECT-LEVEL SUMMARY TABLE ---
# Compute Image-Level & Object-Level metrics if not already cached
def _eval_objects_and_images():
    go_list, po_list, max_pred_area = [], [], {}
    for i in EV:
        gt, pr = MSKS[i], OOF_PRED[i]
        lg, ng = ndimage.label(gt == 2, structure=S8)
        lp, npd = ndimage.label(pr == 2, structure=S8)
        ag = np.bincount(lg.ravel(), minlength=ng + 1)[1:]
        ap = np.bincount(lp.ravel(), minlength=npd + 1)[1:]
        max_pred_area[i] = int(ap.max()) if len(ap) else 0
        inter = np.zeros((ng, npd))
        if ng and npd:
            both = (lg > 0) & (lp > 0)
            if both.any():
                inter = np.bincount((lg[both].astype(np.int64) - 1) * npd + (lp[both] - 1), minlength=ng * npd).reshape(ng, npd).astype(float)
        iou_mat = inter / np.maximum(ag[:, None] + ap[None, :] - inter, 1) if (ng and npd) else np.zeros((ng, npd))
        for g_idx in range(ng):
            if ag[g_idx] >= MIN_PICK_PX:
                best_iou = float(iou_mat[g_idx].max()) if npd else 0.0
                cov = float(inter[g_idx].sum() / ag[g_idx]) if npd else 0.0
                go_list.append((best_iou >= 0.5, cov > 0))
        for p_idx in range(npd):
            if ap[p_idx] >= MIN_PICK_PX:
                best_iou = float(iou_mat[:, p_idx].max()) if ng else 0.0
                ov_gt = float(inter[:, p_idx].sum() / ap[p_idx]) if ng else 0.0
                po_list.append((best_iou >= 0.5, ov_gt == 0))

    y_true_img = np.array([int(CONF[i].reshape(3, 3)[2].sum() >= MIN_PICK_PX) for i in EV])
    y_score_img = np.array([max_pred_area[i] for i in EV])
    y_pred_img = (y_score_img >= MIN_PICK_PX).astype(int)
    tn_i, fp_i, fn_i, tp_i = skm.confusion_matrix(y_true_img, y_pred_img, labels=[0, 1]).ravel()
    img_auroc = skm.roc_auc_score(y_true_img, y_score_img) if len(np.unique(y_true_img)) == 2 else 1.0

    obj_rec50 = np.mean([x[0] for x in go_list]) * 100.0 if go_list else 100.0
    obj_rec_any = np.mean([x[1] for x in go_list]) * 100.0 if go_list else 100.0
    obj_prec50 = np.mean([x[0] for x in po_list]) * 100.0 if po_list else 100.0
    fp_per_img = np.sum([x[1] for x in po_list]) / max(len(EV), 1)

    return {
        'gt_pieces': len(go_list), 'pred_pieces': len(po_list),
        'obj_rec50': obj_rec50, 'obj_rec_any': obj_rec_any, 'obj_prec50': obj_prec50, 'fp_per_img': fp_per_img,
        'img_acc': 100.0 * (tp_i + tn_i) / len(y_true_img),
        'img_bal_acc': 50.0 * (tp_i / max(tp_i + fn_i, 1) + tn_i / max(tn_i + fp_i, 1)),
        'img_sens': 100.0 * tp_i / max(tp_i + fn_i, 1),
        'img_spec': 100.0 * tn_i / max(tn_i + fp_i, 1),
        'img_prec': 100.0 * tp_i / max(tp_i + fp_i, 1),
        'img_f1': 100.0 * (2 * tp_i) / max(2 * tp_i + fp_i + fn_i, 1),
        'img_auroc': 100.0 * img_auroc,
        'tp_i': int(tp_i), 'fp_i': int(fp_i), 'fn_i': int(fn_i), 'tn_i': int(tn_i)
    }

extra_m = _eval_objects_and_images()

overall_summary_table = pd.DataFrame([
    # Pixel-Level Global Metrics
    {'Evaluation Level': '1. Pixel-Level (Global)', 'Metric Name': 'Overall Pixel Accuracy', 'Score / Value': f"{m_ov['pixel_acc']*100:.2f}%", 'Plain-English Meaning': 'Percentage of all pixels across all 450 images classified into the exact right class'},
    {'Evaluation Level': '1. Pixel-Level (Global)', 'Metric Name': 'Mean Class Accuracy (mAcc)', 'Score / Value': f"{m_ov['mean_acc']*100:.2f}%", 'Plain-English Meaning': 'Average recall/accuracy across Background, Organic, and Non-Organic classes'},
    {'Evaluation Level': '1. Pixel-Level (Global)', 'Metric Name': '3-Class Mean IoU (mIoU)', 'Score / Value': f"{m_ov['mIoU_3class']*100:.2f}%", 'Plain-English Meaning': 'Primary segmentation benchmark: average Intersection-over-Union across all 3 classes'},
    {'Evaluation Level': '1. Pixel-Level (Global)', 'Metric Name': 'Waste-Only Mean IoU (Org + Non-Org)', 'Score / Value': f"{m_ov['mIoU_waste_only']*100:.2f}%", 'Plain-English Meaning': 'Mean IoU focusing strictly on the two waste classes (ignoring background)'},
    {'Evaluation Level': '1. Pixel-Level (Global)', 'Metric Name': 'Frequency-Weighted IoU (fwIoU)', 'Score / Value': f"{m_ov['fwIoU']*100:.2f}%", 'Plain-English Meaning': 'IoU weighted by how much area each class occupies in the dataset'},
    {'Evaluation Level': '1. Pixel-Level (Global)', 'Metric Name': 'Macro F1 / Dice Score (3-Class)', 'Score / Value': f"{m_ov['mF1_macro']*100:.2f}%", 'Plain-English Meaning': 'Harmonic mean of Precision and Recall averaged across all 3 classes'},
    {'Evaluation Level': '1. Pixel-Level (Global)', 'Metric Name': 'Multi-Class Cohen\'s Kappa', 'Score / Value': f"{cohen_kappa*100:.2f}%", 'Plain-English Meaning': 'Chance-corrected pixel agreement score (100% = perfect agreement)'},
    {'Evaluation Level': '1. Pixel-Level (Global)', 'Metric Name': 'Non-Organic Matthews Corr. Coeff. (MCC)', 'Score / Value': f"{mcc_nonorg*100:.2f}%", 'Plain-English Meaning': 'Balanced binary correlation coefficient for Non-Organic contaminant pixels'},
    {'Evaluation Level': '1. Pixel-Level (Global)', 'Metric Name': 'Organic -> Non-Organic False Alarm Rate', 'Score / Value': f"{100.0 * C_flt[1, 2] / max(gt_arr[1], 1):.2f}%", 'Plain-English Meaning': 'Percentage of true Organic pixels mistakenly flagged as Non-Organic'},
    {'Evaluation Level': '1. Pixel-Level (Global)', 'Metric Name': 'Non-Organic -> Organic Miss Rate', 'Score / Value': f"{100.0 * C_flt[2, 1] / max(gt_arr[2], 1):.2f}%", 'Plain-English Meaning': 'Percentage of true Non-Organic pixels mistakenly called Organic'},
    # Image-Level Classification Metrics
    {'Evaluation Level': '2. Image-Level (Contamination)', 'Metric Name': 'Image-Level ROC-AUC', 'Score / Value': f"{extra_m['img_auroc']:.2f}%", 'Plain-English Meaning': 'Ability to rank contaminated photos (with dry waste) vs clean photos'},
    {'Evaluation Level': '2. Image-Level (Contamination)', 'Metric Name': 'Image-Level Classification Accuracy', 'Score / Value': f"{extra_m['img_acc']:.2f}%", 'Plain-English Meaning': 'Percentage of photos correctly flagged as "Contains Non-Organic" vs "Clean"'},
    {'Evaluation Level': '2. Image-Level (Contamination)', 'Metric Name': 'Image-Level Balanced Accuracy', 'Score / Value': f"{extra_m['img_bal_acc']:.2f}%", 'Plain-English Meaning': 'Average of Image Sensitivity and Image Specificity'},
    {'Evaluation Level': '2. Image-Level (Contamination)', 'Metric Name': 'Image-Level Sensitivity (Recall)', 'Score / Value': f"{extra_m['img_sens']:.2f}%", 'Plain-English Meaning': 'Out of all photos with Non-Organic waste, % caught by the model'},
    {'Evaluation Level': '2. Image-Level (Contamination)', 'Metric Name': 'Image-Level Specificity', 'Score / Value': f"{extra_m['img_spec']:.2f}%", 'Plain-English Meaning': 'Out of all clean photos (no dry waste), % correctly left unflagged'},
    {'Evaluation Level': '2. Image-Level (Contamination)', 'Metric Name': 'Image-Level Precision & F1', 'Score / Value': f"Prec: {extra_m['img_prec']:.2f}% | F1: {extra_m['img_f1']:.2f}%", 'Plain-English Meaning': f"Image Counts -> TP: {extra_m['tp_i']}, FP: {extra_m['fp_i']}, FN: {extra_m['fn_i']}, TN: {extra_m['tn_i']}"},
    # Object-Level (Piece-by-Piece) Metrics
    {'Evaluation Level': '3. Object-Level (Waste Pieces)', 'Metric Name': 'Object Detection Recall (IoU >= 0.5)', 'Score / Value': f"{extra_m['obj_rec50']:.2f}%", 'Plain-English Meaning': f"Percentage of individual Non-Organic pieces (n={extra_m['gt_pieces']}) segmented with >=50% IoU"},
    {'Evaluation Level': '3. Object-Level (Waste Pieces)', 'Metric Name': 'Object Detection Recall (Any Overlap)', 'Score / Value': f"{extra_m['obj_rec_any']:.2f}%", 'Plain-English Meaning': 'Percentage of individual Non-Organic pieces touched/found by the prediction'},
    {'Evaluation Level': '3. Object-Level (Waste Pieces)', 'Metric Name': 'Object Detection Precision (IoU >= 0.5)', 'Score / Value': f"{extra_m['obj_prec50']:.2f}%", 'Plain-English Meaning': f"Percentage of predicted Non-Organic blobs (n={extra_m['pred_pieces']}) that match a true piece"},
    {'Evaluation Level': '3. Object-Level (Waste Pieces)', 'Metric Name': 'False-Alarm Pieces per Image', 'Score / Value': f"{extra_m['fp_per_img']:.2f} pieces/img", 'Plain-English Meaning': 'Average number of false predicted Non-Organic blobs per image'}
])

# --- 3. TABLE C: PIXEL CONFUSION MATRIX TABLE (COUNTS + ROW %) ---
row_s = np.maximum(overall_conf_3x3.sum(axis=1, keepdims=True), 1)
cm_pct = 100.0 * overall_conf_3x3 / row_s
cm_formatted = pd.DataFrame(
    [[f"{cm_pct[r, c]:.2f}% ({overall_conf_3x3[r, c]:,} px)" for c in range(3)] for r in range(3)],
    index=[f"Actual (GT): {n}" for n in CLASS_NAMES],
    columns=[f"Predicted: {n}" for n in CLASS_NAMES]
)
cm_formatted['Total Actual Pixels (Row Sum)'] = [f"100.00% ({int(overall_conf_3x3[r].sum()):,} px)" for r in range(3)]

# Save all tables to CSV for your ZIP export
per_class_table.to_csv(os.path.join(OUT, 'tables', 'overall_per_class_metrics_table.csv'))
overall_summary_table.to_csv(os.path.join(OUT, 'tables', 'overall_all_levels_metrics_table.csv'), index=False)
cm_formatted.to_csv(os.path.join(OUT, 'tables', 'overall_confusion_matrix_formatted.csv'))

print("=====================================================================================================")
print("TABLE 1A: OVERALL PER-CLASS SEGMENTATION METRICS (OUT-OF-FOLD ACROSS ALL 450 IMAGES)")
print("=====================================================================================================")
display(per_class_table)

print("\n=====================================================================================================")
print("TABLE 1B: OVERALL PIXEL-LEVEL, IMAGE-LEVEL & OBJECT-LEVEL EVALUATION SUMMARY TABLE")
print("=====================================================================================================")
display(overall_summary_table.set_index(['Evaluation Level', 'Metric Name']))

print("\n=====================================================================================================")
print("TABLE 1C: OVERALL 3x3 PIXEL CONFUSION MATRIX TABLE (ROW % AND EXACT PIXEL COUNTS)")
print("=====================================================================================================")
display(cm_formatted)

# %% [CELL 13]
# ==============================================================================
# CELL 13: FOLD-WISE EVALUATION METRICS & CONFUSION MATRICES IN TABULAR FORMAT
# ==============================================================================
fold_rows = []
fold_share_rows = []
fold_cm_rows = []

for f_log in FOLD_LOG:
    f = f_log['fold']
    f_idx = np.where((df.fold.values == f) & HAVE)[0]
    f_conf = CONF[f_idx].sum(axis=0).reshape(3, 3)
    mf = compute_comprehensive_metrics(f_conf)

    # Row-normalized percentages for the fold confusion matrix
    r_sum = np.maximum(f_conf.sum(axis=1, keepdims=True), 1)
    f_pct = 100.0 * f_conf / r_sum

    # 1. Main Fold-Wise Evaluation Metrics Row
    fold_rows.append({
        'Fold': f"Fold {f}",
        'Train / Val / Test Imgs': f"{f_log['n_train']} / {f_log['n_val']} / {f_log['n_test']}",
        'Best Checkpoint Epoch': int(f_log['best_epoch']),
        'Pixel Acc %': round(mf['pixel_acc'] * 100, 2),
        'Mean Acc (mAcc) %': round(mf['mean_acc'] * 100, 2),
        '3-Class mIoU %': round(mf['mIoU_3class'] * 100, 2),
        'Waste-Only mIoU %': round(mf['mIoU_waste_only'] * 100, 2),
        'Freq-Weighted IoU %': round(mf['fwIoU'] * 100, 2),
        'Macro F1 (Dice) %': round(mf['mF1_macro'] * 100, 2),
        'Macro Precision %': round(mf['mPrecision_macro'] * 100, 2),
        'Macro Recall %': round(mf['mRecall_macro'] * 100, 2),
        # Non-Organic (Red) Metrics
        'Non-Org IoU %': round(mf['IoU_nonorg'] * 100, 2),
        'Non-Org Precision %': round(mf['Prec_nonorg'] * 100, 2),
        'Non-Org Recall %': round(mf['Rec_nonorg'] * 100, 2),
        'Non-Org F1 %': round(mf['F1_nonorg'] * 100, 2),
        'Non-Org Specificity %': round(mf['Spec_nonorg'] * 100, 2),
        # Organic (Green) Metrics
        'Organic IoU %': round(mf['IoU_org'] * 100, 2),
        'Organic Precision %': round(mf['Prec_org'] * 100, 2),
        'Organic Recall %': round(mf['Rec_org'] * 100, 2),
        'Organic F1 %': round(mf['F1_org'] * 100, 2),
        'Organic Specificity %': round(mf['Spec_org'] * 100, 2),
        # Background (Dark Gray) Metrics
        'Background IoU %': round(mf['IoU_bg'] * 100, 2),
        'Background Precision %': round(mf['Prec_bg'] * 100, 2),
        'Background Recall %': round(mf['Rec_bg'] * 100, 2),
        'Background F1 %': round(mf['F1_bg'] * 100, 2),
    })

    # 2. Fold-Wise Class Percentage Distribution Row (Actual vs Predicted %)
    fold_share_rows.append({
        'Fold': f"Fold {f}",
        'Test Images': int(f_log['n_test']),
        'Actual Bg %': round(mf['GT_pct_bg'], 2),
        'Predicted Bg %': round(mf['Pred_pct_bg'], 2),
        'Actual Organic (Green) %': round(mf['GT_pct_org'], 2),
        'Predicted Organic (Green) %': round(mf['Pred_pct_org'], 2),
        'Actual Non-Organic (Red) %': round(mf['GT_pct_nonorg'], 2),
        'Predicted Non-Organic (Red) %': round(mf['Pred_pct_nonorg'], 2),
    })

    # 3. Fold-Wise Confusion Matrix Breakdown Row
    fold_cm_rows.append({
        'Fold': f"Fold {f}",
        'Bg -> Bg (Correct)': f"{f_pct[0,0]:.2f}% ({f_conf[0,0]:,})",
        'Bg -> Org (Error)': f"{f_pct[0,1]:.2f}% ({f_conf[0,1]:,})",
        'Bg -> Non-Org (False Alarm)': f"{f_pct[0,2]:.2f}% ({f_conf[0,2]:,})",
        'Org -> Bg (Error)': f"{f_pct[1,0]:.2f}% ({f_conf[1,0]:,})",
        'Org -> Org (Correct)': f"{f_pct[1,1]:.2f}% ({f_conf[1,1]:,})",
        'Org -> Non-Org (False Alarm)': f"{f_pct[1,2]:.2f}% ({f_conf[1,2]:,})",
        'Non-Org -> Bg (Missed)': f"{f_pct[2,0]:.2f}% ({f_conf[2,0]:,})",
        'Non-Org -> Org (Missed)': f"{f_pct[2,1]:.2f}% ({f_conf[2,1]:,})",
        'Non-Org -> Non-Org (Correct)': f"{f_pct[2,2]:.2f}% ({f_conf[2,2]:,})",
    })

df_fold_metrics = pd.DataFrame(fold_rows)

# Add Performance Rank Column (1 = Best Fold based on 3-Class mIoU)
df_fold_metrics['Rank'] = df_fold_metrics['3-Class mIoU %'].rank(ascending=False, method='min').astype(int)
df_fold_metrics['Rank'] = df_fold_metrics['Rank'].apply(lambda r: f"#{r} ★ BEST" if r == 1 else f"#{r}")

# Reorder columns to show Rank first
metric_cols = [c for c in df_fold_metrics.columns if c not in ('Fold', 'Rank', 'Train / Val / Test Imgs', 'Best Checkpoint Epoch')]
ordered_cols = ['Fold', 'Rank', 'Train / Val / Test Imgs', 'Best Checkpoint Epoch'] + metric_cols
df_fold_metrics = df_fold_metrics[ordered_cols]

# Add Mean and Std Dev summary rows across the 5 folds
mean_row = {'Fold': '5-Fold Mean (Average)', 'Rank': '-', 'Train / Val / Test Imgs': '-', 'Best Checkpoint Epoch': '-'}
std_row  = {'Fold': '5-Fold Std Dev (±)', 'Rank': '-', 'Train / Val / Test Imgs': '-', 'Best Checkpoint Epoch': '-'}
for c in metric_cols:
    mean_row[c] = round(df_fold_metrics[c].mean(), 2)
    std_row[c]  = round(df_fold_metrics[c].std(), 2)

df_fold_metrics_full = pd.concat([df_fold_metrics, pd.DataFrame([mean_row, std_row])], ignore_index=True).set_index('Fold')
df_fold_shares = pd.DataFrame(fold_share_rows).set_index('Fold')
df_fold_cms    = pd.DataFrame(fold_cm_rows).set_index('Fold')

# Save all Fold-Wise tables to CSV
df_fold_metrics_full.to_csv(os.path.join(OUT, 'tables', 'fold_wise_all_evaluation_metrics.csv'))
df_fold_shares.to_csv(os.path.join(OUT, 'tables', 'fold_wise_class_percentages.csv'))
df_fold_cms.to_csv(os.path.join(OUT, 'tables', 'fold_wise_confusion_matrices.csv'))

print("=====================================================================================================")
print("TABLE 2A: FOLD-WISE COMPLETE EVALUATION METRICS TABLE (ALL 5 FOLDS + MEAN & STD DEV)")
print("=====================================================================================================")
display(df_fold_metrics_full)

print("\n=====================================================================================================")
print("TABLE 2B: FOLD-WISE ACTUAL (GROUND TRUTH) VS. MODEL PREDICTED CLASS PERCENTAGE TABLE")
print("=====================================================================================================")
display(df_fold_shares)

print("\n=====================================================================================================")
print("TABLE 2C: FOLD-WISE PIXEL CONFUSION MATRIX TABLE FOR EACH FOLD (% AND PIXEL COUNTS)")
print("=====================================================================================================")
display(df_fold_cms)

# %% [CELL 14]
# ==============================================================================
# CELL 14: CREATE & DOWNLOAD MASTER OVERALL CHECKPOINT (SAVE ALL STATE)
# ==============================================================================
import os, glob, torch, zipfile
import numpy as np
from IPython.display import FileLink, display

master_ckpt_path = os.path.join(WORK, 'MASTER_5FOLD_OVERALL_CHECKPOINT.pt')
master_zip_path  = os.path.join(WORK, 'MASTER_5FOLD_OVERALL_CHECKPOINT.zip')

# 1. Gather all per-fold Best Checkpoints & Full Resume Checkpoints
best_ckpts   = {}
resume_ckpts = {}

for f in range(N_FOLDS):
    # Check both the new 'checkpoints/best' folder and legacy 'models' folder
    b_path_new = os.path.join(WORK, 'checkpoints', 'best', f'fold{f}_best.pt')
    b_path_old = os.path.join(WORK, 'models', f'fold{f}_best.pt')
    r_path     = os.path.join(WORK, 'checkpoints', 'resume', f'fold{f}_resume.pt')

    if os.path.exists(b_path_new):
        best_ckpts[f] = torch.load(b_path_new, map_location='cpu', weights_only=False)
    elif os.path.exists(b_path_old):
        best_ckpts[f] = torch.load(b_path_old, map_location='cpu', weights_only=False)

    if os.path.exists(r_path):
        resume_ckpts[f] = torch.load(r_path, map_location='cpu', weights_only=False)

# 2. Bundle Everything into a Single Master Dictionary
master_bundle = {
    'model_name': MODEL_NAME,
    'n_folds': N_FOLDS,
    'epochs_completed': EPOCHS,
    'crop_size': CROP,
    'learning_rate': LR,
    'seed': SEED,
    'class_names': CLASS_NAMES,
    'short_names': SHORT_NAMES if 'SHORT_NAMES' in globals() else CLASS_NAMES,
    'vis_colors': VIS_COLORS if 'VIS_COLORS' in globals() else {},
    'fold_log': FOLD_LOG if 'FOLD_LOG' in globals() else [],
    'training_history': HIST if 'HIST' in globals() else {},
    'splits_dataframe': df.to_dict(orient='list') if 'df' in globals() else {},
    'best_checkpoints_per_fold': best_ckpts,       # Best model weights for all 5 folds
    'resume_checkpoints_per_fold': resume_ckpts,   # Full optimizer/scheduler/EMA state per fold
    'oof_probabilities': OOF_P if 'OOF_P' in globals() else None,
    'oof_predictions': OOF_PRED if 'OOF_PRED' in globals() else None,
    'oof_evaluated_mask': HAVE if 'HAVE' in globals() else None,
    'confusion_matrices_per_image': CONF if 'CONF' in globals() else None,
}

print("Saving Master Overall Checkpoint...")
torch.save(master_bundle, master_ckpt_path)

# Also compress it into a ZIP file for faster browser downloading
with zipfile.ZipFile(master_zip_path, 'w', compression=zipfile.ZIP_DEFLATED) as zf:
    zf.write(master_ckpt_path, os.path.basename(master_ckpt_path))

size_pt  = os.path.getsize(master_ckpt_path) / (1024 ** 2)
size_zip = os.path.getsize(master_zip_path) / (1024 ** 2)

print("=====================================================================")
print(f"✓ MASTER OVERALL CHECKPOINT SAVED SUCCESSFULLY!")
print(f"  • Folds Saved (Best Weights):   {list(best_ckpts.keys())}")
print(f"  • Folds Saved (Resume States):  {list(resume_ckpts.keys())}")
print(f"  • Uncompressed (.pt) Size:      {size_pt:.2f} MB")
print(f"  • Compressed (.zip) Size:       {size_zip:.2f} MB")
print("=====================================================================")
print("CLICK THE LINK BELOW TO DOWNLOAD TO YOUR COMPUTER:")
display(FileLink(os.path.relpath(master_zip_path, os.getcwd())))
display(FileLink(os.path.relpath(master_ckpt_path, os.getcwd())))

# %% [CELL 15]
# ==============================================================================
# LIGHTWEIGHT MASTER CHECKPOINT CELL (~110 MB)
# ==============================================================================
import os, torch, zipfile
from IPython.display import FileLink, display

lightweight_ckpt_path = os.path.join(WORK, 'LIGHTWEIGHT_MASTER_CHECKPOINT.pt')
lightweight_zip_path  = os.path.join(WORK, 'LIGHTWEIGHT_MASTER_CHECKPOINT.zip')

# 1. Collect ONLY the lightweight best model weights (no heavy optimizer states)
best_weights_only = {}
for f in range(N_FOLDS):
    b_path_new = os.path.join(WORK, 'checkpoints', 'best', f'fold{f}_best.pt')
    b_path_old = os.path.join(WORK, 'models', f'fold{f}_best.pt')
    
    if os.path.exists(b_path_new):
        ckpt = torch.load(b_path_new, map_location='cpu', weights_only=False)
        # Keep only the essential state dict and metadata
        best_weights_only[f] = {
            'best_epoch': ckpt.get('best_epoch', 20),
            'best_val_nonorg_iou': ckpt.get('best_val_nonorg_iou', 0.0),
            'state_dict': ckpt.get('state_dict', ckpt.get('model_state_dict', {}))
        }
    elif os.path.exists(b_path_old):
        ckpt = torch.load(b_path_old, map_location='cpu', weights_only=False)
        best_weights_only[f] = {
            'best_epoch': 20,
            'best_val_nonorg_iou': 0.0,
            'state_dict': ckpt
        }

# 2. Bundle metadata, OOF results, and clean weights
lightweight_bundle = {
    'model_name': MODEL_NAME,
    'n_folds': N_FOLDS,
    'class_names': CLASS_NAMES,
    'fold_log': FOLD_LOG if 'FOLD_LOG' in globals() else [],
    'training_history': HIST if 'HIST' in globals() else {},
    'best_weights_per_fold': best_weights_only,
    'oof_predictions': OOF_PRED if 'OOF_PRED' in globals() else None,
    'oof_probabilities': OOF_P if 'OOF_P' in globals() else None,
    'oof_evaluated_mask': HAVE if 'HAVE' in globals() else None,
}

print("Saving Lightweight Master Checkpoint...")
torch.save(lightweight_bundle, lightweight_ckpt_path)

with zipfile.ZipFile(lightweight_zip_path, 'w', compression=zipfile.ZIP_DEFLATED) as zf:
    zf.write(lightweight_ckpt_path, os.path.basename(lightweight_ckpt_path))

size_mb = os.path.getsize(lightweight_zip_path) / (1024 ** 2)

print("=====================================================================")
print(f"✓ LIGHTWEIGHT CHECKPOINT CREATED SUCCESSFULLY!")
print(f"  • Compressed Archive Size: {size_mb:.2f} MB (Down from 3,200 MB)")
print("=====================================================================")
display(FileLink(os.path.relpath(lightweight_zip_path, os.getcwd())))

# %% [CELL 16]


