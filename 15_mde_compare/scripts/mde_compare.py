"""Compare Depth-Anything-V2-Metric-Indoor-Small (RGB only) against D435 aligned depth
on the same lit-room frame. Run in a venv with torch + transformers.
"""
import json
import os
import sys
import time

import numpy as np
import torch
from PIL import Image

os.environ.setdefault("HF_HUB_OFFLINE", "1")
os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")
os.environ.setdefault("USE_HUB_KERNELS", "0")

from transformers import AutoImageProcessor, AutoModelForDepthEstimation

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA = os.path.join(ROOT, "data")
OUT = os.path.join(ROOT, "outputs")
EVID = os.path.join(ROOT, "evidence")
MODEL = os.path.join(ROOT, "_model")
for d in (OUT, EVID):
    os.makedirs(d, exist_ok=True)

meta = json.load(open(os.path.join(DATA, "capture_meta.json"), encoding="utf-8"))
d435 = np.load(os.path.join(DATA, "d435_aligned_depth_median.npy"))
img_rgb = np.array(Image.open(os.path.join(DATA, "color_median.png")).convert("RGB"))
H, W = d435.shape

t0 = time.time()
proc = AutoImageProcessor.from_pretrained(MODEL, local_files_only=True)
model = AutoModelForDepthEstimation.from_pretrained(MODEL, local_files_only=True).to("cuda").eval()
inputs = proc(images=img_rgb, return_tensors="pt").to("cuda")
with torch.no_grad():
    pred = model(**inputs).predicted_depth  # [1,h,w] metric meters
pred = torch.nn.functional.interpolate(pred.unsqueeze(1), size=(H, W), mode="bicubic", align_corners=False)[0, 0]
mde = pred.detach().cpu().numpy().astype(np.float32)
torch.cuda.synchronize()
elapsed = time.time() - t0

valid = (d435 > 0.2) & (d435 < 8.0) & np.isfinite(mde) & (mde > 0)


def metrics(z, gt, mask):
    e = z[mask] - gt[mask]
    rel = np.abs(e) / gt[mask]
    ratio = np.maximum(z[mask] / gt[mask], gt[mask] / z[mask])
    return {
        "n_px": int(mask.sum()),
        "median_abs_err_m": round(float(np.median(np.abs(e))), 4),
        "rmse_m": round(float(np.sqrt(np.mean(e ** 2))), 4),
        "bias_median_m": round(float(np.median(e)), 4),
        "abs_rel_median": round(float(np.median(rel)), 4),
        "delta1_frac": round(float((ratio < 1.25).mean()), 4),
    }


overall = metrics(mde, d435, valid)
bins = [(0.2, 2.0), (2.0, 4.0), (4.0, 6.0), (6.0, 8.0)]
by_bin = []
for lo, hi in bins:
    m = valid & (d435 >= lo) & (d435 < hi)
    r = metrics(mde, d435, m) if m.sum() > 500 else {"n_px": int(m.sum())}
    r["range_m"] = [lo, hi]
    by_bin.append(r)

mde_cov_ratio = float(((mde > 0) & np.isfinite(mde)).mean())
row = {
    "model": "depth-anything/Depth-Anything-V2-Metric-Indoor-Small-hf",
    "params_note": "99,173,660 bytes safetensors",
    "device": "cuda RTX 5070 Ti 16GB",
    "elapsed_incl_load_s": round(elapsed, 2),
    "d435_valid_ratio": meta["aligned_depth_valid_ratio"],
    "mde_dense_ratio": round(mde_cov_ratio, 4),
    "mde_range_m": [round(float(mde.min()), 3), round(float(mde.max()), 3)],
    "d435_range_in_valid_m": [round(float(d435[valid].min()), 3), round(float(d435[valid].max()), 3)],
    "overall_vs_d435": overall,
    "by_d435_range": by_bin,
}
with open(os.path.join(OUT, "summary.json"), "w", encoding="utf-8") as f:
    json.dump(row, f, indent=2, ensure_ascii=False)
np.save(os.path.join(OUT, "mde_depth_m.npy"), mde)

with open(os.path.join(EVID, "mde_vs_d435_depth_stats.txt"), "w", encoding="utf-8") as f:
    f.write(json.dumps(row, indent=2, ensure_ascii=False))
    f.write("\n\nColumns: range_m | n_px | median_abs_err_m | rmse_m | bias_median_m | abs_rel_median | delta1_frac\n")
    for r in by_bin:
        f.write(f"{r.get('range_m')} | {r.get('n_px')} | {r.get('median_abs_err_m')} | {r.get('rmse_m')} | {r.get('bias_median_m')} | {r.get('abs_rel_median')} | {r.get('delta1_frac')}\n")

print("MDE_COMPARE_OK", json.dumps(row, ensure_ascii=False), flush=True)
