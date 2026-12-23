"""Overnight sweep on real D435 depth frames: temporal fusion, spatial filtering,
backprojection, noise robustness, and 2.5D mesh closure.
"""
import csv
import json
import os
import sys
import warnings

import cv2
import numpy as np
import scipy.ndimage as ndi
import trimesh

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA = os.path.join(ROOT, "data")
OUT = os.path.join(ROOT, "outputs")
EVID = os.path.join(ROOT, "evidence")
for d in (OUT, EVID):
    os.makedirs(d, exist_ok=True)

with open(os.path.join(DATA, "intrinsics.json"), encoding="utf-8") as f:
    META = json.load(f)
with open(os.path.join(DATA, "frame_stats.json"), encoding="utf-8") as f:
    FSTATS = json.load(f)

SCALE = META["depth_scale_m_per_unit"]
FX, FY = META["depth_fx"], META["depth_fy"]
CX, CY = META["depth_ppx"], META["depth_ppy"]
H, W = META["depth_height"], META["depth_width"]
MAX_RANGE_M = 20.0  # reject uint16 65535 sentinel and far outliers

files = sorted(f for f in os.listdir(DATA) if f.startswith("depth_") and f.endswith(".npy"))
stack = np.stack([np.load(os.path.join(DATA, f)) for f in files]).astype(np.float32)
N = stack.shape[0]
meters = stack * SCALE
valid = (meters > 0.05) & (meters < MAX_RANGE_M)
meters[~valid] = np.nan
print(f"LOADED {N} frames {W}x{H}, scale={SCALE:.9f}")


def clean(m):
    out = np.nan_to_num(m, nan=0.0, posinf=0.0)
    return out


def stats_of(m, tag, kernel=0, k_frames=1):
    v = m > 0
    z = m[v]
    # local gradient smoothness on valid neighbours
    gx = np.abs(np.diff(m, axis=1))
    gy = np.abs(np.diff(m, axis=0))
    grad = float(np.nanmean(np.concatenate([gx.ravel(), gy.ravel()])))
    pts = backproject(m)
    return {
        "tag": tag,
        "temporal_frames": k_frames,
        "spatial_kernel": kernel,
        "valid_ratio": float(v.mean()),
        "min_m": float(z.min()) if z.size else None,
        "max_m": float(z.max()) if z.size else None,
        "mean_m": float(z.mean()) if z.size else None,
        "std_m": float(z.std()) if z.size else None,
        "p05_m": float(np.percentile(z, 5)) if z.size else None,
        "p95_m": float(np.percentile(z, 95)) if z.size else None,
        "mean_abs_grad_m": grad,
        "points": int(pts.shape[0]),
    }


def backproject(m):
    v, u = np.nonzero(m > 0)
    z = m[v, u]
    return np.column_stack([(u - CX) / FX * z, (v - CY) / FY * z, z])


def colorize(m):
    v = m > 0
    z = np.where(v, m, 0.0)
    lo, hi = np.nanpercentile(z[v], [5, 95]) if v.any() else (0.0, 1.0)
    norm = np.clip((z - lo) / max(hi - lo, 1e-6), 0, 1)
    img = cv2.applyColorMap((norm * 255).astype(np.uint8), cv2.COLORMAP_JET)
    img[~v] = 0
    return img


rows = []
# 1. temporal fusion sweep (median over last k frames ending at frame N-1)
fused = {}
for k in (1, 5, 15, 30, 60, 120):
    sub = meters[-k:]
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        m = np.nanmedian(sub, axis=0)
    fused[k] = m
    rows.append(stats_of(clean(m), f"temporal_median_k{k}", 0, k))
    print("TEMPORAL", k, rows[-1]["valid_ratio"], rows[-1]["points"])

# 2. spatial median filter sweep on k=15 fusion
for kern in (3, 5, 7):
    base15 = np.nan_to_num(fused[15], nan=0.0).astype(np.float32)
    m = ndi.median_filter(base15, size=kern)
    m[~(base15 > 0)] = 0.0
    rows.append(stats_of(m, f"spatial_median_k{kern}_on_t15", kern, 15))
    print("SPATIAL", kern, rows[-1]["valid_ratio"], rows[-1]["points"])

# 3. noise robustness: inject sigma mm into the SAME 60-frame window, then fuse
rng = np.random.default_rng(42)
base = fused[60]
single = clean(meters[0])
window = meters[-60:].copy()
noise_rows = []
for sigma_mm in (0.0, 1.0, 2.0, 5.0, 10.0):
    noisy_win = window.copy()
    mask = ~np.isnan(noisy_win)
    noisy_win[mask] += rng.normal(0.0, sigma_mm / 1000.0, size=int(mask.sum()))
    noisy_win = np.maximum(noisy_win, 0.0)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        est15 = np.nanmedian(noisy_win[-15:], axis=0)
        est60 = np.nanmedian(noisy_win, axis=0)
    for label, est in (("single", clean(noisy_win[0])), ("temporal15", clean(est15)), ("temporal60", clean(est60))):
        common = (base > 0) & (est > 0)
        rmse = float(np.sqrt(np.mean((est[common] - base[common]) ** 2))) if common.any() else None
        noise_rows.append({"sigma_mm": sigma_mm, "method": label, "rmse_m": rmse, "n_common": int(common.sum())})
    print("NOISE", sigma_mm, noise_rows[-3:])

# 4. 2.5D mesh from k=15 fusion (valid adjacent pixels only)
m15 = clean(fused[15])
valid_m = m15 > 0
ys, xs = np.mgrid[0:H, 0:W]
verts = np.column_stack([
    (xs[valid_m] - CX) / FX * m15[valid_m],
    (ys[valid_m] - CY) / FY * m15[valid_m],
    m15[valid_m],
]).astype(np.float64)

# indexed grid faces where all 4 corners are valid
idx = np.full((H, W), -1, dtype=np.int64)
idx[valid_m] = np.arange(int(valid_m.sum()))
a = idx[:-1, :-1]
b = idx[:-1, 1:]
c = idx[1:, 1:]
d = idx[1:, :-1]
quad_ok = (a >= 0) & (b >= 0) & (c >= 0) & (d >= 0)
faces1 = np.column_stack([a[quad_ok], b[quad_ok], c[quad_ok]])
faces2 = np.column_stack([a[quad_ok], c[quad_ok], d[quad_ok]])
faces = np.vstack([faces1, faces2]).astype(np.int64)
mesh = trimesh.Trimesh(vertices=verts, faces=faces, process=False)
mesh.export(os.path.join(OUT, "d435_fused15_surface.ply"))
mesh_info = {
    "vertices": int(len(mesh.vertices)),
    "faces": int(len(mesh.faces)),
    "watertight_open_surface": bool(mesh.is_watertight),
    "volume_open_surface_m3": float(mesh.volume) if len(mesh.faces) else None,
    "bounds_m": mesh.bounds.tolist(),
}
print("MESH", json.dumps(mesh_info))

# 5. evidence panels
pan = np.hstack([colorize(single), colorize(m15), colorize(clean(fused[60]))])
cv2.imwrite(os.path.join(EVID, "temporal_median_suppresses_D435_outliers.png"), pan)
for kern in (3, 5, 7):
    sm = ndi.median_filter(m15.astype(np.float32), size=kern)
    sm[~valid_m] = 0.0
    cv2.imwrite(os.path.join(EVID, f"spatial_median_kernel{kern}_on_15frame_median.png"), colorize(sm))

with open(os.path.join(OUT, "sweep_results.csv"), "w", newline="", encoding="utf-8-sig") as f:
    w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
    w.writeheader()
    w.writerows(rows)
with open(os.path.join(OUT, "noise_results.csv"), "w", newline="", encoding="utf-8-sig") as f:
    w = csv.DictWriter(f, fieldnames=list(noise_rows[0].keys()))
    w.writeheader()
    w.writerows(noise_rows)
with open(os.path.join(OUT, "summary.json"), "w", encoding="utf-8") as f:
    json.dump({
        "frames": N,
        "frame_capture_elapsed_s": FSTATS["elapsed_s"],
        "device_serial": META["device"]["serial"],
        "firmware": META["device"]["firmware"],
        "usb_type": META["device"]["usb_type"],
        "depth_scale_m_per_unit": SCALE,
        "intrinsics": {"fx": FX, "fy": FY, "ppx": CX, "ppy": CY},
        "max_range_m": MAX_RANGE_M,
        "temporal_spatial_rows": rows,
        "noise_rows": noise_rows,
        "mesh": mesh_info,
    }, f, indent=2, ensure_ascii=False)
print("DONE 01_d435_depth")
