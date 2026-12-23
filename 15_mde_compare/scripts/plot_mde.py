"""Plot MDE vs D435 comparison figures (run in a venv with cv2/matplotlib)."""
import json
import os

import cv2
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA = os.path.join(ROOT, "data")
OUT = os.path.join(ROOT, "outputs")
EVID = os.path.join(ROOT, "evidence")

d435 = np.load(os.path.join(DATA, "d435_aligned_depth_median.npy"))
mde = np.load(os.path.join(OUT, "mde_depth_m.npy"))
img = cv2.cvtColor(cv2.imread(os.path.join(DATA, "color_median.png")), cv2.COLOR_BGR2RGB)
row = json.load(open(os.path.join(OUT, "summary.json"), encoding="utf-8"))
valid = (d435 > 0.2) & (d435 < 8.0) & np.isfinite(mde) & (mde > 0)

fm = np.where((d435 > 0.2) & (d435 < 8), d435, np.nan)
em = np.where((mde > 0.2) & (mde < 8), mde, np.nan)
fig, ax = plt.subplots(2, 2, figsize=(12, 7))
ax[0, 0].imshow(img); ax[0, 0].set_title("RGB (median of 10 frames)")
im1 = ax[0, 1].imshow(fm, cmap="turbo", vmin=0.5, vmax=8); ax[0, 1].set_title("D435 aligned depth (m)")
plt.colorbar(im1, ax=ax[0, 1], fraction=0.03)
im2 = ax[1, 0].imshow(em, cmap="turbo", vmin=0.5, vmax=8); ax[1, 0].set_title("MDE DA-V2 Metric Indoor Small (m)")
plt.colorbar(im2, ax=ax[1, 0], fraction=0.03)
err = np.where(valid, mde - d435, np.nan)
im3 = ax[1, 1].imshow(err, cmap="coolwarm", vmin=-3, vmax=3); ax[1, 1].set_title("MDE - D435 (m)")
plt.colorbar(im3, ax=ax[1, 1], fraction=0.03)
for a in ax.ravel():
    a.axis("off")
plt.tight_layout()
plt.savefig(os.path.join(EVID, "d435_vs_mde_depth_side_by_side.png"), dpi=130)
plt.close()

bins = [r for r in row["by_d435_range"] if r.get("n_px", 0) > 500]
plt.figure(figsize=(6, 4))
plt.bar([f"{r['range_m'][0]}-{r['range_m'][1]}m" for r in bins], [r["median_abs_err_m"] for r in bins])
plt.ylabel("median abs err vs D435 (m)")
plt.title("DA-V2 metric indoor small vs D435 by range")
plt.grid(alpha=0.3)
plt.tight_layout()
plt.savefig(os.path.join(EVID, "mde_abs_err_by_range.png"), dpi=130)
plt.close()
print("PLOT_OK")
