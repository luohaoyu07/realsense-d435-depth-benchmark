"""D435 有效深度 + DepthAnythingV2 稠密深度融合后，重跑物体级 3D 坐标聚类管线。

复用 11 的 run_pipeline（体素/统计离群/RANSAC 平面/欧氏聚类/PCA OBB）。
对比 3 种输入、2 组聚类参数：D435-only / MDE-only / 融合（D435 有效优先，空洞用 MDE 2-8 m）。
"""
import importlib.util
import json
import os
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(HERE))
OUT = os.path.join(os.path.dirname(HERE), "outputs")
EVID = os.path.join(os.path.dirname(HERE), "evidence")
os.makedirs(OUT, exist_ok=True)
os.makedirs(EVID, exist_ok=True)

spec = importlib.util.spec_from_file_location(
    "objpipe", os.path.join(ROOT, "11_d435_objects", "scripts", "object3d_pipeline.py"))
objpipe = importlib.util.module_from_spec(spec)
spec.loader.exec_module(objpipe)

# 对齐后的彩色网格内参（14/15 实读）
FX, FY, CX, CY = 606.6066, 605.6991, 320.1426, 255.0371
ZMIN, ZMAX = 1.5, 8.0

d435 = np.load(os.path.join(ROOT, "15_mde_compare", "data", "d435_aligned_depth_median.npy")).astype(np.float32)
mde = np.load(os.path.join(ROOT, "15_mde_compare", "outputs", "mde_depth_m.npy")).astype(np.float32)

valid_d = np.isfinite(d435) & (d435 > 0.2) & (d435 < 8.0)
valid_m = np.isfinite(mde) & (mde > 2.0) & (mde < 8.0)
mde_fill = valid_m & (~valid_d)


def backproject(depth):
    v, u = np.nonzero(np.isfinite(depth) & (depth > ZMIN) & (depth < ZMAX))
    z = depth[v, u].astype(np.float64)
    x = (u - CX) * z / FX
    y = (v - CY) * z / FY
    return np.column_stack([x, y, z])


inputs = {
    "d435_only": np.where(valid_d, d435, np.nan),
    "mde_only": np.where(valid_m, mde, np.nan),
    "fusion": np.where(valid_d, d435, np.where(mde_fill, mde, np.nan)),
}

# 输入掩膜统计
mask_stats = {
    "valid_d435_px": int(valid_d.sum()),
    "valid_mde_2_8m_px": int(valid_m.sum()),
    "filled_by_mde_px": int(mde_fill.sum()),
    "filled_overall_gt_1.5m_px": int((mde_fill & (mde > ZMIN)).sum()),
    "d435_only_gt_1.5m_px": int((valid_d & (d435 > ZMIN) & (d435 < ZMAX)).sum()),
    "fusion_gt_1.5m_px": int((np.isfinite(inputs["fusion"]) & (inputs["fusion"] > ZMIN)).sum()),
}

CONFIGS = [
    {"voxel": 0.02, "eps": 0.04, "plane_thresh": 0.025},  # 11 最佳
    {"voxel": 0.02, "eps": 0.06, "plane_thresh": 0.025},
]

records = []
for name, dep in inputs.items():
    pts = backproject(dep)
    for cfg in CONFIGS:
        rec = objpipe.run_pipeline(pts, cfg["voxel"], cfg["eps"], cfg["plane_thresh"])
        objs = rec["objects"]
        ext = np.array([o["extent_m"] for o in objs]) if objs else np.zeros((0, 3))
        diag = np.linalg.norm(ext, axis=1) if len(ext) else np.zeros(0)
        vol = np.prod(ext, axis=1) if len(ext) else np.zeros(0)
        small = int((diag < 0.8).sum()) if len(diag) else 0
        records.append({
            "input": name, **cfg,
            "pts_raw": int(len(pts)),
            "pts_voxel": rec["pts_voxel"], "pts_after_sor": rec["pts_after_sor"],
            "plane_inliers": rec["plane_inliers"], "pts_rest": rec["pts_rest"],
            "n_clusters": rec["n_clusters"],
            "cluster_diag_med_m": round(float(np.median(diag)), 4) if len(diag) else None,
            "cluster_diag_p90_m": round(float(np.percentile(diag, 90)), 4) if len(diag) else None,
            "cluster_diag_max_m": round(float(diag.max()), 4) if len(diag) else None,
            "cluster_vol_med_m3": round(float(np.median(vol)), 5) if len(vol) else None,
            "n_small_clusters_diag_lt_0.8m": small,
            "objects": objs[:10],
        })
        print(f"[{name} eps={cfg['eps']}] pts={len(pts)} clusters={rec['n_clusters']} "
              f"med_diag={records[-1]['cluster_diag_med_m']} small={small}", flush=True)

with open(os.path.join(OUT, "fusion_object_sweep.json"), "w", encoding="utf-8") as f:
    json.dump({"mask_stats": mask_stats, "intrinsics": {"fx": FX, "fy": FY, "cx": CX, "cy": CY},
               "zmin": ZMIN, "zmax": ZMAX, "configs": CONFIGS, "records": records}, f, ensure_ascii=False, indent=2)

# 证据图：三输入俯视图 (X-Z) + 簇尺寸直方
fig, axes = plt.subplots(1, 3, figsize=(16, 5), sharex=True, sharey=True)
for ax, (name, dep) in zip(axes, inputs.items()):
    pts = backproject(dep)
    if len(pts) > 30000:
        pts = pts[:: max(1, len(pts) // 30000)]
    ax.scatter(pts[:, 0], pts[:, 2], s=0.3, alpha=0.5)
    ax.set_title(f"{name}\n({mask_stats.get(name+'_gt_1.5m_px', '')} pts>1.5m)" if name in mask_stats else name)
    ax.set_xlabel("X right (m)")
    ax.grid(alpha=0.3)
axes[0].set_ylabel("Z forward (m)")
axes[0].invert_yaxis() if False else None
plt.tight_layout()
plt.savefig(os.path.join(EVID, "three_inputs_topview_xz.png"), dpi=140)
plt.close()

fig, ax = plt.subplots(figsize=(8, 4.5))
names = [f"{r['input']}\neps={r['eps']}" for r in records]
vals = [r["cluster_diag_med_m"] or 0 for r in records]
ax.bar(range(len(records)), vals, color=["#4c72b0"] * len(records))
for i, r in enumerate(records):
    ax.text(i, (r["cluster_diag_med_m"] or 0), f"{r['n_clusters']}cl\nsmall={r['n_small_clusters_diag_lt_0.8m']}",
            ha="center", va="bottom", fontsize=7)
ax.set_xticks(range(len(records)))
ax.set_xticklabels(names, fontsize=7)
ax.set_ylabel("median cluster bbox diagonal (m)")
ax.set_title("cluster size by depth input and eps")
plt.tight_layout()
plt.savefig(os.path.join(EVID, "cluster_size_by_input.png"), dpi=140)
plt.close()

with open(os.path.join(EVID, "fusion_object_sweep.txt"), "w", encoding="utf-8") as f:
    f.write("mask_stats: " + json.dumps(mask_stats) + "\n\n")
    for r in records:
        f.write(f"{r['input']} voxel={r['voxel']} eps={r['eps']} plane={r['plane_thresh']} "
                f"pts_raw={r['pts_raw']} voxel_pts={r['pts_voxel']} sor_pts={r['pts_after_sor']} "
                f"plane_inl={r['plane_inliers']} rest={r['pts_rest']} clusters={r['n_clusters']} "
                f"diag_med={r['cluster_diag_med_m']} diag_p90={r['cluster_diag_p90_m']} "
                f"diag_max={r['cluster_diag_max_m']} vol_med={r['cluster_vol_med_m3']} "
                f"small_lt0.8m={r['n_small_clusters_diag_lt_0.8m']}\n")
    f.write("\nTop clusters (first 3 per record):\n")
    for r in records:
        f.write(f"- {r['input']} eps={r['eps']}: "
                + "; ".join(f"n={o['n_points']} c={o['center_xyz_m']} ext={o['extent_m']}" for o in r["objects"][:3]) + "\n")

print("FUSION_SWEEP_OK", flush=True)
