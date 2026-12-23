"""Single-view D435 point cloud -> object-level 3D coordinates (camera frame).

Pipeline: temporal median -> backproject -> voxel downsample -> statistical outlier
removal -> iterative RANSAC plane removal -> Euclidean clustering -> PCA oriented
bounding box -> center (x,y,z)+size in camera optical frame (x right, y down, z forward).
Sweeps voxel / cluster eps / plane threshold on two 30-frame windows and reports
cross-window center repeatability.
"""
import csv
import itertools
import json
import os
import time

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import connected_components
from scipy.spatial import cKDTree

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SRC = os.path.join(ROOT, "..", "01_d435_depth", "data")
OUT = os.path.join(ROOT, "outputs")
EVID = os.path.join(ROOT, "evidence")
for d in (OUT, EVID):
    os.makedirs(d, exist_ok=True)

META = json.load(open(os.path.join(SRC, "intrinsics.json"), encoding="utf-8"))
SCALE = META["depth_scale_m_per_unit"]
FX, FY, CX, CY = META["depth_fx"], META["depth_fy"], META["depth_ppx"], META["depth_ppy"]
ZMIN, ZMAX = 1.5, 6.0


def fused_depth(frames):
    arr = np.stack([np.load(os.path.join(SRC, f"depth_{i:04d}.npy")) for i in frames]).astype(np.float32) / 1000.0
    arr[arr <= 0] = np.nan
    med = np.nanmedian(arr, axis=0)
    return med


def backproject(depth):
    v, u = np.nonzero(np.isfinite(depth) & (depth > ZMIN) & (depth < ZMAX))
    z = depth[v, u].astype(np.float64)
    x = (u - CX) * z / FX
    y = (v - CY) * z / FY
    return np.column_stack([x, y, z])


def voxel_downsample(pts, voxel):
    keys = np.floor(pts / voxel).astype(np.int64)
    keys -= keys.min(axis=0)
    dims = keys.max(axis=0) + 1
    flat = (keys[:, 0] * dims[1] + keys[:, 1]) * dims[2] + keys[:, 2]
    order = np.argsort(flat, kind="stable")
    flat_s = flat[order]
    pts_s = pts[order]
    uniq, start = np.unique(flat_s, return_index=True)
    sums = np.add.reduceat(pts_s, start, axis=0)
    counts = np.diff(np.append(start, len(flat_s))).astype(np.float64)
    return sums / counts[:, None]


def statistical_outlier(pts, k=16, std_ratio=1.0):
    if std_ratio is None or len(pts) < k + 1:
        return np.ones(len(pts), dtype=bool)
    tree = cKDTree(pts)
    d, _ = tree.query(pts, k=k + 1)
    md = d[:, 1:].mean(axis=1)
    thr = md.mean() + std_ratio * md.std()
    return md <= thr


def ransac_planes(pts, thresh, max_planes=3, iters=400, seed=0):
    rng = np.random.default_rng(seed)
    remaining = np.arange(len(pts))
    planes = []
    for _ in range(max_planes):
        if len(remaining) < 50:
            break
        sub = pts[remaining]
        best_cnt, best_in = 0, None
        for _ in range(iters):
            idx = rng.choice(len(sub), 3, replace=False)
            p0, p1, p2 = sub[idx]
            n = np.cross(p1 - p0, p2 - p0)
            nn = np.linalg.norm(n)
            if nn < 1e-9:
                continue
            n = n / nn
            if n[2] < 0:
                n = -n
            d = -n @ p0
            dist = np.abs(sub @ n + d)
            inl = dist < thresh
            c = int(inl.sum())
            if c > best_cnt:
                best_cnt, best_in, best_nd = c, inl, (n, d)
        if best_cnt < 80:
            break
        in_pts = sub[best_in]
        ctr = in_pts.mean(axis=0)
        _, _, vt = np.linalg.svd(in_pts - ctr, full_matrices=False)
        n = vt[2]
        if n[2] < 0:
            n = -n
        d = -n @ ctr
        inl = np.abs(sub @ n + d) < thresh
        if inl.sum() < 80:
            break
        planes.append({"normal": n.tolist(), "d": float(d), "inliers": int(inl.sum())})
        remaining = remaining[~inl]
    return planes, remaining


def cluster_points(pts, eps, min_pts):
    if len(pts) < min_pts:
        return np.zeros(len(pts), dtype=np.int32), 0
    tree = cKDTree(pts)
    pairs = tree.query_pairs(r=eps, output_type="ndarray")
    if len(pairs) == 0:
        return np.zeros(len(pts), dtype=np.int32), 0
    n = len(pts)
    g = csr_matrix((np.ones(len(pairs)), (pairs[:, 0], pairs[:, 1])), shape=(n, n))
    g = g + g.T
    ncomp, labels = connected_components(g, directed=False)
    cnt = np.bincount(labels, minlength=ncomp)
    valid = np.nonzero(cnt >= min_pts)[0]
    remap = np.full(ncomp, -1, dtype=np.int32)
    remap[valid] = np.arange(len(valid), dtype=np.int32)
    return remap[labels], len(valid)


def obb(pts):
    ctr = pts.mean(axis=0)
    cov = np.cov((pts - ctr).T)
    w, v = np.linalg.eigh(cov)
    v = v[:, ::-1]
    if v[2, 2] < 0:
        v[:, 2] = -v[:, 2]
    proj = (pts - ctr) @ v
    lo, hi = proj.min(axis=0), proj.max(axis=0)
    mid = (lo + hi) / 2
    center = ctr + v @ mid
    extent = hi - lo
    return center, extent, v


def run_pipeline(pts_raw, voxel, eps, plane_thresh, sor_ratio=1.0, min_pts=150, max_planes=3):
    pts = voxel_downsample(pts_raw, voxel)
    keep = statistical_outlier(pts, k=16, std_ratio=sor_ratio)
    pts = pts[keep]
    n_after_sor = len(pts)
    planes, remaining = ransac_planes(pts, plane_thresh, max_planes=max_planes)
    rest = pts[remaining]
    labels, n_cl = cluster_points(rest, eps, min_pts)
    objs = []
    for c in range(n_cl):
        sub = rest[labels == c]
        center, extent, axes = obb(sub)
        objs.append({
            "n_points": int(len(sub)),
            "center_xyz_m": [round(float(x), 4) for x in center],
            "extent_m": [round(float(x), 4) for x in extent],
            "mean_z_m": round(float(sub[:, 2].mean()), 4),
            "bbox_min_xyz_m": [round(float(x), 4) for x in sub.min(axis=0)],
            "bbox_max_xyz_m": [round(float(x), 4) for x in sub.max(axis=0)],
            "pca_axes": [[round(float(x), 4) for x in axes[:, i]] for i in range(3)],
        })
    objs.sort(key=lambda o: -o["n_points"])
    return {
        "pts_raw": int(len(pts_raw)), "pts_voxel": int(keep.size), "pts_after_sor": n_after_sor,
        "planes": planes, "plane_inliers": int(sum(p["inliers"] for p in planes)),
        "pts_rest": int(len(rest)), "n_clusters": int(n_cl), "objects": objs,
    }


def match_repeatability(objs_a, objs_b, max_dist=0.30):
    if not objs_a or not objs_b:
        return 0, None, None
    ca = np.array([o["center_xyz_m"] for o in objs_a])
    cb = np.array([o["center_xyz_m"] for o in objs_b])
    d = np.linalg.norm(ca[:, None, :] - cb[None, :, :], axis=2)
    ia, ib = np.unravel_index(np.argsort(d, axis=None), d.shape)
    used_a, used_b, shifts, ext_rel = set(), set(), [], []
    for a, b in zip(ia, ib):
        if a in used_a or b in used_b or d[a, b] > max_dist:
            continue
        used_a.add(a)
        used_b.add(b)
        shifts.append(float(d[a, b]))
        ea = np.array(objs_a[a]["extent_m"])
        eb = np.array(objs_b[b]["extent_m"])
        ext_rel.append(float(np.abs(ea - eb).mean() / max((ea.mean() + eb.mean()) / 2, 1e-6)))
    if not shifts:
        return 0, None, None
    return len(shifts), float(np.median(shifts)), float(np.median(ext_rel))


def main():
    t0 = time.time()
    win_a = fused_depth(range(90, 120))
    win_b = fused_depth(range(0, 30))
    pts_a = backproject(win_a)
    pts_b = backproject(win_b)
    print("PTS", len(pts_a), len(pts_b), flush=True)

    configs = list(itertools.product([0.02, 0.03, 0.04], [0.04, 0.06, 0.09], [0.015, 0.025, 0.04]))
    rows = []
    best = None
    for ci, (voxel, eps, pt) in enumerate(configs):
        ra = run_pipeline(pts_a, voxel, eps, pt)
        rb = run_pipeline(pts_b, voxel, eps, pt)
        n_match, shift_med, ext_rel = match_repeatability(ra["objects"], rb["objects"])
        row = {
            "config": ci, "voxel_m": voxel, "cluster_eps_m": eps, "plane_thresh_m": pt,
            "pts_raw": ra["pts_raw"], "pts_voxel": ra["pts_voxel"], "pts_after_sor": ra["pts_after_sor"],
            "n_planes": len(ra["planes"]), "plane_inliers": ra["plane_inliers"],
            "pts_rest": ra["pts_rest"], "n_clusters": ra["n_clusters"],
            "largest_cluster_pts": ra["objects"][0]["n_points"] if ra["objects"] else 0,
            "matched_objects": n_match,
            "center_shift_median_m": round(shift_med, 4) if shift_med is not None else None,
            "extent_rel_diff_median": round(ext_rel, 4) if ext_rel is not None else None,
        }
        rows.append(row)
        print("CFG", json.dumps(row), flush=True)
        if best is None or (n_match > best[0]) or (n_match == best[0] and (shift_med or 9) < best[1]):
            best = (n_match, shift_med if shift_med is not None else 9, ci)
            best_detail = {"cfg": row, "result": ra, "result_b": rb}

    with open(os.path.join(OUT, "sweep_results.csv"), "w", newline="", encoding="utf-8-sig") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)
    with open(os.path.join(OUT, "summary.json"), "w", encoding="utf-8") as f:
        json.dump({"windows": ["frames 90-119", "frames 0-29"], "z_range_m": [ZMIN, ZMAX],
                   "intrinsics": {"fx": FX, "fy": FY, "cx": CX, "cy": CY},
                   "coordinate_frame": "camera optical: x right, y down, z forward, meters",
                   "rows": rows,
                   "best_detail": best_detail}, f, indent=2, ensure_ascii=False)
    with open(os.path.join(OUT, "best_objects.json"), "w", encoding="utf-8") as f:
        json.dump(best_detail, f, indent=2, ensure_ascii=False)

    # evidence: top view with clusters (best config, window A)
    ra = best_detail["result"]
    cfg = best_detail["cfg"]
    # recompute colored labels for biggest 8 clusters for plotting
    pts = voxel_downsample(pts_a, cfg["voxel_m"])
    pts = pts[statistical_outlier(pts, 16, 1.0)]
    planes, remaining = ransac_planes(pts, cfg["plane_thresh_m"], max_planes=3)
    rest = pts[remaining]
    labels, n_cl = cluster_points(rest, cfg["cluster_eps_m"], 150)
    order = sorted(range(n_cl), key=lambda c: -(labels == c).sum())[:10]
    plt.figure(figsize=(8, 6))
    plt.scatter(pts[:, 0], pts[:, 2], s=0.3, c="lightgray", label="all points")
    for c in order:
        sub = rest[labels == c]
        plt.scatter(sub[:, 0], sub[:, 2], s=2, label=f"c{c} n={len(sub)}")
        ctr = sub.mean(axis=0)
        plt.annotate(f"({ctr[0]:.2f},{ctr[1]:.2f},{ctr[2]:.2f})", (ctr[0], ctr[2]), fontsize=6)
    plt.xlabel("X right (m)"); plt.ylabel("Z forward (m)")
    plt.title(f"D435 single-view clusters (top view), config {cfg['config']}")
    plt.legend(fontsize=6); plt.grid(alpha=0.3)
    plt.savefig(os.path.join(EVID, "d435_topview_clusters_with_centers.png"), dpi=150)
    plt.close()

    print("DONE 11_d435_objects in", round(time.time() - t0, 1), "s", flush=True)
    print("BEST", json.dumps(cfg), flush=True)


if __name__ == "__main__":
    main()
