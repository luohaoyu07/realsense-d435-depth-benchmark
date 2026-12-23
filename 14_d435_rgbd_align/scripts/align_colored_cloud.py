"""D435 RGB-D alignment + colored point cloud (requires light on for meaningful RGB).

rs.align(depth -> color) so depth shares color pixel grid; backprojects colored
points, exports PLY, and validates alignment by distance from strong depth edges
to nearest Canny color edge (pixels), plus an overlay evidence image.
"""
import json
import os
import time

import cv2
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pyrealsense2 as rs

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA = os.path.join(ROOT, "data")
OUT = os.path.join(ROOT, "outputs")
EVID = os.path.join(ROOT, "evidence")
for d in (DATA, OUT, EVID):
    os.makedirs(d, exist_ok=True)

W, H, FPS = 640, 480, 30
N_WARM, N_FRAMES = 30, 30
ZMIN, ZMAX = 0.2, 8.0

pipe = rs.pipeline()
c = rs.config()
c.enable_stream(rs.stream.depth, W, H, rs.format.z16, FPS)
c.enable_stream(rs.stream.color, W, H, rs.format.bgr8, FPS)
prof = pipe.start(c)
sensor = prof.get_device().first_depth_sensor()
serial = prof.get_device().get_info(rs.camera_info.serial_number)
scale = sensor.get_depth_scale()
align = rs.align(rs.stream.color)

for _ in range(N_WARM):
    fs = align.process(pipe.wait_for_frames(10000))
    fs.get_depth_frame(); fs.get_color_frame()

depths, colors = [], []
for _ in range(N_FRAMES):
    fs = align.process(pipe.wait_for_frames(10000))
    d = fs.get_depth_frame(); col = fs.get_color_frame()
    depths.append(np.array(d.get_data(), copy=True))
    colors.append(np.array(col.get_data(), copy=True))
    if len(depths) == 1:
        dintr = d.get_profile().as_video_stream_profile().get_intrinsics()
        cintr = prof.get_stream(rs.stream.color).as_video_stream_profile().get_intrinsics()
pipe.stop()

depths = np.stack(depths).astype(np.float32) * scale
colors = np.stack(colors)
color_mean = float(colors.mean())
color_p50 = float(np.median(colors))
valid_ratio = float((depths > 0).mean())
med = np.nanmedian(np.where(depths > 0, depths, np.nan), axis=0)
med = np.nan_to_num(med, nan=0.0)
vm = (med > ZMIN) & (med < ZMAX)
color_med = np.median(colors, axis=0).astype(np.uint8)

meta = {
    "device": {"serial": serial},
    "aligned_depth_intrinsics": {"fx": dintr.fx, "fy": dintr.fy, "ppx": dintr.ppx, "ppy": dintr.ppy,
                                 "w": dintr.width, "h": dintr.height},
    "color_intrinsics_raw": {"fx": cintr.fx, "fy": cintr.fy, "ppx": cintr.ppx, "ppy": cintr.ppy,
                             "w": cintr.width, "h": cintr.height},
    "frames": N_FRAMES, "depth_scale": scale,
    "color_mean_bgr": round(color_mean, 2), "color_median_bgr": round(color_p50, 2),
    "aligned_valid_ratio": round(valid_ratio, 5),
    "points_within_0.2_8m": int(vm.sum()),
}

fx, fy, ppx, ppy = dintr.fx, dintr.fy, dintr.ppx, dintr.ppy
v, u = np.nonzero(vm)
z = med[v, u]
x = (u - ppx) * z / fx
y = (v - ppy) * z / fy
rgb = color_med[v, u][:, ::-1]  # BGR -> RGB
pts = np.column_stack([x, y, z])

# PLY (binary little endian)
ply_path = os.path.join(OUT, "d435_aligned_colored_cloud.ply")
with open(ply_path, "wb") as f:
    f.write(b"ply\nformat binary_little_endian 1.0\n")
    f.write(f"element vertex {len(pts)}\n".encode())
    f.write(b"property float x\nproperty float y\nproperty float z\n")
    f.write(b"property uchar red\nproperty uchar green\nproperty uchar blue\nend_header\n")
    vdt = np.dtype([("x", "<f4"), ("y", "<f4"), ("z", "<f4"), ("r", "u1"), ("g", "u1"), ("b", "u1")])
    arr = np.zeros(len(pts), dtype=vdt)
    arr["x"], arr["y"], arr["z"] = pts[:, 0], pts[:, 1], pts[:, 2]
    arr["r"], arr["g"], arr["b"] = rgb[:, 0], rgb[:, 1], rgb[:, 2]
    f.write(arr.tobytes())

# alignment validation: strong depth edges -> nearest Canny color edge
gx = np.abs(cv2.Sobel(med, cv2.CV_32F, 1, 0, ksize=3))
gy = np.abs(cv2.Sobel(med, cv2.CV_32F, 0, 1, ksize=3))
grad = np.sqrt(gx ** 2 + gy ** 2)
edge_thr = 0.5  # m per pixel: strong depth discontinuity only (0.05 picks up far-range noise)
depth_edges = (grad > edge_thr) & vm
gray = cv2.cvtColor(color_med, cv2.COLOR_BGR2GRAY)
canny = cv2.Canny(gray, 40, 120)
canny_inv = (canny == 0).astype(np.uint8)
dist = cv2.distanceTransform(canny_inv, cv2.DIST_L2, 5)
de_vals = dist[depth_edges]
align_stats = {"edge_threshold_m_per_px": edge_thr,
               "depth_edge_pixels": int(de_vals.size),
               "canny_edge_pixels": int((canny > 0).sum())}
if de_vals.size:
    align_stats.update({
        "median_px_to_nearest_color_edge": round(float(np.median(de_vals)), 3),
        "p75_px_to_nearest_color_edge": round(float(np.percentile(de_vals, 75)), 3),
        "frac_within_2px": round(float((de_vals <= 2.0).mean()), 4),
        "frac_within_5px": round(float((de_vals <= 5.0).mean()), 4),
    })
    # control: distance from random pixels to nearest color edge
    rng = np.random.default_rng(0)
    rv = dist.ravel()[rng.choice(dist.size, size=min(5000, dist.size), replace=False)]
    align_stats["control_random_px_median"] = round(float(np.median(rv)), 3)
meta["alignment"] = align_stats
with open(os.path.join(OUT, "summary.json"), "w", encoding="utf-8") as f:
    json.dump(meta, f, indent=2, ensure_ascii=False)

# evidence 1: depth discontinuity overlay on RGB
over = color_med.copy()
over[depth_edges] = (0, 0, 255)
cv2.imwrite(os.path.join(EVID, "d435_depth_edges_overlaid_on_rgb.png"), over)

# evidence 2: colored point cloud render (two views)
sub = np.arange(len(pts))[::max(1, len(pts) // 40000)]
fig = plt.figure(figsize=(12, 5))
ax1 = fig.add_subplot(1, 2, 1, projection="3d")
ax1.scatter(pts[sub, 0], pts[sub, 2], -pts[sub, 1], c=rgb[sub] / 255.0, s=0.3)
ax1.set_xlabel("X"); ax1.set_ylabel("Z"); ax1.set_zlabel("-Y")
ax1.set_title("aligned colored cloud (3D)")
ax2 = fig.add_subplot(1, 2, 2)
ax2.scatter(pts[sub, 0], pts[sub, 2], c=rgb[sub] / 255.0, s=0.3)
ax2.set_xlabel("X"); ax2.set_ylabel("Z"); ax2.set_title("aligned colored cloud (top)")
plt.tight_layout()
plt.savefig(os.path.join(EVID, "d435_aligned_colored_cloud_render.png"), dpi=140)
plt.close()
print("ALIGN_DONE", json.dumps(meta, ensure_ascii=False), flush=True)
