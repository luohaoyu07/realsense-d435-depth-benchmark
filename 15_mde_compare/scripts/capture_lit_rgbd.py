"""Capture lit-room RGB-D for monocular-depth comparison: aligned depth (to color)
+ color, median over 10 frames; saves arrays + metadata for mde_compare.py."""
import json
import os

import cv2
import numpy as np
import pyrealsense2 as rs

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA = os.path.join(ROOT, "data")
os.makedirs(DATA, exist_ok=True)

W, H, FPS = 640, 480, 30
pipe = rs.pipeline()
c = rs.config()
c.enable_stream(rs.stream.depth, W, H, rs.format.z16, FPS)
c.enable_stream(rs.stream.color, W, H, rs.format.bgr8, FPS)
prof = pipe.start(c)
serial = prof.get_device().get_info(rs.camera_info.serial_number)
scale = prof.get_device().first_depth_sensor().get_depth_scale()
align = rs.align(rs.stream.color)
for _ in range(30):
    fs = align.process(pipe.wait_for_frames(10000))
    fs.get_depth_frame(); fs.get_color_frame()
depths, colors = [], []
for _ in range(10):
    fs = align.process(pipe.wait_for_frames(10000))
    d = fs.get_depth_frame(); col = fs.get_color_frame()
    depths.append(np.array(d.get_data(), copy=True))
    colors.append(np.array(col.get_data(), copy=True))
intr = d.get_profile().as_video_stream_profile().get_intrinsics()
pipe.stop()

depths = np.stack(depths).astype(np.float32) * scale
colors = np.stack(colors)
med_d = np.nanmedian(np.where(depths > 0, depths, np.nan), axis=0)
med_d = np.nan_to_num(med_d, nan=0.0).astype(np.float32)
med_c = np.median(colors, axis=0).astype(np.uint8)
np.save(os.path.join(DATA, "d435_aligned_depth_median.npy"), med_d)
cv2.imwrite(os.path.join(DATA, "color_median.png"), med_c)
meta = {"serial": serial, "frames": 10, "color_mean_bgr": round(float(colors.mean()), 2),
        "aligned_depth_valid_ratio": round(float((med_d > 0).mean()), 4),
        "intrinsics": {"fx": intr.fx, "fy": intr.fy, "ppx": intr.ppx, "ppy": intr.ppy, "w": W, "h": H},
        "depth_scale": scale}
with open(os.path.join(DATA, "capture_meta.json"), "w", encoding="utf-8") as f:
    json.dump(meta, f, indent=2)
print("CAPTURE_OK", json.dumps(meta), flush=True)
