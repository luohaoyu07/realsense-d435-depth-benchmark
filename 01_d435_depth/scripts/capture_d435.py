"""Capture a static-scene RGB-D sequence from the connected RealSense D435.
Writes raw depth uint16 frames, RGB frames, intrinsics, and per-frame stats.
"""
import json
import os
import sys
import time

import cv2
import numpy as np
import pyrealsense2 as rs

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA = os.path.join(ROOT, "data")
EVID = os.path.join(ROOT, "evidence")
os.makedirs(DATA, exist_ok=True)
os.makedirs(EVID, exist_ok=True)

N_FRAMES = int(sys.argv[1]) if len(sys.argv) > 1 else 120
W, H, FPS = 640, 480, 30

ctx = rs.context()
devices = ctx.query_devices()
if len(devices) == 0:
    raise RuntimeError("No RealSense device found")
dev = devices[0]
dev_info = {
    "name": dev.get_info(rs.camera_info.name),
    "serial": dev.get_info(rs.camera_info.serial_number),
    "firmware": dev.get_info(rs.camera_info.firmware_version),
    "usb_type": str(dev.get_info(rs.camera_info.usb_type_descriptor)),
}
print("DEVICE:", json.dumps(dev_info, ensure_ascii=False))

pipe = rs.pipeline()
cfg = rs.config()
cfg.enable_stream(rs.stream.depth, W, H, rs.format.z16, FPS)
cfg.enable_stream(rs.stream.color, W, H, rs.format.bgr8, FPS)
profile = pipe.start(cfg)

depth_sensor = profile.get_device().first_depth_sensor()
depth_scale = depth_sensor.get_depth_scale()
depth_intr = profile.get_stream(rs.stream.depth).as_video_stream_profile().get_intrinsics()
color_intr = profile.get_stream(rs.stream.color).as_video_stream_profile().get_intrinsics()
meta = {
    "device": dev_info,
    "depth_scale_m_per_unit": depth_scale,
    "depth_width": depth_intr.width,
    "depth_height": depth_intr.height,
    "depth_fx": depth_intr.fx,
    "depth_fy": depth_intr.fy,
    "depth_ppx": depth_intr.ppx,
    "depth_ppy": depth_intr.ppy,
    "depth_model": str(depth_intr.model),
    "depth_coeffs": list(depth_intr.coeffs),
    "color_width": color_intr.width,
    "color_height": color_intr.height,
    "color_fx": color_intr.fx,
    "color_fy": color_intr.fy,
    "color_ppx": color_intr.ppx,
    "color_ppy": color_intr.ppy,
    "color_model": str(color_intr.model),
    "color_coeffs": list(color_intr.coeffs),
    "frames_requested": N_FRAMES,
    "resolution": [W, H],
    "fps": FPS,
}
with open(os.path.join(DATA, "intrinsics.json"), "w", encoding="utf-8") as f:
    json.dump(meta, f, indent=2, ensure_ascii=False)

# warmup
for _ in range(30):
    pipe.wait_for_frames()

stats = []
t0 = time.time()
for i in range(N_FRAMES):
    frames = pipe.wait_for_frames()
    d = frames.get_depth_frame()
    c = frames.get_color_frame()
    if not d or not c:
        continue
    depth = np.asanyarray(d.get_data())
    color = np.asanyarray(c.get_data())
    np.save(os.path.join(DATA, f"depth_{i:04d}.npy"), depth)
    if i in (0, N_FRAMES // 2, N_FRAMES - 1):
        cv2.imwrite(os.path.join(DATA, f"color_{i:04d}.png"), color)
    valid = depth > 0
    dm = depth[valid].astype(np.float64) * depth_scale
    st = {
        "frame": i,
        "valid_ratio": float(valid.mean()),
        "min_m": float(dm.min()) if dm.size else None,
        "max_m": float(dm.max()) if dm.size else None,
        "mean_m": float(dm.mean()) if dm.size else None,
        "std_m": float(dm.std()) if dm.size else None,
        "p05_m": float(np.percentile(dm, 5)) if dm.size else None,
        "p95_m": float(np.percentile(dm, 95)) if dm.size else None,
    }
    stats.append(st)
    if i == 0:
        # evidence: RGB + colorized depth side by side
        colormap = cv2.applyColorMap(cv2.convertScaleAbs(depth, alpha=0.03), cv2.COLORMAP_JET)
        colormap[~valid] = 0
        cv2.imwrite(os.path.join(EVID, "D435_powered_on_RGB_depth_dual_stream.png"), np.hstack([color, colormap]))

pipe.stop()
elapsed = time.time() - t0
with open(os.path.join(DATA, "frame_stats.json"), "w", encoding="utf-8") as f:
    json.dump({"elapsed_s": elapsed, "stats": stats}, f, indent=2)
print(f"CAPTURED {len(stats)} frames in {elapsed:.2f}s, scale={depth_scale}")
print("FIRST:", json.dumps(stats[0], ensure_ascii=False))
print("LAST:", json.dumps(stats[-1], ensure_ascii=False))
