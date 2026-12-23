"""D435 long-run stability / thermal drift probe (dark room, 640x480@30, Default preset).
Every sample: grab 30 frames, compute median depth over a fixed valid ROI, valid ratio,
temporal sigma. Rows are appended to CSV immediately so partial data survives interruption.
Usage: python drift_d435.py [duration_s] [interval_s]
"""
import csv
import json
import os
import sys
import time

import cv2
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pyrealsense2 as rs

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUT = os.path.join(ROOT, "outputs")
EVID = os.path.join(ROOT, "evidence")
DATA = os.path.join(ROOT, "data")
for d in (OUT, EVID, DATA):
    os.makedirs(d, exist_ok=True)

DURATION = int(sys.argv[1]) if len(sys.argv) > 1 else 1800
INTERVAL = int(sys.argv[2]) if len(sys.argv) > 2 else 30
W, H, FPS = 640, 480, 30
N_SAMP_FRAMES = 30

pipe = rs.pipeline()
c = rs.config()
c.enable_stream(rs.stream.depth, W, H, rs.format.z16, FPS)
prof = pipe.start(c)
sensor = prof.get_device().first_depth_sensor()
sensor.set_option(rs.option.visual_preset, 1.0)
sensor.set_option(rs.option.emitter_enabled, 1.0)
scale = sensor.get_depth_scale()
serial = prof.get_device().get_info(rs.camera_info.serial_number)

for _ in range(30):
    fs = pipe.wait_for_frames(10000)
    fs.get_depth_frame()

csv_path = os.path.join(OUT, "drift_series.csv")
f = open(csv_path, "w", newline="", encoding="utf-8-sig")
writer = None
t0 = time.time()
roi_mask = None
rows = []
shot_idx = 0
try:
    while True:
        elapsed = time.time() - t0
        if elapsed > DURATION:
            break
        arr = []
        for _ in range(N_SAMP_FRAMES):
            fs = pipe.wait_for_frames(10000)
            df = fs.get_depth_frame()
            arr.append(np.array(df.get_data(), copy=True))
        arr = np.stack(arr).astype(np.float32) * scale
        valid = arr > 0
        vratio = float(valid.mean())
        med = np.nanmedian(np.where(valid, arr, np.nan), axis=0)
        med = np.nan_to_num(med, nan=0.0)
        if roi_mask is None:
            # fixed ROI: pixels valid in this first sample and within 2.5-8 m (scene body)
            roi_mask = (med > 2.5) & (med < 8.0)
        roi_vals = med[roi_mask]
        z_roi_med = float(np.median(roi_vals)) if roi_vals.size else None
        z_all_p50 = float(np.median(med[med > 0])) if (med > 0).any() else None
        # temporal sigma on ROI pixels valid in >=80% frames
        cnt = valid.sum(axis=0)
        st = (cnt >= int(0.8 * N_SAMP_FRAMES)) & roi_mask
        if st.sum() >= 100:
            zz = np.where(valid, arr, np.nan)[:, st]
            sig = float(np.median(np.nanstd(zz, axis=0)))
        else:
            sig = None
        row = {"elapsed_s": round(elapsed, 1), "valid_ratio": round(vratio, 5),
               "roi_px": int(roi_mask.sum()),
               "roi_median_depth_m": round(z_roi_med, 5) if z_roi_med else None,
               "all_p50_m": round(z_all_p50, 5) if z_all_p50 else None,
               "temporal_sigma_m": round(sig, 5) if sig is not None else None}
        rows.append(row)
        if writer is None:
            writer = csv.DictWriter(f, fieldnames=list(row.keys()))
            writer.writeheader()
        writer.writerow(row)
        f.flush()
        if shot_idx in (0, len(rows) // 2):
            cv2.imwrite(os.path.join(DATA, f"drift_median_{shot_idx:02d}.png"),
                        cv2.applyColorMap(cv2.convertScaleAbs(med, alpha=0.03), cv2.COLORMAP_JET))
        shot_idx += 1
        print("DRIFT", json.dumps(row), flush=True)
        nxt = t0 + len(rows) * INTERVAL
        sleep_s = nxt - time.time()
        if sleep_s > 0:
            time.sleep(sleep_s)
finally:
    f.close()
    pipe.stop()

# summary + evidence
base = rows[0]["roi_median_depth_m"] if rows and rows[0]["roi_median_depth_m"] else None
summary = {"serial": serial, "duration_target_s": DURATION, "interval_s": INTERVAL,
           "samples": len(rows), "rows": rows}
if base is not None:
    summary["roi_median_first_m"] = base
    summary["roi_median_last_m"] = rows[-1]["roi_median_depth_m"]
    summary["roi_median_total_drift_m"] = round(rows[-1]["roi_median_depth_m"] - base, 5)
    summary["roi_median_abs_drift_max_m"] = round(max(abs(r["roi_median_depth_m"] - base) for r in rows), 5)
    summary["valid_ratio_first_last"] = [rows[0]["valid_ratio"], rows[-1]["valid_ratio"]]
    sigs = [r["temporal_sigma_m"] for r in rows if r["temporal_sigma_m"] is not None]
    if sigs:
        summary["temporal_sigma_first_last"] = [sigs[0], sigs[-1]]
with open(os.path.join(OUT, "drift_summary.json"), "w", encoding="utf-8") as fh:
    json.dump(summary, fh, indent=2, ensure_ascii=False)

if len(rows) > 2:
    t = np.array([r["elapsed_s"] for r in rows]) / 60.0
    fig, ax = plt.subplots(3, 1, figsize=(8, 8), sharex=True)
    ax[0].plot(t, [(r["roi_median_depth_m"] - base) * 1000 for r in rows], marker="o", ms=2)
    ax[0].set_ylabel("median depth drift (mm)")
    ax[0].set_title(f"D435 drift over {rows[-1]['elapsed_s']/60:.1f} min (serial {serial})")
    ax[0].grid(alpha=0.3)
    ax[1].plot(t, [r["valid_ratio"] for r in rows], marker="o", ms=2, color="tab:green")
    ax[1].set_ylabel("valid ratio"); ax[1].grid(alpha=0.3)
    ax[2].plot(t, [r["temporal_sigma_m"] for r in rows], marker="o", ms=2, color="tab:red")
    ax[2].set_ylabel("temporal sigma (m)"); ax[2].set_xlabel("elapsed (min)"); ax[2].grid(alpha=0.3)
    plt.tight_layout()
    plt.savefig(os.path.join(EVID, "d435_depth_drift_over_time.png"), dpi=140)
    plt.close()
print("DRIFT_DONE", json.dumps({k: v for k, v in summary.items() if k != "rows"}), flush=True)
