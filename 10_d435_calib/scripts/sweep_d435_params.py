"""D435 dark-room parameter & noise sweep.
Groups: visual presets, resolution/fps, emitter/laser power, post-processing filter chains.
One config per process invocation (avoids repeated start/stop USB hangups):
    python sweep_d435_params.py <index>
    python sweep_d435_params.py combine
"""
import csv
import json
import os
import sys
import traceback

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

N_WARM, N_FRAMES = 30, 60

PRESET_NAMES = {0: "Custom", 1: "Default", 3: "HighAccuracy",
                4: "HighDensity", 5: "MediumDensity", 7: "EdgeEnhancement"}

CONFIGS = []


def add(group, name, **kw):
    c = {"group": group, "name": name, "w": 640, "h": 480, "fps": 30,
         "preset": 1, "emitter": 1, "laser": None, "filters": None}
    c.update(kw)
    CONFIGS.append(c)


for p in (1, 3, 4, 5, 7):
    add("preset", f"preset_{PRESET_NAMES[p]}", preset=p)
add("res_fps", "res_424x240_30", w=424, h=240)
add("res_fps", "res_640x360_30", w=640, h=360)
add("res_fps", "res_848x480_30", w=848, h=480)
add("res_fps", "res_1280x720_30", w=1280, h=720)
add("res_fps", "res_640x480_90", fps=90)
add("res_fps", "res_848x480_90", w=848, h=480, fps=90)
add("emitter", "emitter_off", emitter=0)
add("emitter", "emitter_auto", emitter=2)
add("emitter", "laser_power_30", laser=30)
add("emitter", "laser_power_360", laser=360)
add("filters", "decimation_2", filters=[("decimation", 2)])
add("filters", "spatial", filters=[("spatial", None)])
add("filters", "temporal", filters=[("temporal", None)])
add("filters", "hole_filling_0", filters=[("hole_filling", 0)])
add("filters", "hole_filling_1", filters=[("hole_filling", 1)])
add("filters", "spatial_temporal", filters=[("spatial", None), ("temporal", None)])
add("filters", "decim2_spatial_temporal", filters=[("decimation", 2), ("spatial", None), ("temporal", None)])


def make_filters(specs):
    out = []
    for kind, arg in specs:
        if kind == "decimation":
            f = rs.decimation_filter()
            f.set_option(rs.option.filter_magnitude, float(arg))
        elif kind == "spatial":
            f = rs.spatial_filter()
            f.set_option(rs.option.filter_magnitude, 2.0)
            f.set_option(rs.option.filter_smooth_alpha, 0.5)
            f.set_option(rs.option.filter_smooth_delta, 20.0)
        elif kind == "temporal":
            f = rs.temporal_filter()
            f.set_option(rs.option.filter_smooth_alpha, 0.4)
            f.set_option(rs.option.filter_smooth_delta, 20.0)
            f.set_option(rs.option.holes_fill, 0.0)
        elif kind == "hole_filling":
            f = rs.hole_filling_filter()
            f.set_option(rs.option.holes_fill, float(arg))
        else:
            raise ValueError(kind)
        out.append(f)
    return out


def run_config(cfg):
    pipe = rs.pipeline()
    c = rs.config()
    c.enable_stream(rs.stream.depth, cfg["w"], cfg["h"], rs.format.z16, cfg["fps"])
    profile = pipe.start(c)
    try:
        sensor = profile.get_device().first_depth_sensor()
        scale = sensor.get_depth_scale()
        sensor.set_option(rs.option.visual_preset, float(cfg["preset"]))
        if cfg["emitter"] is not None:
            sensor.set_option(rs.option.emitter_enabled, float(cfg["emitter"]))
        if cfg["laser"] is not None:
            sensor.set_option(rs.option.laser_power, float(cfg["laser"]))
        filters = make_filters(cfg["filters"]) if cfg["filters"] else []
        for _ in range(N_WARM):
            fs = pipe.wait_for_frames(10000)
            fs.get_depth_frame()
        arr = []
        for _ in range(N_FRAMES):
            fs = pipe.wait_for_frames(10000)
            df = fs.get_depth_frame()
            for f in filters:
                df = f.process(df)
            a = np.array(df.get_data(), copy=True)
            if a.dtype != np.uint16:
                a = a.astype(np.uint16)
            arr.append(a)
        arr = np.stack(arr).astype(np.float32)
        h, w = arr.shape[1], arr.shape[2]
        z = arr * scale
        valid = arr > 0
        vratio = float(valid.mean())
        cnt = valid.sum(axis=0)
        stable = cnt >= int(0.8 * N_FRAMES)
        n_stable = int(stable.sum())
        if n_stable >= 100:
            zz = np.where(valid, z, np.nan)[:, stable]
            sigma_px = np.nanstd(zz, axis=0)
            mean_px = np.nanmean(zz, axis=0)
            sigma_med = float(np.median(sigma_px))
            sigma_p90 = float(np.percentile(sigma_px, 90))
            bins = [0.0, 3.0, 5.0, 8.0, 100.0]
            bin_sigma = []
            for lo, hi in zip(bins[:-1], bins[1:]):
                m = (mean_px >= lo) & (mean_px < hi)
                bin_sigma.append(round(float(np.median(sigma_px[m])), 5) if m.sum() >= 30 else None)
        else:
            sigma_med = sigma_p90 = None
            bin_sigma = [None] * 4
        zm = np.where(valid, z, np.nan)
        med = np.nanmedian(zm, axis=0)
        med = np.nan_to_num(med, nan=0.0).astype(np.float32)
        vm = med > 0
        common = (zm[0] > 0) & vm
        rmse_single = float(np.sqrt(np.mean((zm[0][common] - med[common]) ** 2))) if common.any() else None
        dx = np.abs(np.diff(med, axis=1))
        vx = vm[:, 1:] & vm[:, :-1]
        grad = float(dx[vx].mean()) if vx.any() else None
        dm = med[vm]
        row = {
            "group": cfg["group"], "name": cfg["name"],
            "w": w, "h": h, "fps": cfg["fps"], "preset": PRESET_NAMES[cfg["preset"]],
            "emitter": cfg["emitter"], "laser": cfg["laser"],
            "filters": "+".join(k for k, _ in cfg["filters"]) if cfg["filters"] else "none",
            "valid_ratio": round(vratio, 5),
            "points_median": int(vm.sum()),
            "stable_px": n_stable,
            "temporal_sigma_med_m": round(sigma_med, 6) if sigma_med is not None else None,
            "temporal_sigma_p90_m": round(sigma_p90, 6) if sigma_p90 is not None else None,
            "sigma_lt3m_m": bin_sigma[0], "sigma_3to5m_m": bin_sigma[1],
            "sigma_5to8m_m": bin_sigma[2], "sigma_gt8m_m": bin_sigma[3],
            "single_vs_median_rmse_m": round(rmse_single, 6) if rmse_single is not None else None,
            "mean_abs_grad_m": round(grad, 6) if grad is not None else None,
            "p05_m": round(float(np.percentile(dm, 5)), 4) if dm.size else None,
            "p50_m": round(float(np.median(dm)), 4) if dm.size else None,
            "p95_m": round(float(np.percentile(dm, 95)), 4) if dm.size else None,
        }
        return row, med
    finally:
        pipe.stop()


def combine():
    rows = []
    for i, cfg in enumerate(CONFIGS):
        fp = os.path.join(DATA, f"result_{i:02d}.json")
        if os.path.exists(fp):
            rows.append(json.load(open(fp, encoding="utf-8")))
        else:
            rows.append({"group": cfg["group"], "name": cfg["name"], "error": "missing"})
    with open(os.path.join(OUT, "sweep_results.csv"), "w", newline="", encoding="utf-8-sig") as f:
        keys = []
        for r in rows:
            for k in r:
                if k not in keys:
                    keys.append(k)
        w = csv.DictWriter(f, fieldnames=keys)
        w.writeheader()
        w.writerows(rows)
    with open(os.path.join(OUT, "summary.json"), "w", encoding="utf-8") as f:
        json.dump({"frames_per_config": N_FRAMES, "warmup": N_WARM, "rows": rows},
                  f, indent=2, ensure_ascii=False)
    ok = [r for r in rows if r.get("temporal_sigma_med_m") is not None]
    if ok:
        plt.figure(figsize=(12, 4.5))
        plt.bar(range(len(ok)), [r["temporal_sigma_med_m"] * 1000 for r in ok])
        plt.xticks(range(len(ok)), [r["name"] for r in ok], rotation=75, ha="right", fontsize=7)
        plt.ylabel("median per-pixel temporal sigma (mm)")
        plt.title("D435 dark-room noise across presets / resolution / emitter / filters")
        plt.grid(alpha=0.3)
        plt.tight_layout()
        plt.savefig(os.path.join(EVID, "d435_temporal_noise_across_configs.png"), dpi=150)
        plt.close()
    print("DONE 10_d435_calib", len(ok), "/", len(rows), flush=True)


if __name__ == "__main__":
    if len(sys.argv) > 1 and sys.argv[1] == "combine":
        combine()
    elif len(sys.argv) > 1:
        idx = int(sys.argv[1])
        cfg = CONFIGS[idx]
        try:
            row, med = run_config(cfg)
            np.save(os.path.join(DATA, f"med_{idx:02d}_{cfg['name']}.npy"), med.astype(np.float32))
        except Exception as e:
            traceback.print_exc()
            row = {"group": cfg["group"], "name": cfg["name"], "error": repr(e)}
        with open(os.path.join(DATA, f"result_{idx:02d}.json"), "w", encoding="utf-8") as f:
            json.dump(row, f, ensure_ascii=False)
        print("CFG", json.dumps(row), flush=True)
    else:
        print("usage: sweep_d435_params.py <index>|combine; configs:")
        for i, c in enumerate(CONFIGS):
            print(i, c["group"], c["name"])
