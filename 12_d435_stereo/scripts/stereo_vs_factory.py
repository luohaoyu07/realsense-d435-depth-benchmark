"""D435 self-computed stereo (IR1/IR2 SGBM) vs factory depth, dark room.

Captures paired IR1/IR2 + factory depth frames with emitter on and emitter off,
runs an SGBM parameter sweep, and reports error / coverage / temporal stability
against the factory depth in the same pixel coordinates (extrinsics IR1->depth are
identity, baseline 0.049946 m, fx=fy=387.3678).
"""
import csv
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
N_WARM, N_FRAMES = 30, 20
FX = FY = 387.3678
PPX, PPY = 317.5493, 236.3616
BASELINE = 0.0499461


def capture(emitter):
    pipe = rs.pipeline()
    c = rs.config()
    c.enable_stream(rs.stream.depth, W, H, rs.format.z16, FPS)
    c.enable_stream(rs.stream.infrared, 1, W, H, rs.format.y8, FPS)
    c.enable_stream(rs.stream.infrared, 2, W, H, rs.format.y8, FPS)
    prof = pipe.start(c)
    try:
        sensor = prof.get_device().first_depth_sensor()
        sensor.set_option(rs.option.visual_preset, 1.0)
        sensor.set_option(rs.option.emitter_enabled, float(emitter))
        scale = sensor.get_depth_scale()
        for _ in range(N_WARM):
            fs = pipe.wait_for_frames(10000)
            fs.get_depth_frame(); fs.get_infrared_frame(1); fs.get_infrared_frame(2)
        ir1s, ir2s, deps = [], [], []
        for _ in range(N_FRAMES):
            fs = pipe.wait_for_frames(10000)
            d = fs.get_depth_frame(); a = fs.get_infrared_frame(1); b = fs.get_infrared_frame(2)
            ir1s.append(np.array(a.get_data(), copy=True))
            ir2s.append(np.array(b.get_data(), copy=True))
            deps.append(np.array(d.get_data(), copy=True))
        return np.stack(ir1s), np.stack(ir2s), np.stack(deps).astype(np.float32) * scale
    finally:
        pipe.stop()


def make_sgbm(nd, bs):
    return cv2.StereoSGBM_create(
        minDisparity=0, numDisparities=nd, blockSize=bs,
        P1=8 * 3 * bs * bs, P2=32 * 3 * bs * bs, disp12MaxDiff=1,
        uniquenessRatio=10, speckleWindowSize=100, speckleRange=2,
        mode=cv2.STEREO_SGBM_MODE_SGBM_3WAY)


def eval_stereo(ir1s, ir2s, deps, nd, bs):
    sgbm = make_sgbm(nd, bs)
    abs_err, rmse, bias, within1, within5cm = [], [], [], [], []
    est_cov, est_ratio_vs_fac = [], []
    est_maps = []
    fac_vis, est_vis = [], []
    for i in range(len(ir1s)):
        disp = sgbm.compute(ir1s[i], ir2s[i]).astype(np.float32) / 16.0
        ok = disp > 0.5
        z = np.zeros_like(disp)
        z[ok] = FX * BASELINE / disp[ok]
        z[(z < 0.2) | (z > 15.0)] = 0.0
        est_maps.append(z)
        fac = deps[i]
        vf = (fac > 0.2) & (fac < 10.0)
        ve = z > 0
        est_cov.append(float(ve.mean()))
        common = vf & ve
        est_ratio_vs_fac.append(float(common.sum()) / max(int(vf.sum()), 1))
        if common.sum() > 500:
            e = z[common] - fac[common]
            abs_err.append(float(np.median(np.abs(e))))
            rmse.append(float(np.sqrt(np.mean(e ** 2))))
            bias.append(float(np.median(e)))
            rel = np.abs(e) / fac[common]
            within1.append(float((rel < 0.01).mean()))
            within5cm.append(float((np.abs(e) < 0.05).mean()))
        if i in (0, 10, 19):
            fac_vis.append((fac, z, ok, i))
    est_vis.append(np.stack(est_maps))
    est_stack = np.stack(est_maps)
    fac_stack = deps
    # temporal sigma on pixels valid in >=80% frames for both
    def tsigma(stack):
        v = stack > 0
        st = v.sum(axis=0) >= int(0.8 * len(stack))
        if st.sum() < 100:
            return None
        zz = np.where(v, stack, np.nan)[:, st]
        return float(np.median(np.nanstd(zz, axis=0)))
    row = {
        "num_disparities": nd, "block_size": bs,
        "est_coverage": round(float(np.mean(est_cov)), 4),
        "coverage_given_factory_valid": round(float(np.mean(est_ratio_vs_fac)), 4),
        "median_abs_err_m": round(float(np.median(abs_err)), 5) if abs_err else None,
        "rmse_m": round(float(np.mean(rmse)), 5) if rmse else None,
        "bias_median_m": round(float(np.median(bias)), 5) if bias else None,
        "within_1pct_frac": round(float(np.mean(within1)), 4) if within1 else None,
        "within_5cm_frac": round(float(np.mean(within5cm)), 4) if within5cm else None,
        "est_temporal_sigma_m": round(tsigma(est_stack) or 0, 5) if tsigma(est_stack) else None,
        "factory_temporal_sigma_m": round(tsigma(fac_stack) or 0, 5) if tsigma(fac_stack) else None,
        "frames": int(len(ir1s)),
    }
    return row, est_stack, fac_vis


def main():
    t0 = time.time()
    res = {}
    for tag, em in (("on", 1), ("off", 0)):
        print("CAPTURE emitter", tag, flush=True)
        ir1s, ir2s, deps = capture(em)
        np.save(os.path.join(DATA, f"ir1_{tag}.npy"), ir1s[:4])
        np.save(os.path.join(DATA, f"ir2_{tag}.npy"), ir2s[:4])
        np.save(os.path.join(DATA, f"depth_{tag}.npy"), deps[:4])
        res[tag] = (ir1s, ir2s, deps)
        print("CAPTURED", tag, ir1s.shape, deps.shape, flush=True)

    configs = [(64, 5), (64, 9), (96, 7), (96, 11), (128, 7), (128, 11), (160, 7)]
    rows = []
    best = None
    vis = {}
    for em_tag in ("on", "off"):
        ir1s, ir2s, deps = res[em_tag]
        for nd, bs in configs:
            row, est_stack, fac_vis = eval_stereo(ir1s, ir2s, deps, nd, bs)
            row["emitter"] = em_tag
            rows.append(row)
            print("CFG", json.dumps(row), flush=True)
            if em_tag == "on" and row["rmse_m"] is not None:
                if best is None or row["rmse_m"] < best[0]:
                    best = (row["rmse_m"], row, est_stack, fac_vis)
        if em_tag == "on":
            vis["ir"] = (ir1s[0], ir2s[0], deps[0])
            vis["fac0"] = deps[0]

    with open(os.path.join(OUT, "stereo_sweep_results.csv"), "w", newline="", encoding="utf-8-sig") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)
    if best is not None:
        brow = best[1]
        with open(os.path.join(OUT, "summary.json"), "w", encoding="utf-8") as f:
            json.dump({"baseline_m": BASELINE, "fx_fy": FX, "emitter_on_rows": [r for r in rows if r["emitter"] == "on"],
                       "emitter_off_rows": [r for r in rows if r["emitter"] == "off"],
                       "best_emitter_on": brow}, f, indent=2, ensure_ascii=False)
        # evidence images
        ir1, ir2, fac = vis["ir"]
        est = best[2][0]
        fig, ax = plt.subplots(2, 2, figsize=(11, 7))
        ax[0, 0].imshow(ir1, cmap="gray"); ax[0, 0].set_title("IR1 (left)")
        ax[0, 1].imshow(ir2, cmap="gray"); ax[0, 1].set_title("IR2 (right)")
        fm = np.where((fac > 0.2) & (fac < 10), fac, np.nan)
        im = ax[1, 0].imshow(fm, cmap="turbo", vmin=2, vmax=10); ax[1, 0].set_title("factory depth (m)")
        plt.colorbar(im, ax=ax[1, 0], fraction=0.03)
        em = np.where(est > 0.2, est, np.nan)
        im2 = ax[1, 1].imshow(em, cmap="turbo", vmin=2, vmax=10)
        ax[1, 1].set_title(f"SGBM nd={brow['num_disparities']} bs={brow['block_size']} (m)")
        plt.colorbar(im2, ax=ax[1, 1], fraction=0.03)
        for a in ax.ravel():
            a.axis("off")
        plt.tight_layout()
        plt.savefig(os.path.join(EVID, "d435_stereo_sgbm_vs_factory_depth.png"), dpi=130)
        plt.close()
        on = [r for r in rows if r["emitter"] == "on"]
        plt.figure(figsize=(10, 4))
        plt.bar(range(len(on)), [r["rmse_m"] for r in on])
        plt.xticks(range(len(on)), [f"nd{r['num_disparities']} bs{r['block_size']}" for r in on], rotation=45, fontsize=7)
        plt.ylabel("RMSE vs factory depth (m)")
        plt.title("SGBM self-stereo vs factory depth, emitter on (dark room)")
        plt.grid(alpha=0.3); plt.tight_layout()
        plt.savefig(os.path.join(EVID, "d435_stereo_rmse_across_sgbm_configs.png"), dpi=130)
        plt.close()
        with open(os.path.join(EVID, "d435_stereo_error_summary.txt"), "w", encoding="utf-8") as f:
            for r in rows:
                f.write(json.dumps(r) + "\n")
    print("DONE 12_d435_stereo in", round(time.time() - t0, 1), "s", flush=True)


if __name__ == "__main__":
    main()
