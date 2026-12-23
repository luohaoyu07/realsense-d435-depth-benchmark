"""Probe D435 supported stream profiles, sensor options, and IR extrinsics."""
import json
import os

import pyrealsense2 as rs

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA = os.path.join(ROOT, "data")

ctx = rs.context()
dev = ctx.query_devices()[0]
info = {
    "name": dev.get_info(rs.camera_info.name),
    "serial": dev.get_info(rs.camera_info.serial_number),
    "firmware": dev.get_info(rs.camera_info.firmware_version),
    "usb": str(dev.get_info(rs.camera_info.usb_type_descriptor)),
}
sensors = []
for s in dev.sensors:
    sname = s.get_info(rs.camera_info.name)
    opts = []
    for o in s.get_supported_options():
        try:
            rng = s.get_option_range(o)
            d = {"option": str(o), "name": o.name if hasattr(o, "name") else str(o),
                 "min": rng.min, "max": rng.max, "step": rng.step, "default": rng.default,
                 "value": s.get_option(o)}
            try:
                d["desc"] = s.get_option_value_description(o, s.get_option(o))
            except Exception:
                d["desc"] = None
            opts.append(d)
        except Exception as e:
            opts.append({"option": str(o), "error": repr(e)})
    profiles = []
    for p in s.get_stream_profiles():
        try:
            if p.is_video_stream_profile():
                v = p.as_video_stream_profile()
                profiles.append({
                    "stream": str(p.stream_name()), "format": str(p.format()),
                    "w": v.width(), "h": v.height(), "fps": p.fps(),
                })
        except Exception:
            pass
    sensors.append({"sensor": sname, "options": opts, "profiles": profiles})

out = {"device": info, "sensors": sensors}
with open(os.path.join(DATA, "d435_probe.json"), "w", encoding="utf-8") as f:
    json.dump(out, f, indent=2, ensure_ascii=False)

print("DEVICE", json.dumps(info))
for s in sensors:
    print("SENSOR", s["sensor"])
    for o in s["options"]:
        if "error" not in o:
            print("  OPT", o["option"], o["name"], "range", o["min"], o["max"], o["step"],
                  "default", o["default"], "current", o["value"], "desc", o["desc"])
    seen = set()
    for p in s["profiles"]:
        key = (p["stream"], p["format"], p["w"], p["h"], p["fps"])
        if key not in seen:
            seen.add(key)
    # print depth/IR video profiles compactly
    print("  PROFILES_DEPTH_IR")
    for p in sorted(seen):
        if p[0] in ("Depth", "Infrared 1", "Infrared 2"):
            print("   ", p)
    print("  PROFILES_COLOR_COUNT", sum(1 for p in seen if p[0] == "Color"))
    for p in sorted(seen):
        if p[0] == "Color" and p[1] == "BGR8":
            print("   ", p)

# extrinsics between IR1 and IR2
pipe = rs.pipeline()
cfg = rs.config()
cfg.enable_stream(rs.stream.infrared, 1, 640, 480, rs.format.y8, 30)
cfg.enable_stream(rs.stream.infrared, 2, 640, 480, rs.format.y8, 30)
cfg.enable_stream(rs.stream.depth, 640, 480, rs.format.z16, 30)
prof = pipe.start(cfg)
p_ir1 = prof.get_stream(rs.stream.infrared, 1)
p_ir2 = prof.get_stream(rs.stream.infrared, 2)
p_dep = prof.get_stream(rs.stream.depth)
ex = {}
for name, a, b in (("ir1_to_ir2", p_ir1, p_ir2), ("ir1_to_depth", p_ir1, p_dep), ("depth_to_ir1", p_dep, p_ir1)):
    e = a.get_extrinsics_to(b)
    i1 = p_ir1.as_video_stream_profile().get_intrinsics()
    i2 = p_ir2.as_video_stream_profile().get_intrinsics()
    ix = a.as_video_stream_profile().get_intrinsics()
    ex[name] = {
        "translation_m": list(e.translation), "rotation": list(e.rotation),
        "src_intrinsics": {"fx": ix.fx, "fy": ix.fy, "ppx": ix.ppx, "ppy": ix.ppy,
                           "w": ix.width, "h": ix.height, "model": str(ix.model)},
    }
ex["ir2_intrinsics"] = {"fx": i2.fx, "fy": i2.fy, "ppx": i2.ppx, "ppy": i2.ppy,
                        "w": i2.width, "h": i2.height, "model": str(i2.model)}
ex["depth_intrinsics"] = {"fx": p_dep.as_video_stream_profile().get_intrinsics().fx,
                          "fy": p_dep.as_video_stream_profile().get_intrinsics().fy,
                          "ppx": p_dep.as_video_stream_profile().get_intrinsics().ppx,
                          "ppy": p_dep.as_video_stream_profile().get_intrinsics().ppy}
pipe.stop()
with open(os.path.join(DATA, "d435_extrinsics.json"), "w", encoding="utf-8") as f:
    json.dump(ex, f, indent=2, ensure_ascii=False)
print("EXTRINSICS", json.dumps(ex))
