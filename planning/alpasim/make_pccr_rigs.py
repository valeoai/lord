"""Hydra configs that put PCCR's camera rigs on AlpaSim's nuPlan track (rendered by mtgs_rig_server.py).

    python make_pccr_rigs.py --pccr-root $PCCR_ROOT --out rigs/rig R1 R1-f R1-r R1-t R5 R9

Same output as make_alpasim_rigs.py (``pccr_<rig>.yaml``, every camera; ``pccr_<rig>_4cams.yaml``, what DrivoR reads).

From PCCR's calibration (<rig>/v1.0-mini/calibrated_sensor.json), unchanged: rotations, heights, relative mounts, field of
view, centred principal point, no distortion. PCCR renders 1280x720; here 1920x1080 with the focal x 1.5, the same angles,
because the DrivoR driver takes that size. Two frame changes bring PCCR's vehicle frame (origin at the vehicle's centre on
the ground) to nuPlan's rig frame (rear axle, 0.4385 m above the road): x + REAR_AXLE_TO_CENTER, z - RIG_HEIGHT. The scenes
and the driven vehicle stay nuPlan's.

AlpaSim can only override the cameras a scene has, nuPlan's 8 logical ids, so rigs with more cameras are refused, except R3
and R6, which lose the cameras of DROPPED: a fender camera looks the same way as the bumper or fender camera behind it, and
DrivoR reads neither. DrivoR reads F0, B0, L0, R0: those slots take the cameras closest in yaw to 0, 180, +55 and -55 deg, ties going to
the lens closest to nuPlan's. The other cameras fill the free slots, whose names mean nothing to the tokenizer.
"""

import argparse
import glob
import json
import math
import os

import yaml

SRC_W, W, H = 1280, 1920, 1080
FRAME_INTERVAL_US = 500_000
REAR_AXLE_TO_CENTER = 1.461  # m, nuPlan's Pacifica: (front 4.049 + rear 1.127) / 2 - rear 1.127
RIG_HEIGHT = 0.4385  # m, nuPlan's rig origin above the road
NUPLAN_HFOV = 63.7  # pinhole reading of f = 1545 px at 1920 wide
TARGETS = (("CAM_F0", 0.0), ("CAM_B0", 180.0), ("CAM_L0", 55.0), ("CAM_R0", -55.0))
DRIVOR_CAMERAS = tuple(slot for slot, _ in TARGETS)
DROPPED = {"R3": ("CAM_FENDER_FRONT_LEFT", "CAM_FENDER_FRONT_RIGHT"), "R6": ("CAM_FENDER_FRONT_RIGHT",)}


def rotation_matrix(q):
    w, x, y, z = q
    return [[1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
            [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
            [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)]]


def yaw_gap(a, b):
    return abs((a - b + 180.0) % 360.0 - 180.0)


def read_cameras(root, rig):
    path = sorted(glob.glob(os.path.join(root, rig, "v1.0-*")))[0]
    sensors = {s["token"]: s for s in json.load(open(os.path.join(path, "sensor.json")))}
    cameras = []
    for entry in json.load(open(os.path.join(path, "calibrated_sensor.json"))):
        sensor = sensors[entry["sensor_token"]]
        if sensor["modality"] != "camera":
            continue
        k = entry["camera_intrinsic"]
        if k[0][0] != k[1][1] or k[0][2] != SRC_W / 2 or k[1][2] != 360:
            raise ValueError(f"{rig} {sensor['channel']}: not a square centred pinhole: {k}")
        r = rotation_matrix(entry["rotation"])
        optical = [r[i][2] for i in range(3)]
        cam_x = [r[i][0] for i in range(3)]
        yaw = math.degrees(math.atan2(optical[1], optical[0]))
        # OpenCV axes: x points to the camera's right, i.e. along (sin yaw, -cos yaw) when level
        if cam_x[0] * math.sin(math.radians(yaw)) - cam_x[1] * math.cos(math.radians(yaw)) < 0.9:
            raise ValueError(f"{rig} {sensor['channel']}: camera axes are not OpenCV's")
        cameras.append({"channel": sensor["channel"], "q": entry["rotation"], "t": entry["translation"], "fx": k[0][0],
                        "yaw": yaw, "pitch": math.degrees(math.asin(optical[2])),
                        "hfov": 2 * math.degrees(math.atan(SRC_W / 2 / k[0][0]))})
    return cameras


def assign_slots(cameras):
    """{slot: camera}: DrivoR's four slots by yaw then lens, the rest on the free slots of their side."""
    free, slots = list(cameras), {}
    for slot, target in TARGETS:
        best = min(free, key=lambda c: (round(yaw_gap(c["yaw"], target), 1), abs(c["hfov"] - NUPLAN_HFOV)))
        slots[slot] = best
        free.remove(best)
    open_slots = ["CAM_L1", "CAM_L2", "CAM_R1", "CAM_R2"]
    for camera in sorted(free, key=lambda c: -abs(c["yaw"])):
        side = "CAM_L" if camera["yaw"] > 0 else "CAM_R"
        slot = next((s for s in open_slots if s.startswith(side)), open_slots[0])
        open_slots.remove(slot)
        slots[slot] = camera
    return slots


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--pccr-root", required=True, help="dir of <rig>/v1.0-*/calibrated_sensor.json")
    ap.add_argument("--out", required=True)
    ap.add_argument("rigs", nargs="+")
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)
    for rig in args.rigs:
        cameras = [c for c in read_cameras(args.pccr_root, rig) if c["channel"] not in DROPPED.get(rig, ())]
        if len(cameras) > 8:
            raise ValueError(f"{rig} has {len(cameras)} cameras, nuPlan's scenes have 8 logical ids")
        print(f"## {rig}")
        runtime_cams, extra = [], []
        for slot, c in assign_slots(cameras).items():
            w, x, y, z = c["q"]
            t = [c["t"][0] + REAR_AXLE_TO_CENTER, c["t"][1], c["t"][2] - RIG_HEIGHT]
            f = c["fx"] * W / SRC_W
            runtime_cams.append({"logical_id": slot, "frame_interval_us": FRAME_INTERVAL_US, "height": H, "width": W})
            extra.append({
                "logical_id": slot,
                "rig_to_camera": {"translation_m": [round(float(v), 6) for v in t],
                                  "rotation_xyzw": [round(float(v), 8) for v in (x, y, z, w)]},
                "intrinsics": {"model": "opencv_pinhole",
                               "opencv_pinhole": {"focal_length": [round(f, 4), round(f, 4)],
                                                  "principal_point": [W / 2, H / 2],
                                                  # the runtime requires every coefficient, even when zero
                                                  "radial": [0.0] * 6, "tangential": [0.0] * 2, "thin_prism": [0.0] * 4}},
                "resolution_hw": [H, W],
            })
            print(f"   {slot} <- {c['channel']:24s} x {t[0]:5.2f} y {t[1]:5.2f} height {c['t'][2]:4.2f} yaw {c['yaw']:7.1f} "
                  f"pitch {c['pitch']:5.1f} hfov {c['hfov']:5.1f}")
        for suffix, keep in (("", None), ("_4cams", DRIVOR_CAMERAS)):
            kept = [c for c in runtime_cams if keep is None or c["logical_id"] in keep]
            cfg = {"runtime": {"simulation_config": {"cameras": kept},
                               "extra_cameras": [c for c in extra if keep is None or c["logical_id"] in keep]}}
            with open(os.path.join(args.out, f"pccr_{rig}{suffix}.yaml"), "w") as fh:
                without = f", without {' and '.join(DROPPED[rig])}" if rig in DROPPED else ""
                fh.write(f"# @package _global_\n# PCCR {rig}{without} on AlpaSim's nuPlan track "
                         f"(planning/alpasim/make_pccr_rigs.py)\n")
                yaml.safe_dump(cfg, fh, sort_keys=False)


if __name__ == "__main__":
    main()
