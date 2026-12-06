"""Hydra configs that put another dataset's camera rig on AlpaSim's nuPlan track (rendered by mtgs_rig_server.py).

    python make_alpasim_rigs.py --hugsim-rigs $HUGSIM_ROOT/configs/rigs \
        --nuplan-assets '$ALPASIM_NUPLAN_ROOT/navtest/assets/*/video_scene_dict.pkl' --out rigs/rig

The rigs are each dataset's own cameras, given as rig files in HUGSIM's format (``<dataset>_own_camera.yaml``: the cameras
as the dataset's reconstructions recorded them):

  nuscenes  6 cameras, 65 deg (back 90 deg)          -> F0, L0, R0, L1, R1, B0
  pandaset  6 cameras: 52 deg front, 92 deg sides     -> F0, L0, R0, L1, R1, B0
  kitti360  104 deg stereo pair + 126 deg side cams   -> F0, R2 (stereo twin, 0.6 m right), L0, R0; no back
  waymo     3 front cameras at 0 / +-45 deg, 50 deg   -> F0, L0, R0; no back camera

Each camera keeps its pose relative to the rig's front camera; the front camera sits where nuPlan's CAM_F0 is
(median over the reconstructions), so the rig stays at the height the MTGS scenes were reconstructed from and only
the layout and the lenses change. AlpaSim can only override the cameras a scene already has, hence the nuPlan
logical ids; DrivoR reads F0, B0, L0, R0, so the closest cameras take those ids. Every camera is an
ideal pinhole at 1920x1080 (MTGS renders a scene's cameras at one resolution; nuPlan's own), with the source
camera's horizontal FOV and square pixels.

Output: one ``# @package _global_`` file per rig, for the wizard as ``hydra.searchpath=[file://<out>/..] +rig=<name>``:
``runtime.simulation_config.cameras`` (the cameras rendered and sent to the driver) and ``runtime.extra_cameras``
(their calibration, which the runtime gives the driver and the renderer renders).
"""

import argparse
import glob
import os
import pickle

import numpy as np
import yaml
from scipy.spatial.transform import Rotation

W, H = 1920, 1080
FRAME_INTERVAL_US = 500_000
DRIVOR_CAMERAS = ("CAM_F0", "CAM_B0", "CAM_L0", "CAM_R0")

SLOTS = {
    "nuscenes": {"CAM_FRONT": "CAM_F0", "CAM_FRONT_LEFT": "CAM_L0", "CAM_FRONT_RIGHT": "CAM_R0",
                 "CAM_BACK_LEFT": "CAM_L1", "CAM_BACK_RIGHT": "CAM_R1", "CAM_BACK": "CAM_B0"},
    "pandaset": {"CAM_FRONT": "CAM_F0", "CAM_FRONT_LEFT": "CAM_L0", "CAM_FRONT_RIGHT": "CAM_R0",
                 "CAM_LEFT": "CAM_L1", "CAM_RIGHT": "CAM_R1", "CAM_BACK": "CAM_B0"},
    # the side cameras (+-90 deg) are the ones nearest DrivoR's l0 / r0; the HUGSIM placeholder back camera is dropped
    "kitti360": {"CAM_FRONT": "CAM_F0", "CAM_FRONT_STEREO": "CAM_R2", "CAM_FRONT_LEFT": "CAM_L0",
                 "CAM_FRONT_RIGHT": "CAM_R0"},
    "waymo": {"CAM_FRONT": "CAM_F0", "CAM_FRONT_LEFT": "CAM_L0", "CAM_FRONT_RIGHT": "CAM_R0"},
}


def hugsim_pose(cam):
    e = cam["extrinsics"]
    m = np.eye(4)
    m[:3, :3] = Rotation.from_euler("XYZ", e["v2c_rot"], degrees=True).as_matrix()
    m[:3, 3] = e["v2c_trans"]
    return m


def nuplan_front(pattern, limit=50):
    """Median CAM_F0 camera -> rig (nuPlan ego) pose of the MTGS reconstructions."""
    rots, trans = [], []
    for path in sorted(glob.glob(pattern))[:limit]:
        d = pickle.load(open(path, "rb"))
        v = d if "frame_infos" in d else next(iter(d.values()))
        cam = v["frame_infos"][0]["cams"]["CAM_F0"]
        q = cam["sensor2ego_rotation"]
        w, x, y, z = (q.elements if hasattr(q, "elements") else np.asarray(q, dtype=np.float64))
        rots.append([x, y, z, w])
        trans.append(np.asarray(cam["sensor2ego_translation"], dtype=np.float64))
    if not rots:
        raise FileNotFoundError(pattern)
    m = np.eye(4)
    m[:3, :3] = Rotation.from_quat(rots).mean().as_matrix()
    m[:3, 3] = np.median(trans, axis=0)
    return m, len(rots)


def describe(m):
    z = m[:3, 2]  # optical axis in the rig
    return (f"x {m[0, 3]:6.2f} y {m[1, 3]:6.2f} z {m[2, 3]:5.2f}  yaw {np.degrees(np.arctan2(z[1], z[0])):7.1f}"
            f"  pitch {np.degrees(np.arcsin(z[2])):5.1f}")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--hugsim-rigs", required=True, help="dir of <dataset>_own_camera.yaml rig files")
    ap.add_argument("--nuplan-assets", required=True, help="glob of the MTGS scenes' video_scene_dict.pkl")
    ap.add_argument("--out", required=True)
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)

    f0, n = nuplan_front(args.nuplan_assets)
    print(f"nuPlan CAM_F0 (median of {n} reconstructions): {describe(f0)}")
    for ds, slots in SLOTS.items():
        cams = yaml.safe_load(open(os.path.join(args.hugsim_rigs, f"{ds}_own_camera.yaml")))["cams"]
        v2front = hugsim_pose(cams["CAM_FRONT"])
        runtime_cams, extra = [], []
        print(f"## {ds}")
        for src, slot in slots.items():
            rig_to_camera = f0 @ v2front @ np.linalg.inv(hugsim_pose(cams[src]))  # camera -> front camera -> rig
            fovx = float(cams[src]["intrinsics"]["fovx"])
            f = float((W / 2) / np.tan(np.radians(fovx) / 2))
            x, y, z, w = Rotation.from_matrix(rig_to_camera[:3, :3]).as_quat()
            runtime_cams.append({"logical_id": slot, "frame_interval_us": FRAME_INTERVAL_US, "height": H, "width": W})
            extra.append({
                "logical_id": slot,
                "rig_to_camera": {"translation_m": [round(float(v), 6) for v in rig_to_camera[:3, 3]],
                                  "rotation_xyzw": [round(float(v), 8) for v in (x, y, z, w)]},
                "intrinsics": {"model": "opencv_pinhole",
                               "opencv_pinhole": {"focal_length": [round(f, 4), round(f, 4)],
                                                  "principal_point": [W / 2, H / 2],
                                                  # the runtime requires every coefficient, even when zero
                                                  "radial": [0.0] * 6, "tangential": [0.0] * 2, "thin_prism": [0.0] * 4}},
                "resolution_hw": [H, W],
            })
            vfov = np.degrees(2 * np.arctan((H / 2) / f))
            print(f"   {slot} <- {src:17s} {describe(rig_to_camera)} | {W}x{H} {fovx:5.1f} x {vfov:5.1f} deg")
        # <ds>_4cams: only what DrivoR reads (F0, B0, L0, R0), so its runs do not render cameras it ignores
        for suffix, keep in (("", None), ("_4cams", DRIVOR_CAMERAS)):
            kept = [c for c in runtime_cams if keep is None or c["logical_id"] in keep]
            cfg = {"runtime": {"simulation_config": {"cameras": kept},
                               "extra_cameras": [c for c in extra if keep is None or c["logical_id"] in keep]}}
            with open(os.path.join(args.out, f"{ds}{suffix}.yaml"), "w") as fh:
                fh.write(f"# @package _global_\n# {ds} rig on AlpaSim's nuPlan track "
                         f"(planning/alpasim/make_alpasim_rigs.py)\n")
                yaml.safe_dump(cfg, fh, sort_keys=False)


if __name__ == "__main__":
    main()
