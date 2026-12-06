"""``<rig>_front.yaml`` from every full rig config of rigs/rig/: only the cameras that look within ``--max-yaw`` degrees
of straight ahead, for planners that read front cameras only, so that a run does not render the cameras they ignore.
Prints each rig's front cameras, and whether they are just its L0, F0, R0 slots.

    python make_front_rigs.py [--rigs rigs/rig] [--max-yaw 80]
"""

import argparse
import glob
import os

import numpy as np
import yaml
from scipy.spatial.transform import Rotation


def yaw_deg(camera):
    axis = Rotation.from_quat(camera["rig_to_camera"]["rotation_xyzw"]).as_matrix()[:, 2]  # camera -> rig, as RigViews
    return float(np.degrees(np.arctan2(axis[1], axis[0])))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--rigs", default=os.path.join(os.path.dirname(os.path.abspath(__file__)), "rigs", "rig"))
    parser.add_argument("--max-yaw", type=float, default=80.0)
    args = parser.parse_args()
    for path in sorted(glob.glob(os.path.join(args.rigs, "*.yaml"))):
        name = os.path.basename(path)[:-5]
        if name.endswith(("_4cams", "_front")):
            continue
        with open(path) as f:
            header = [line for line in f if line.startswith("#")]
        with open(path) as f:
            config = yaml.safe_load(f)
        cameras = config["runtime"]["extra_cameras"]
        yaws = {c["logical_id"]: yaw_deg(c) for c in cameras}
        keep = sorted((c for c, yaw in yaws.items() if abs(yaw) <= args.max_yaw), key=lambda c: -yaws[c])
        config["runtime"]["extra_cameras"] = [c for c in cameras if c["logical_id"] in keep]
        sim = config["runtime"]["simulation_config"]
        sim["cameras"] = [c for c in sim["cameras"] if c["logical_id"] in keep]
        assert {c["logical_id"] for c in sim["cameras"]} == set(keep), name
        with open(os.path.join(args.rigs, f"{name}_front.yaml"), "w") as f:
            f.write("".join(header) + f"# front cameras only (optical axis within {args.max_yaw:g} deg of straight ahead), make_front_rigs.py\n")
            yaml.safe_dump(config, f, sort_keys=False)
        print(f"{name:10s} {'= L0 F0 R0' if set(keep) == {'CAM_L0', 'CAM_F0', 'CAM_R0'} else '          '}  "
              + " ".join(f"{c[4:]}:{yaws[c]:+.0f}" for c in keep)
              + "   dropped " + " ".join(f"{c[4:]}:{yaws[c]:+.0f}" for c in yaws if c not in keep))


if __name__ == "__main__":
    main()
