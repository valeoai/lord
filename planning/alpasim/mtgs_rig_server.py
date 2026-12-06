"""AlpaSim's MTGS renderer (nuPlan track), rendering the rig the runtime asks for instead of nuPlan's recorded one.

    python mtgs_rig_server.py --user-config=<log_dir>/generated-user-config-0.yaml --host=0.0.0.0 --port=6000 ...

Same arguments as ``alpasim-mtgs-server``, which it runs after one patch. The runtime already lets a run override
the cameras of a scene (``extra_cameras`` in the user config: per logical id, ``rig_to_camera``, pinhole intrinsics,
resolution) and passes the overridden calibration to the driver and in every render request. The MTGS plugin,
though, renders the cameras stored with the reconstruction (``video_scene_dict['frame_infos'][0]['cams']``) and
ignores the request's: an override would change what the driver is told, not what it sees.

Here ``rgb_render_request_to_render_state`` builds the cameras to render from the same user config the runtime
reads (one source of truth): every camera of ``simulation_config.cameras``, the stored nuPlan calibration where
``extra_cameras`` has no entry for it, the override where it has (an ideal pinhole: no distortion). Each request is
checked against that rig -- the camera pose it carries (``inv(ego_pose) @ sensor_pose``) and its pinhole
parameters -- so a renderer and runtime that disagree fail loudly instead of rendering the wrong camera.

MTGS renders all cameras of a scene in one rasterization and caches them per scene (``MTGS.set_sensors``), so a
rig must have a single resolution, and only the cameras the run uses are rendered.

Conventions (as the plugin's own ``get_available_cameras``): ``rig_to_camera`` is the camera's pose in the rig
(nuPlan's ego frame: rear axle, x forward, y left, z up), cameras in OpenCV axes (x right, y down, z forward);
MTGS's ``sensor2ego`` is the same transform, rotation as a (w, x, y, z) quaternion.
"""

from __future__ import annotations

import logging
import sys

import numpy as np
import yaml
from pyquaternion import Quaternion

from alpasim_mtgs.server import artifact_adapter, servicer
from alpasim_mtgs.server.main import main as mtgs_main

logger = logging.getLogger("mtgs_rig")
POSE_TOL_M, ROT_TOL_DEG, K_TOL_PX = 1e-3, 0.05, 1e-2


def load_rig(argv):
    path = next((a.split("=", 1)[1] for a in argv if a.startswith("--user-config=")), None)
    if path is None and "--user-config" in argv:
        path = argv[argv.index("--user-config") + 1]
    cfg = yaml.safe_load(open(path))
    used = [c["logical_id"] for c in cfg["simulation_config"]["cameras"]]
    overrides = {c["logical_id"]: c for c in cfg.get("extra_cameras") or []}
    unused = set(overrides) - set(used)
    if unused:
        raise ValueError(f"extra_cameras {sorted(unused)} are not in simulation_config.cameras {used}")
    return used, overrides


def override_camera(name, o, stored):
    """MTGS camera dict for an ``extra_cameras`` entry (fields it leaves out keep the stored values)."""
    cam = dict(stored)
    if o.get("rig_to_camera") is not None:
        x, y, z, w = o["rig_to_camera"]["rotation_xyzw"]
        cam["sensor2ego_rotation"] = np.array([w, x, y, z], dtype=np.float64)
        cam["sensor2ego_translation"] = np.asarray(o["rig_to_camera"]["translation_m"], dtype=np.float64)
    if o.get("resolution_hw") is not None:
        cam["height"], cam["width"] = (int(v) for v in o["resolution_hw"])
    if o.get("intrinsics") is not None:
        if o["intrinsics"]["model"] != "opencv_pinhole":
            raise ValueError(f"{name}: MTGS renders pinhole cameras only, not {o['intrinsics']['model']}")
        p = o["intrinsics"]["opencv_pinhole"]
        if any(any(p.get(k) or ()) for k in ("radial", "tangential", "thin_prism")):
            raise ValueError(f"{name}: distortion is not supported in a rig override")
        (fx, fy), (cx, cy) = p["focal_length"], p["principal_point"]
        cam["intrinsic"] = np.array([[fx, 0.0, cx], [0.0, fy, cy], [0.0, 0.0, 1.0]])
        cam["distortion"] = np.zeros(5)
    return cam


def pose_matrix(q_wxyz, t):
    m = np.eye(4)
    m[:3, :3] = Quaternion(*q_wxyz).rotation_matrix
    m[:3, 3] = t
    return m


def grpc_matrix(p):
    return pose_matrix([p.quat.w, p.quat.x, p.quat.y, p.quat.z], [p.vec.x, p.vec.y, p.vec.z])


def check_request(request, cam):
    """The request's camera is the one about to be rendered (pose in the rig, pinhole parameters)."""
    name = request.camera_intrinsics.logical_id
    if request.HasField("sensor_pose") and request.HasField("ego_pose"):
        rel = np.linalg.inv(grpc_matrix(request.ego_pose.start_pose)) @ grpc_matrix(request.sensor_pose.start_pose)
        mine = pose_matrix(np.asarray(cam["sensor2ego_rotation"], dtype=np.float64), cam["sensor2ego_translation"])
        dt = np.linalg.norm(rel[:3, 3] - mine[:3, 3])
        dr = np.degrees(np.arccos(np.clip((np.trace(rel[:3, :3].T @ mine[:3, :3]) - 1) / 2, -1, 1)))
        if dt > POSE_TOL_M or dr > ROT_TOL_DEG:
            raise ValueError(f"{name}: request pose differs from the rendered rig by {dt:.4f} m / {dr:.3f} deg")
    if request.camera_intrinsics.HasField("opencv_pinhole_param"):
        p = request.camera_intrinsics.opencv_pinhole_param
        K = np.asarray(cam["intrinsic"])
        got = np.array([p.focal_length_x, p.focal_length_y, p.principal_point_x, p.principal_point_y])
        if np.abs(got - K[[0, 1, 0, 1], [0, 1, 2, 2]]).max() > K_TOL_PX:
            raise ValueError(f"{name}: request intrinsics {got} differ from the rendered rig's")


def install(used, overrides):
    original = artifact_adapter.rgb_render_request_to_render_state
    logged = set()

    def render_state(request, asset_manager=None):
        state = original(request, asset_manager=asset_manager)
        stored = state["cameras"]
        missing = [c for c in used if c not in stored]
        if missing:
            raise ValueError(f"cameras {missing} are not in the reconstruction ({sorted(stored)})")
        cams = {c: override_camera(c, overrides[c], stored[c]) if c in overrides else stored[c] for c in used}
        if len({(c["height"], c["width"]) for c in cams.values()}) > 1:
            raise ValueError("MTGS renders every camera of a scene at one resolution")
        name = request.camera_intrinsics.logical_id
        if name not in cams:
            raise ValueError(f"request for {name}, not a camera of the rig {used}")
        check_request(request, cams[name])
        if request.scene_id not in logged:
            logged.add(request.scene_id)
            logger.info("rig for %s: %s", request.scene_id,
                        {c: ("override" if c in overrides else "stored") for c in used})
        state["cameras"] = cams
        return state

    # servicer imported the function by name
    artifact_adapter.rgb_render_request_to_render_state = render_state
    servicer.rgb_render_request_to_render_state = render_state


if __name__ == "__main__":
    used, overrides = load_rig(sys.argv[1:])
    install(used, overrides)
    print(f"[mtgs_rig] rendering {used}; overridden: {sorted(overrides) or 'none'}", flush=True)
    mtgs_main(sys.argv[1:])
