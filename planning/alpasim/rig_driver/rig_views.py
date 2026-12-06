"""The cameras of the rig a session runs on, with the calibration the runtime announces in ``start_session``."""

from __future__ import annotations

import numpy as np

# nuPlan's camera ids first; the planner pools its views, so the order does not change the plan
ORDER = ("CAM_F0", "CAM_B0", "CAM_L0", "CAM_L1", "CAM_L2", "CAM_R0", "CAM_R1", "CAM_R2")


def _quat_wxyz_to_matrix(w, x, y, z):
    n = np.sqrt(w * w + x * x + y * y + z * z)
    w, x, y, z = w / n, x / n, y / n, z / n
    return np.array([
        [1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
        [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
        [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)],
    ])


class RigViews:
    def __init__(self, available_cameras):
        """``available_cameras``: ``rollout_spec.vehicle.available_cameras`` of a ``DriveSessionRequest``.

        ``rig``: per camera id, ``camera_to_rig`` (4, 4; the rig frame is nuPlan's rear axle, x forward, y left,
        z up; cameras x right, y down, z forward), ``K`` (3, 3) and ``hw``.
        """
        cams = {c.logical_id: c for c in available_cameras}
        self.source_ids = tuple(c for c in ORDER if c in cams) + tuple(sorted(c for c in cams if c not in ORDER))
        self.rig = {}
        for cam_id in self.source_ids:
            cam = cams[cam_id]
            spec = cam.intrinsics
            if spec.WhichOneof("camera_param") != "opencv_pinhole_param":
                raise ValueError(f"{cam_id}: only pinhole cameras are supported")
            p = spec.opencv_pinhole_param
            pose = np.eye(4)
            q, v = cam.rig_to_camera.quat, cam.rig_to_camera.vec
            pose[:3, :3] = _quat_wxyz_to_matrix(q.w, q.x, q.y, q.z)
            pose[:3, 3] = (v.x, v.y, v.z)
            self.rig[cam_id] = {
                "camera_to_rig": pose,
                "hw": (spec.resolution_h, spec.resolution_w),
                "K": np.array([[p.focal_length_x, 0.0, p.principal_point_x],
                               [0.0, p.focal_length_y, p.principal_point_y], [0.0, 0.0, 1.0]]),
            }

    def describe(self) -> str:
        lines = []
        for cam_id, c in self.rig.items():
            m = c["camera_to_rig"]
            z = m[:3, 2]
            lines.append(f"{cam_id} x {m[0, 3]:.2f} y {m[1, 3]:.2f} z {m[2, 3]:.2f} "
                         f"yaw {np.degrees(np.arctan2(z[1], z[0])):.1f} "
                         f"hfov {np.degrees(2 * np.arctan(c['hw'][1] / 2 / c['K'][0, 0])):.1f}")
        return "; ".join(lines)
