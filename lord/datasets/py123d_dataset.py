"""py123d datasets: distillation pretraining (Py123dDistill) and BEV vehicle segmentation
(Py123dBEVVehicles). Every camera is read through virtual cameras (``tiling``) or, for the
ablations, as a whole image.

The scene is expressed in the ego frame: py123d's rear axle, lowered onto the road
(resolve_ego_pose).
"""
import dataclasses
import math

import cv2
import torch
import numpy as np

from py123d.api import SceneFilter, get_filtered_scenes
from py123d.datatypes import CameraID, CameraModel
from py123d.datatypes.detections.box_detection_label import DefaultBoxDetectionLabel
from py123d.datatypes.sensors.base_camera import Camera
from py123d.datatypes.sensors.pinhole_camera import PinholeCameraMetadata, PinholeIntrinsics
from py123d.geometry.pose import PoseSE3
from py123d.geometry.transform import (
    abs_to_rel_points_3d_array,
    rel_to_abs_points_3d_array,
)

from lord.geometry.tiling import TileSpec, fixed_grid_tile_specs, free_tile_spec, hfov_deg
from lord.geometry.virtual_pinhole import ftheta_projector, pinhole_lens, render_tiles, tile_grid

from .im_pc_dataset import ImPcDataset, BEVDataset, gen_dx_bx


def rear_axle_height_above_ground(metadata):
    """Height of py123d's rear-axle frame above the road, from the log's ego metadata.

    The box centre sits height / 2 above the road and center_to_imu - rear_axle_to_imu above the
    frame, so the frame is their difference above the road. py123d puts the frame on the road for
    nuScenes, WOD and NCore (0), at the wheel centre for AV2 (~0.30 m), nuPlan and PandaSet
    (~0.44 m), and at KITTI-360's IMU (~0.90 m). Below 5 cm it is taken as 0.
    """
    center_in_frame = (np.linalg.inv(metadata.rear_axle_to_imu_se3.transformation_matrix)
                       @ metadata.center_to_imu_se3.transformation_matrix)[2, 3]
    height = metadata.height / 2.0 - float(center_in_frame)
    return height if abs(height) > 0.05 else 0.0


def resolve_ego_pose(ego_state):
    """The ego frame of a py123d ego state: the rear axle, lowered onto the road.

    py123d's rear-axle frame is defined by per-vehicle calibration, so it is the same physical
    point on every vehicle, but not at the same height on every dataset (see
    rear_axle_height_above_ground). On the road, the BEV grid and the Plucker rays mean the
    same thing on every dataset.

    Returns:
        ego_pose: PoseSE3 of the ego frame in the global frame (ego -> global), used for
            projection and Plucker rays.
        ego_to_imu: PoseSE3 mapping the ego frame to the IMU frame, used to re-express the
            point cloud, which is stored in the IMU frame.
    """
    drop = rear_axle_height_above_ground(ego_state.metadata)
    if drop == 0.0:
        return ego_state.rear_axle_se3, ego_state.metadata.rear_axle_to_imu_se3
    to_ground = np.eye(4)
    to_ground[2, 3] = -drop
    return (PoseSE3.from_transformation_matrix(ego_state.rear_axle_se3.transformation_matrix @ to_ground),
            PoseSE3.from_transformation_matrix(
                ego_state.metadata.rear_axle_to_imu_se3.transformation_matrix @ to_ground))


def build_py123d_scenes(scene_filter, phase, data_root=None, required_modalities=None):
    """Build the list of py123d scenes used as samples, one per anchor frame.

    Args:
        scene_filter: dict of SceneFilter overrides (e.g. {"datasets": ["nuscenes"]}).
        phase: "train" or "val"; mapped to SceneFilter split_types unless the
            config explicitly sets split_types or split_names.
        data_root: py123d data root; None falls back to $PY123D_DATA_ROOT.
        required_modalities: modality requirements; defaults to ego + lidar + camera.

    Returns:
        List of SceneAPI objects, one per sample (iteration 0 is the anchor frame).
    """
    cfg = dict(scene_filter) if scene_filter is not None else {}

    if "split_types" not in cfg and "split_names" not in cfg:
        assert phase in ["train", "val"], f"Unsupported phase for py123d: {phase}"
        cfg["split_types"] = [phase]

    # Single-frame samples: no history or future around the anchor frame.
    cfg.setdefault("future_num_iterations", 0)
    cfg.setdefault("history_num_iterations", 0)
    # ~2Hz anchors by default.
    cfg.setdefault("timestamp_threshold_s", 0.5)

    if required_modalities is None:
        required_modalities = ["ego_state_se3", "lidar:any", "camera:any"]
    cfg.setdefault("required_scene_modalities", list(required_modalities))

    scenes = get_filtered_scenes(SceneFilter(**cfg), data_root=data_root)
    assert len(scenes) > 0, f"No py123d scenes found for filter {cfg} (data_root={data_root})"
    return scenes


def resolve_pinhole_camera_names(scene, camera_ids=None, allow_ftheta=False):
    """Return the lowercase names of the pinhole cameras available in a scene.

    Fisheye / f-theta cameras are excluded: the Plücker embedding assumes the
    pinhole model. Optionally intersect with a configured list of names.

    ``allow_ftheta`` keeps f-theta cameras too, for the callers that render a pinhole out of
    them (virtual cameras, see ``source_projection``, or ``untiled_rectify``), so the network
    never sees the f-theta image itself. NCore's cameras are all f-theta.
    """
    names = []
    allowed = {CameraModel.PINHOLE} | ({CameraModel.FTHETA} if allow_ftheta else set())
    for cam_id, metadata in scene.get_camera_metadatas().items():
        if metadata.camera_model not in allowed:
            continue
        if getattr(metadata, "intrinsics", None) is None:
            continue
        names.append(cam_id.serialize())
    if camera_ids is not None:
        requested = [CameraID.from_arbitrary(c).serialize() for c in camera_ids]
        missing = set(requested) - set(names)
        assert not missing, f"Requested cameras not available as pinhole: {missing} (available: {names})"
        names = requested
    assert len(names) > 0, "No pinhole camera available in scene"
    return sorted(names)


def source_projection(meta, use_distortion=False):
    """``(K, project, fov_deg)`` describing how to render tiles out of one source camera.

    - pinhole, ``use_distortion`` off or no distortion: ``(K, None, None)``, an ideal pinhole.
    - pinhole with distortion and ``use_distortion``: ``K`` plus an OpenCV radial-tangential
      projection, and the FOV the lens really covers (nuPlan, k1 = -0.36: 72 deg, not the 63.7
      its pinhole ``fx`` implies).
    - f-theta: an equivalent ``K`` whose focal is the lens's on-axis one (``fw_poly[1]``,
      pixels per radian at the centre -- what sets the resample factor), the f-theta projection,
      and its real FOV.

    The FOV is ``(horizontal, (above, below))``: horizontally the symmetric extent around the
    principal point (the smaller side), vertically both sides, since fixed_grid_tile_specs can
    centre its rows on an off-centre principal point (NCore's wide cameras, cy = 748 of 1080).
    """
    W, H = meta.width, meta.height
    if meta.camera_model == CameraModel.FTHETA:
        intr = meta.intrinsics
        fw = np.asarray(intr.fw_poly, dtype=np.float64)
        thetas = np.linspace(0.0, np.pi * 0.75, 20001)
        radii = np.polynomial.polynomial.polyval(thetas, fw)
        # monotonic part of the forward polynomial only
        stop = int(np.argmax(np.diff(radii) <= 0)) if np.any(np.diff(radii) <= 0) else len(radii) - 1
        thetas, radii = thetas[: stop + 1], radii[: stop + 1]

        def angle(r):
            return float(np.interp(r, radii, thetas))

        cx, cy = intr.cx, intr.cy
        corner = max(np.hypot(x - cx, y - cy) for x in (0, W - 1) for y in (0, H - 1))
        fov = (2.0 * np.degrees(angle(min(cx, W - 1 - cx))),
               (np.degrees(angle(cy)), np.degrees(angle(H - 1 - cy))))
        f0 = float(fw[1])
        K = np.array([[f0, 0.0, cx], [0.0, f0, cy], [0.0, 0.0, 1.0]])
        return K, ftheta_projector(cx, cy, fw, angle(corner)), fov

    K = meta.intrinsics.camera_matrix
    dist = getattr(meta, "distortion", None)
    dist = None if dist is None else np.asarray(dist.array if hasattr(dist, "array") else dist, dtype=np.float64)
    if not use_distortion or getattr(meta, "is_undistorted", False):
        return K, None, None
    project, fov = pinhole_lens(K, dist, W, H)
    return K, project, fov


def scene_sources(scenes):
    """``(per_scene_source, {source: first_index})`` for a possibly multi-dataset scene list.

    A camera list is a property of the SOURCE DATASET, not of the run: nuScenes names its
    cameras ``CAM_*`` and WOD ``pcam_*``, with no overlap, so the datasets below resolve one
    camera list (and one virtual-camera layout) per source. The source is read from each
    scene's own log metadata rather than from the configured ``scene_filter.datasets``.
    """
    per_scene = [scene.get_log_metadata().dataset for scene in scenes]
    first = {}
    for i, source in enumerate(per_scene):
        first.setdefault(source, i)
    return per_scene, first


def map_pc_to_camera_py123d(pc_ego, ego_pose, camera, min_dist=1.0, return_mask=False):
    """Project ego-frame lidar points into a py123d camera.

    Args:
        pc_ego: (N, >=3) points in the ego/IMU frame at the lidar timestamp.
        ego_pose: PoseSE3 of the ego/IMU in the global frame at that timestamp.
        camera: py123d Camera (pose at its own timestamp, handles distortion).
        min_dist: minimum depth in front of the camera.
        return_mask: also return the (N,) boolean mask of kept points, so the
            caller can align per-point data across two projections.

    Returns:
        pc: (M, C) points that project inside the image.
        matching_pixels: (M, 3) int64 [0, row, col] pairing layout.
        mask: (N,) bool over the input points (only if return_mask=True).
    """
    points_global = rel_to_abs_points_3d_array(ego_pose, pc_ego[:, :3].astype(np.float64))
    pixel_coords, _, depths = camera.project_points_global(points_global)

    im_w, im_h = camera.metadata.width, camera.metadata.height
    mask = depths > min_dist
    mask &= (pixel_coords[:, 0] > 0) & (pixel_coords[:, 0] < im_w - 1)
    mask &= (pixel_coords[:, 1] > 0) & (pixel_coords[:, 1] < im_h - 1)

    # (u, v) -> (row, col), with a leading 0 that the collate replaces by the batch index
    matching_pixels = np.floor(np.flip(pixel_coords[mask], axis=1)).astype(np.int64)
    matching_pixels = np.concatenate(
        (np.zeros((matching_pixels.shape[0], 1), dtype=np.int64), matching_pixels),
        axis=1,
    )
    if return_mask:
        return pc_ego[mask], matching_pixels, mask
    return pc_ego[mask], matching_pixels


def _build_tile_camera(camera, spec):
    """A py123d Camera for one virtual camera: source pose rotated by spec.R_tile, its intrinsics.

    R_tile maps a direction in the virtual camera's frame to the source camera's frame
    (TileSpec), so this camera-local rotation right-multiplies the pose.

    Downstream, project_points_global and get_plucker_emb_py123d only read
    camera_to_global_se3 and metadata (intrinsics/width/height). The .image field is never
    read (the rendered pixels live in the caller's arrays), so the source frame is carried
    through.
    """
    T = camera.camera_to_global_se3.transformation_matrix.copy()
    T[:3, :3] = T[:3, :3] @ spec.R_tile
    src_meta = camera.metadata
    tile_meta = PinholeCameraMetadata(
        camera_name=f"{src_meta.camera_name}#tile",
        camera_id=src_meta.camera_id,
        intrinsics=PinholeIntrinsics.from_camera_matrix(spec.K_tile),
        distortion=None,
        width=spec.W_t,
        height=spec.H_t,
        camera_to_imu_se3=src_meta.camera_to_imu_se3,
        is_undistorted=True,
    )
    return Camera(
        metadata=tile_meta,
        image=camera.image,
        camera_to_global_se3=PoseSE3.from_transformation_matrix(T),
        timestamp=camera.timestamp,
    )


def _translate_camera(camera, offset_global):
    """A copy of a py123d Camera moved by ``offset_global`` (3,) metres, orientation kept."""
    T = camera.camera_to_global_se3.transformation_matrix.copy()
    T[:3, 3] += offset_global
    return Camera(
        metadata=camera.metadata,
        image=camera.image,
        camera_to_global_se3=PoseSE3.from_transformation_matrix(T),
        timestamp=camera.timestamp,
    )


def get_plucker_emb_py123d(camera, ego_pose, im_shape_resized, patch_size, rot=np.eye(2),
                           shift=None):
    """Compute the Plücker ray map of a py123d camera in the ego frame.

    One ray per patch centre, expressed in the ego frame at the lidar/sample timestamp. The
    relative pose ego->camera goes through the global frame, so it is exact w.r.t. the camera's
    own timestamp.

    ``rot`` / ``shift`` are the joint rig augmentation of ImPcDataset.__getitem__, which maps a
    point ``p -> p @ rot + shift`` in the ego x-y plane: directions rotate, the origin rotates and
    translates, and the moments follow from the new origin.

    Returns:
        (6, H/ps, W/ps) array of [unit direction, moment] Plücker coordinates.
    """
    H, W = im_shape_resized
    H, W = H // patch_size, W // patch_size

    # Scale intrinsics from the native resolution to the patch grid
    K_orig = camera.metadata.intrinsics.camera_matrix
    K_scaled = K_orig.copy()
    K_scaled[0, :] *= W / camera.metadata.width
    K_scaled[1, :] *= H / camera.metadata.height

    # Pixel grid at patch resolution
    pos_y, pos_x = np.meshgrid(np.arange(H) + 0.5, np.arange(W) + 0.5)
    pos_shape = pos_x.shape
    pixels_homo = np.concatenate(
        (
            pos_x.reshape(-1, 1),
            pos_y.reshape(-1, 1),
            np.ones((pos_x.size, 1)),
        ),
        -1,
    ).T

    directions_cam = np.linalg.inv(K_scaled) @ pixels_homo
    directions_cam = directions_cam / np.linalg.norm(directions_cam, axis=0, keepdims=True)

    # Camera -> ego (at lidar/sample timestamp), through the global frame.
    # cam_to_ego = T_ego_global^-1 @ T_cam_global
    R_ego = ego_pose.rotation_matrix
    t_ego = ego_pose.array[:3]
    cam_pose = camera.camera_to_global_se3
    R_cam = cam_pose.rotation_matrix
    t_cam = cam_pose.array[:3]
    R_cam_to_ego = R_ego.T @ R_cam
    t_cam_to_ego = R_ego.T @ (t_cam - t_ego)

    directions_ego = R_cam_to_ego @ directions_cam
    origin_ego = t_cam_to_ego

    # Rotation augmentation in the ego x-y plane (matches the point cloud aug)
    rot_3d = np.eye(3)
    rot_3d[:2, :2] = rot.T
    directions_ego = rot_3d @ directions_ego
    origin_ego = rot_3d @ origin_ego
    if shift is not None:
        origin_ego = origin_ego + np.array([shift[0], shift[1], 0.0])

    # Moments: m = o x d
    moments = np.cross(
        origin_ego[np.newaxis, :].repeat(directions_ego.shape[1], axis=0),
        directions_ego.T,
    )

    plucker_coords = np.concatenate([directions_ego.T, moments], axis=1)
    plucker_emb = plucker_coords.reshape(pos_shape[0], pos_shape[1], plucker_coords.shape[1]).transpose(2, 1, 0)
    return plucker_emb


def baseline_view_hw(width, height, im_size, patch_size=14):
    """(H, W) of a whole camera frame at the model input (the untiled path, which reads frames
    as the Table 1 baselines do): landscape -> im_size (scaled to its width, extra rows cropped
    from the top, a short frame padded at the bottom); portrait -> the LONG side at im_size's
    width and the whole frame kept, its short side padded up to a multiple of ``patch_size``
    (AV2's 1550x2048 ring_front_center: 448 x 350 at 224x448)."""
    th, tw = int(im_size[0]), int(im_size[1])
    if height > width:
        return tw, int(math.ceil(width * tw / height / patch_size) * patch_size)
    return th, tw


def draw_focal_ratio(ratio_range):
    """CoIn3D's raw-image focal factor, U(lo, hi) per camera (aug_K_on_raw ['ratio', lo, hi]);
    1 without a range."""
    if ratio_range is None:
        return 1.0
    lo, hi = ratio_range
    return float(lo + (hi - lo) * torch.rand(1)[0])


def baseline_view_camera(camera, view_hw, focal_ratio=1.0):
    """``camera`` (an ideal pinhole) as the Table 1 baselines read it, at its NATIVE resolution:
    zoomed about the principal point by ``focal_ratio`` (CoIn3D's raw-image focal augmentation:
    > 1 crops and enlarges, < 1 shrinks inside black borders; f *= r, principal point kept),
    then cut to the aspect of ``view_hw``: a landscape frame keeps its width and drops its
    extra rows from the TOP, a short one (KITTI-360) or a portrait one (AV2) is padded black at
    the bottom / right. The caller's plain resize to ``view_hw`` is then the scale step, with
    no stretch. Returns the new camera (metadata = the cut frame, so rays, LiDAR pairing, box
    visibility and OVIE follow it) and the (row0, row1, col0, col1) box of the cut frame that
    holds source pixels."""
    meta = camera.metadata
    # a distorted pinhole is read as ideal unless untiled_rectify undistorted it first;
    # an f-theta lens has no pinhole reading
    assert source_projection(meta, False)[1] is None, (
        f"the untiled path needs a pinhole ({meta.camera_name}): set untiled_rectify")
    K = np.asarray(meta.intrinsics.camera_matrix, dtype=np.float64)
    W, H = meta.width, meta.height
    th, tw = view_hw
    if H > W:                                   # portrait: long side sets the scale, nothing cut
        Hn, Wn, off = H, max(W, int(round(H * tw / th))), 0
    else:                                       # landscape: width sets the scale, top rows cut
        Hn, Wn = int(round(W * th / tw)), W
        off = max(0, H - Hn)
    r = float(focal_ratio)
    cx, cy = K[0, 2], K[1, 2]
    M = np.array([[r, 0.0, (1.0 - r) * cx], [0.0, r, (1.0 - r) * cy - off]])
    image = cv2.warpAffine(camera.image, M, (Wn, Hn), flags=cv2.INTER_LINEAR,
                           borderMode=cv2.BORDER_CONSTANT, borderValue=0)
    K_new = np.array([[r * K[0, 0], 0.0, cx], [0.0, r * K[1, 1], cy - off], [0.0, 0.0, 1.0]])
    # the source frame's extent in the cut frame (zoom-out borders, bottom / right padding)
    col0, col1 = max(0.0, (1.0 - r) * cx), min(float(Wn), r * W + (1.0 - r) * cx)
    row0, row1 = max(0.0, (1.0 - r) * cy - off), min(float(Hn), r * H + (1.0 - r) * cy - off)
    view = PinholeCameraMetadata(
        camera_name=meta.camera_name, camera_id=meta.camera_id,
        intrinsics=PinholeIntrinsics.from_camera_matrix(K_new), distortion=None, width=Wn, height=Hn,
        camera_to_imu_se3=meta.camera_to_imu_se3, is_undistorted=True)
    cam = Camera(metadata=view, image=image, camera_to_global_se3=camera.camera_to_global_se3,
                 timestamp=camera.timestamp)
    return cam, (row0, row1, col0, col1)


class OvieMoveMixin:
    """Vertical camera move through OVIE (lord.nvs.ovie): the geometry half, shared by
    pretraining (Py123dDistill) and finetuning (Py123dBEVVehicles).

    A moved view's camera is translated by ``dz * ego_up``; the dataset moves only the geometry
    (Plucker rays, pairings / box visibility) and emits OVIE's input -- an ``ovie_size``^2
    pinhole at ``ovie_scale`` x the view's focal, rendered from the unmoved camera -- plus the
    pose token and the warp back to the view. The model renders the moved pixels on the GPU
    (SceneTokenizer.apply_ovie); the item's image is the unmoved one, a placeholder.
    """

    def _init_ovie(self, ovie_prob, ovie_dz_range, ovie_size, ovie_min_cam_height,
                   ovie_max_missing, ovie_scale, ego_frame, ovie_height_range=None):
        self.ovie_prob = float(ovie_prob)
        self.ovie_dz_range = tuple(float(x) for x in ovie_dz_range)
        # Absolute alternative to ovie_dz_range: the moved camera's height above the ground is
        # drawn from this range, whatever the source camera's height, so one range serves every
        # rig and dataset (a car's bumper to a truck's cab roof) instead of a move relative to
        # mounts that differ by metres. null = the relative ovie_dz_range draw.
        self.ovie_height_range = (None if ovie_height_range is None
                                  else tuple(float(x) for x in ovie_height_range))
        if self.ovie_height_range is not None:
            assert len(self.ovie_height_range) == 2 and self.ovie_height_range[0] <= self.ovie_height_range[1]
            assert self.ovie_height_range[0] >= ovie_min_cam_height, (
                f"ovie_height_range {self.ovie_height_range} reaches below ovie_min_cam_height "
                f"{ovie_min_cam_height}")
            assert self.ovie_dz_range == (0.0, 0.0), "set ovie_dz_range or ovie_height_range, not both"
        self.ovie_size = int(ovie_size)
        self.ovie_min_cam_height = float(ovie_min_cam_height)
        # Moves needing more than this fraction of content the source frame does not have are
        # rejected (see _ovie_missing_fraction).
        self.ovie_max_missing = float(ovie_max_missing)
        self.ovie_scale = int(ovie_scale)
        if self.ovie_prob > 0:
            assert self.phase == "train", "ovie_prob > 0 is a training-only augmentation"
            assert len(self.ovie_dz_range) == 2 and self.ovie_dz_range[0] <= self.ovie_dz_range[1]
            assert self.ovie_height_range is not None or self.ovie_dz_range != (0.0, 0.0), (
                "ovie_prob > 0 needs ovie_dz_range or ovie_height_range")
            # The camera height (for ovie_min_cam_height) is read off the ego frame, which must
            # sit on the ground.
            assert ego_frame == "rear_axle", "ovie_min_cam_height needs a ground-level ego frame"
            if self.tiling:
                k = self.ovie_scale
                th, tw = k * self.tile_patches[0] * self.patch_size, k * self.tile_patches[1] * self.patch_size
                assert th <= self.ovie_size and tw <= self.ovie_size, (
                    f"{k} x tile {th}x{tw} does not fit the {self.ovie_size}^2 OVIE input")
            # Untiled: the view is the whole camera frame, see _view_ovie_input_spec.

    def _source_lens(self, camera):
        """``(K, project, fov)`` of the source camera, through its lens distortion when the
        dataset renders tiles that way (``tiling_source_distortion``); see source_projection."""
        return source_projection(camera.metadata, getattr(self, "tiling_source_distortion", False))

    def _ovie_missing_fraction(self, camera, spec, ego_pose, offset, in_spec, step=4):
        """Fraction of the moved tile whose content the source frame cannot supply.

        Tile poses are sampled up to the edge of the source FOV, so OVIE's ``ovie_size``^2
        input can carry a fill band past the frame, and a move pulls that band into the tile:
        a downward move lifts the near road, revealing ground that sat below the frame. This
        traces every ``step``-th pixel ray of the MOVED tile back to the unmoved camera under a
        ground-plane + far-field scene (rays below the horizon hit z = 0 of the ground-level
        ego frame; rays above it are at infinity, so a translation does not move them) and
        counts the rays that land outside the source frame or outside OVIE's input square
        ``in_spec`` (see _ovie_input_spec).
        The ground is the binding case for downward moves; near objects above the frame
        during an upward move are not modelled.
        """
        u = (np.arange(0, spec.W_t, step) + 0.5 - spec.W_t / 2.0) / spec.f_c
        v = (np.arange(0, spec.H_t, step) + 0.5 - spec.H_t / 2.0) / spec.fy
        uu, vv = np.meshgrid(u, v)
        d_tile = np.stack([uu, vv, np.ones_like(uu)], -1).reshape(-1, 3)
        return self._ovie_missing_of_rays(camera, ego_pose, offset, in_spec, d_tile, spec.R_tile)

    def _ovie_missing_of_rays(self, camera, ego_pose, offset, in_spec, d_view, R_view):
        """_ovie_missing_fraction on the rays ``d_view`` (N, 3) of any view whose frame
        ``R_view`` maps to the source camera's (a tile's R_tile, or the identity for the whole
        frame)."""
        R_ego, t_ego = ego_pose.rotation_matrix, ego_pose.array[:3]
        pose = camera.camera_to_global_se3
        R_cam_ego = R_ego.T @ pose.rotation_matrix                  # source camera -> ego
        c_src = R_ego.T @ (pose.array[:3] - t_ego)                  # source centre, ego frame
        c_mov = c_src + R_ego.T @ offset
        d = d_view @ (R_cam_ego @ R_view).T                          # moved rays, ego frame
        ground = d[:, 2] < -1e-9
        t = np.where(ground, -c_mov[2] / np.where(ground, d[:, 2], -1.0), 0.0)
        d_src = np.where(ground[:, None], c_mov + t[:, None] * d - c_src, d) @ R_cam_ego
        K, project, _fov = self._source_lens(camera)
        if project is None:
            z = d_src[:, 2]
            ok = z > 1e-9
            z = np.where(ok, z, 1.0)
            x = K[0, 0] * d_src[:, 0] / z + K[0, 2]
            y = K[1, 1] * d_src[:, 1] / z + K[1, 2]
        else:
            x, y, ok = project(d_src)
        ok &= (x >= 0) & (x <= camera.metadata.width - 1)
        ok &= (y >= 0) & (y <= camera.metadata.height - 1)
        d_in = d_src @ in_spec.R_tile                                # OVIE input frame
        zi = np.where(d_in[:, 2] > 1e-9, d_in[:, 2], np.nan)
        half = self.ovie_size / 2.0
        with np.errstate(invalid="ignore"):
            ok &= np.abs(in_spec.f_c * d_in[:, 0] / zi) < half
            ok &= np.abs(in_spec.fy * d_in[:, 1] / zi) < half
        return 1.0 - float(ok.mean())

    def _ovie_input_spec(self, camera, spec):
        """OVIE's ``ovie_size``^2 input camera for a tile: the tile-centred square, turned
        toward the inside of the source frustum as far as the tile allows.

        Centred on a tile near the edge of the source FOV, the square hangs past the frame and
        OVIE reads the fill as scene content (a move can then carry it into the tile). So the
        square is rotated from the tile's pose toward the centre of the range of poses that keep
        it inside the frame (from the source's real extent on each side of its principal point,
        which is off-centre on nuScenes), and stops at the first of:

        - the square fits inside the frame (checked on a coarse render mask, since a rotated
          square's corners reach past its edge midpoints), or
        - one more step would push part of the TILE out of the square.

        The second limit binds often: at k x the tile focal (k = ovie_scale) the square is 512 px against a
        448 px k x tile, ~2 deg of horizontal slack per side, so an edge tile keeps part of its fill rather
        than losing part of itself. An interior tile keeps its own pose -- exactly the
        tile-centred square. The model warps OVIE's output back to the tile (``ovie["warp"]``,
        a pure rotation), so the turn costs one resample, on edge tiles only.
        """
        k, S = self.ovie_scale, self.ovie_size
        in_spec = dataclasses.replace(
            spec, f_c=spec.f_c * k, n_w=0, n_h=0, W_t=S, H_t=S,
            f_c_y=None if spec.f_c_y is None else spec.f_c_y * k,
        )
        K, project, fov = self._source_lens(camera)
        W, H = camera.metadata.width, camera.metadata.height
        coarse = 8  # mask check on a S/8 grid at f/8: same angular footprint, 64x fewer rays

        def at(t):
            return dataclasses.replace(in_spec, psi_deg=psi0 + t * (psi_c - psi0),
                                       phi_deg=phi0 + t * (phi_c - phi0))

        def fits(c):
            c = dataclasses.replace(c, f_c=c.f_c / coarse, W_t=S // coarse, H_t=S // coarse,
                                    f_c_y=None if c.f_c_y is None else c.f_c_y / coarse)
            return bool(tile_grid(c, K, W, H, project=project)[2].all())

        # Tile border pixels (teacher resolution), as rays in the source camera frame.
        th, tw = k * spec.H_t, k * spec.W_t
        e = np.linspace(0.5, 1.0, 9)
        bu = np.concatenate([e * 0 + 0.5, e * 0 + tw - 0.5, np.linspace(0.5, tw - 0.5, 17),
                             np.linspace(0.5, tw - 0.5, 17)])
        bv = np.concatenate([np.linspace(0.5, th - 0.5, 9), np.linspace(0.5, th - 0.5, 9),
                             e[:1].repeat(17) * 0 + 0.5, e[:1].repeat(17) * 0 + th - 0.5])
        rays = np.stack([(bu - tw / 2.0) / (k * spec.f_c), (bv - th / 2.0) / (k * spec.fy),
                         np.ones_like(bu)], -1) @ spec.R_tile.T
        margin = 3.0  # px kept free around the tile in the input, for the bicubic support

        def covers(c):
            d = rays @ c.R_tile
            if (d[:, 2] <= 1e-9).any():
                return False
            x = c.f_c * d[:, 0] / d[:, 2] + S / 2.0
            y = c.fy * d[:, 1] / d[:, 2] + S / 2.0
            return bool(((x >= margin) & (x <= S - margin) & (y >= margin) & (y <= S - margin)).all())

        psi0, phi0 = spec.psi_deg, spec.phi_deg
        if fits(in_spec):
            return in_spec
        h_w = math.degrees(math.atan(S / 2.0 / in_spec.f_c))
        h_v = math.degrees(math.atan(S / 2.0 / in_spec.fy))
        if fov is None:
            left, right = (math.degrees(math.atan(x / K[0, 0])) for x in (K[0, 2], W - K[0, 2]))
            up, down = (math.degrees(math.atan(y / K[1, 1])) for y in (K[1, 2], H - K[1, 2]))
        else:  # the lens's real field (symmetric horizontally, see source_projection)
            left = right = fov[0] / 2.0
            up, down = fov[1]
        # +psi swings right, +phi swings up (lord.geometry.tiling rot_yaw / rot_pitch).
        psi_c = ((right - h_w) - (left - h_w)) / 2.0
        phi_c = ((up - h_v) - (down - h_v)) / 2.0
        # Largest step toward the centre that still covers the tile (covers(at(0)) holds by
        # construction), then the smallest that fits, and the earlier of the two.
        lo, hi = 0.0, 1.0
        if not covers(at(1.0)):
            for _ in range(10):
                mid = (lo + hi) / 2.0
                lo, hi = (mid, hi) if covers(at(mid)) else (lo, mid)
            t_cov = lo
        else:
            t_cov = 1.0
        lo, hi = 0.0, t_cov
        if fits(at(t_cov)):
            for _ in range(10):
                mid = (lo + hi) / 2.0
                lo, hi = (lo, mid) if fits(at(mid)) else (mid, hi)
            return at(hi)
        return at(t_cov)

    def _ovie_record(self, camera, spec, in_spec, offset, dz, missing):
        """OVIE's input for a moved tile, its pose token, and the warp back to the tile.

        Pose token: the target camera's pose in the source camera frame (``T_src<-tgt``,
        OpenCV axes), here a pure translation ``R_in^T offset`` -- the move in the INPUT
        camera's axes (not the tile's: they differ when _ovie_input_spec clamped). Metric scale.

        Warp: the 3x3 homography from a pixel of the k x tile (k = ovie_scale; the teacher tile
        in pretraining) to OVIE's output, ``K_in R_in^T R_tile K_t^-1`` with the rotations in
        the source camera frame. Exact at any depth, since the two cameras share the moved
        centre. For an unclamped input it is the centre-crop offset.
        """
        K_t = spec.K_tile.copy()
        K_t[:2] *= self.ovie_scale
        return self._ovie_payload(
            camera, in_spec, offset, dz, missing, K_t, spec.R_tile,
            clamp_deg=float(math.hypot(in_spec.psi_deg - spec.psi_deg, in_spec.phi_deg - spec.phi_deg)))

    def _ovie_payload(self, camera, in_spec, offset, dz, missing, K_t, R_view, clamp_deg):
        """OVIE's input, pose token and warp for a view of intrinsics ``K_t`` (at the
        resolution the model warps to) and orientation ``R_view`` in the source camera frame."""
        # Through the lens when the tiles are: OVIE's input is then an undistorted pinhole like
        # the tile, and the warp back to the tile stays a pure rotation.
        K, project, _fov = self._source_lens(camera)
        o_im, _valid = render_tiles(camera.image, K, [in_spec], allow_upsample=True, project=project)[0]
        R_in = camera.camera_to_global_se3.rotation_matrix @ in_spec.R_tile
        pose = np.eye(4, dtype=np.float32)
        pose[:3, 3] = R_in.T @ offset
        warp = in_spec.K_tile @ in_spec.R_tile.T @ R_view @ np.linalg.inv(K_t)
        return {
            "input": torch.from_numpy(o_im.transpose(2, 0, 1).copy()),  # (3, S, S) uint8
            "pose": torch.from_numpy(pose),
            "warp": torch.from_numpy((warp / warp[2, 2]).astype(np.float32)),
            "dz": dz,
            # diagnostics only
            "missing": missing,
            "clamp_deg": clamp_deg,
        }

    # ----- untiled: the view is the whole camera frame, resized to the network input -----------
    # Its camera is the source one (R_view = I) with the intrinsics the resize leaves --
    # anisotropic, principal point off-centre -- which the warp's homography carries as is.
    # OVIE's square input cannot avoid the frame border on a 2:1 view: it is centred on the
    # frame's angular extent and just wide enough to hold all of it, so the band beyond the
    # frame's shorter side is fill. ovie_max_missing then keeps the moves that pull (almost) none
    # of that fill into the view: upward moves, and downward ones of a few centimetres only --
    # a camera lowered by dz sees road that lay below the bottom of the frame.

    def _view_ovie_input_spec(self, camera, margin=3.0):
        """OVIE's ``ovie_size``^2 input for the whole frame: turned toward the centre of the
        frame's angular extent (the principal point is off-centre on nuScenes), at the largest
        focal that keeps every border pixel ``margin`` px inside the square (bicubic support)."""
        K, _project, _fov = self._source_lens(camera)
        W, H, S = camera.metadata.width, camera.metadata.height, self.ovie_size
        left, right = (math.degrees(math.atan(x / K[0, 0])) for x in (K[0, 2], W - K[0, 2]))
        up, down = (math.degrees(math.atan(y / K[1, 1])) for y in (K[1, 2], H - K[1, 2]))
        # +psi swings right, +phi swings up (lord.geometry.tiling rot_yaw / rot_pitch).
        spec = TileSpec(f_c=1.0, n_w=0, n_h=0, W_t=S, H_t=S, psi_deg=(right - left) / 2.0,
                        phi_deg=(up - down) / 2.0, col=0, row=0, f_src=float(K[0, 0]))
        e = np.linspace(0.0, 1.0, 33)
        bu = np.concatenate([e * W, e * W, e * 0, e * 0 + W])
        bv = np.concatenate([e * 0, e * 0 + H, e * H, e * H])
        d = np.linalg.solve(K, np.stack([bu, bv, np.ones_like(bu)])).T @ spec.R_tile  # square frame
        reach = np.abs(d[:, :2] / d[:, 2:3]).max()
        return dataclasses.replace(spec, f_c=(S / 2.0 - margin) / reach)

    def _view_ovie_move(self, camera, ego_pose, offset, step=16):
        """(in_spec, missing) of an OVIE move of the whole frame, as _ovie_move_missing for a
        tile. ``missing`` is 1 on a distorted source: the untiled view is the raw frame, which
        a homography of OVIE's pinhole output cannot reproduce."""
        K, project, _fov = self._source_lens(camera)
        if project is not None:
            return None, 1.0
        in_spec = self._view_ovie_input_spec(camera)
        W, H = camera.metadata.width, camera.metadata.height
        uu, vv = np.meshgrid(np.arange(0, W, step) + 0.5, np.arange(0, H, step) + 0.5)
        d = np.linalg.solve(K, np.stack([uu.ravel(), vv.ravel(), np.ones(uu.size)])).T
        eye = np.eye(3)
        missing = (self._ovie_missing_of_rays(camera, ego_pose, offset, in_spec, d, eye)
                   - self._ovie_missing_of_rays(camera, ego_pose, 0.0 * offset, in_spec, d, eye))
        return in_spec, missing

    def _view_ovie_record(self, camera, in_spec, offset, dz, missing, view_hw):
        """_ovie_record for the whole frame resized to ``view_hw`` (H, W): the model warps
        to ``ovie_scale`` x that size and area-averages, as for a tile."""
        k = self.ovie_scale
        W, H = camera.metadata.width, camera.metadata.height
        K, _project, _fov = self._source_lens(camera)
        K_t = np.diag([k * view_hw[1] / W, k * view_hw[0] / H, 1.0]) @ K
        return self._ovie_payload(camera, in_spec, offset, dz, missing, K_t, np.eye(3), clamp_deg=0.0)

    def _ovie_move_missing(self, camera, spec, ego_pose, offset):
        """(in_spec, missing) of an OVIE move of one tile. ``missing`` is the excess over the
        unmoved tile's own: a tile at the extreme of the pitch range can already overhang an
        off-centre principal point (nuScenes' front cy is 491.5 of 900), and that sliver is the
        baseline's too, not the move's. The move is usable when missing <= ovie_max_missing."""
        in_spec = self._ovie_input_spec(camera, spec)
        missing = (self._ovie_missing_fraction(camera, spec, ego_pose, offset, in_spec)
                   - self._ovie_missing_fraction(camera, spec, ego_pose, 0.0 * offset, in_spec))
        return in_spec, missing

    def _ovie_draw_dz(self, height):
        """With prob ``ovie_prob``, ``dz ~ U(ovie_dz_range)`` with its lower end raised so a
        camera ``height`` m above the ground stays ``ovie_min_cam_height`` above it (uniform on
        the clipped range = rejection sampling on the full one); None = no move.
        With ``ovie_height_range``, the target height is drawn there instead and
        ``dz = h - height``."""
        if self.ovie_prob <= 0 or float(torch.rand(1)[0]) >= self.ovie_prob:
            return None
        return self._ovie_dz_for(height)

    def _ovie_dz_for(self, height):
        """The dz of a move that has fired (see _ovie_draw_dz), for a camera ``height`` m above
        the ground; None when no move keeps it ``ovie_min_cam_height`` above it."""
        if self.ovie_height_range is not None:
            lo, hi = self.ovie_height_range
            return lo + (hi - lo) * float(torch.rand(1)[0]) - height
        lo, hi = self.ovie_dz_range
        lo = max(lo, self.ovie_min_cam_height - height)
        if lo > hi:
            return None
        return lo + (hi - lo) * float(torch.rand(1)[0])

    @staticmethod
    def _camera_height(camera, ego_pose):
        """Camera centre height in the (ground-level, rear_axle) ego frame."""
        R_ego, t_ego = ego_pose.rotation_matrix, ego_pose.array[:3]
        return float((R_ego.T @ (camera.camera_to_global_se3.array[:3] - t_ego))[2])


class Py123dDistill(OvieMoveMixin, ImPcDataset):
    """Tokenizer pretraining dataset on py123d scenes (one random camera per sample).

    ``tiling=True`` (LoRD): the sample is ONE virtual camera of ``tile_patches`` patches at the
    focal ``tiling_focal``, at a random pose inside the source camera's field of view.
    ``tiling=False`` (ablations): the sample is the whole frame, preprocessed as the Table 1
    baselines do (baseline_view_camera), optionally with CoIn3D's focal augmentation
    ``focal_aug_ratio``. The finetuning dataset must be set the same way.
    """

    def __init__(
        self,
        scene_filter=None,
        py123d_data_root=None,
        camera_ids=None,
        lidar_id="lidar_merged",
        tiling=False,
        tiling_focal=None,
        tile_patches=(16, 32),
        tile_min_points=16,
        tile_max_tries=8,
        teacher_tile_scale=1,
        tiling_source_distortion=False,
        ovie_prob=0.0,
        ovie_dz_range=(0.0, 0.0),
        ovie_height_range=None,
        ovie_size=512,
        ovie_min_cam_height=0.3,
        ovie_max_missing=0.02,
        focal_aug_ratio=None,
        **kwargs,
    ):
        super().__init__(**kwargs)
        self.lidar_id = lidar_id

        self.tiling = tiling
        self.tiling_focal = tiling_focal
        self.tile_patches = tuple(tile_patches)
        # A sampled virtual camera is kept when at least tile_min_points LiDAR points survive
        # in it; up to tile_max_tries poses are tried per source camera.
        self.tile_min_points = tile_min_points
        self.tile_max_tries = tile_max_tries
        # Render the virtual cameras through each source camera's lens distortion
        # (source_projection): poses are drawn inside the lens's real field, and the student
        # view, the teacher view and OVIE's input are all rendered through it. The LiDAR pairing
        # and the Plucker rays need nothing: they are those of the virtual camera. It matters
        # where frames are stored distorted (nuPlan, k1 = -0.36: read as a pinhole, a pixel is
        # off its ray by tens of source pixels towards the frame edges).
        self.tiling_source_distortion = bool(tiling_source_distortion)
        # Untiled only: CoIn3D's focal augmentation, a zoom factor U(lo, hi) per camera.
        self.focal_aug_ratio = None if focal_aug_ratio is None else tuple(float(x) for x in focal_aug_ratio)
        assert self.focal_aug_ratio is None or (not tiling and self.phase == "train"), (
            "focal_aug_ratio is a train-time augmentation of the untiled path")
        # Teacher view at k x the student's resolution: the SAME virtual camera (same pose, same
        # FOV) rendered at k * tiling_focal and k * tile_patches, so the frozen teacher sees k x
        # the pixels per degree while the student input is unchanged.
        assert int(teacher_tile_scale) == teacher_tile_scale and teacher_tile_scale >= 1
        self.teacher_tile_scale = int(teacher_tile_scale)
        if self.teacher_tile_scale > 1:
            assert tiling, "teacher_tile_scale > 1 is only implemented for the tiled path"
        if self.tiling:
            assert self.tiling_focal is not None, "tiling=True requires tiling_focal"
            # The virtual camera IS the network input.
            tile_hw = (self.tile_patches[0] * self.patch_size, self.tile_patches[1] * self.patch_size)
            assert tuple(self.im_size) == tile_hw, (
                f"tiling=True requires im_size == tile_patches * patch_size: "
                f"im_size={tuple(self.im_size)} vs {self.tile_patches} * {self.patch_size} = {tile_hw}"
            )

        # Vertical camera move through OVIE (OvieMoveMixin). With prob `ovie_prob` the sample's
        # camera moves by dz ~ U(ovie_dz_range) metres along ego z. Only the geometry is moved
        # here -- the LiDAR pairing, the teacher pairing and the Plucker rays all describe the
        # moved camera. The pixels are made on the GPU: the item carries OVIE's input (an
        # `ovie_size`^2 pinhole at the TEACHER focal, rendered from the unmoved camera) and the
        # pose token's 4x4, and the model replaces the views with OVIE's output warped back.
        # The `images` / `teacher_image` entries meanwhile hold the unmoved views as
        # placeholders of the right shape.
        self._init_ovie(ovie_prob, ovie_dz_range, ovie_size, ovie_min_cam_height,
                        ovie_max_missing, self.teacher_tile_scale, "rear_axle",
                        ovie_height_range=ovie_height_range)

        self.scenes = build_py123d_scenes(scene_filter, phase=self.phase, data_root=py123d_data_root)
        # Camera names are per SOURCE DATASET (see scene_sources).
        # Tiled, f-theta cameras (NCore's are all f-theta) are admitted: every virtual camera is
        # a pinhole rendered through the source lens (_source_lens).
        self._scene_source, first_of_source = scene_sources(self.scenes)
        self._camera_lists = {
            source: resolve_pinhole_camera_names(self.scenes[i], camera_ids, allow_ftheta=self.tiling)
            for source, i in first_of_source.items()
        }

        # Per-item state shared between load_pc / map_pc_to_image / get_cam_emb
        # within a single __getitem__ call (one item at a time per worker).
        self._item_ctx = {}

    def __len__(self):
        return len(self.scenes)

    def load_pc(self, index):
        """Load the LiDAR sweep of the anchor frame as (N, 3) [x, y, z] in the ego frame."""
        scene = self.scenes[index]
        lidar = scene.get_lidar_at_iteration(0, self.lidar_id)
        assert lidar is not None, f"No lidar '{self.lidar_id}' at scene index {index}"

        # Ego state (vehicle pose + calibration) nearest the lidar timestamp.
        ego_state = scene.get_ego_state_se3_at_timestamp(lidar.timestamp, criteria="nearest")
        if ego_state is None:
            ego_state = scene.get_ego_state_se3_at_iteration(0)
        assert ego_state is not None
        ego_pose, ego_to_imu = resolve_ego_pose(ego_state)

        # Points are stored in the IMU frame; re-express them in the ego frame.
        xyz = lidar.point_cloud_3d.astype(np.float32)
        xyz = abs_to_rel_points_3d_array(ego_to_imu, xyz.astype(np.float64)).astype(np.float32)
        self._item_ctx = {"ego_pose": ego_pose}
        return xyz

    def _sample_tile_spec(self, camera):
        """One virtual camera of the configured grid/focal, at a pose sampled inside the source FOV.

        Yaw is drawn first and pitch's range depends on it: the usable pitch narrows off-axis as
        tan(phi_max) = tan(beta) cos(psi), so drawing the two independently over the full
        rectangle would put a view's CORNERS outside the frame even when its centre is inside.
        """
        K, _project, fov = self._source_lens(camera)
        f_src = float(K[0, 0])
        W_src, H_src = camera.metadata.width, camera.metadata.height
        spec = free_tile_spec(
            self.tiling_focal, self.tile_patches[1], self.tile_patches[0],
            0.0, 0.0, f_src, patch_size=self.patch_size,
        )

        if fov is None:
            fov_h, half_v = hfov_deg(f_src, W_src), hfov_deg(f_src, H_src) / 2.0
        else:  # the lens's real field; symmetric pitch draw, so the tighter vertical side
            fov_h, half_v = fov[0], min(fov[1])
        psi_max = max(0.0, fov_h / 2.0 - spec.t_h_deg)
        psi = float((2 * torch.rand(1).item() - 1) * psi_max)
        beta = math.radians(half_v)
        phi_lim = math.degrees(math.atan(math.tan(beta) * math.cos(math.radians(psi))))
        phi_max = max(0.0, phi_lim - spec.t_v_deg)
        phi = float((2 * torch.rand(1).item() - 1) * phi_max)
        return dataclasses.replace(spec, psi_deg=psi, phi_deg=phi)

    def _n_points_kept_after_crop(self, pc):
        """How many points are guaranteed to survive ``crop_to_fov`` under ANY z-rotation.

        The inscribed circle of the fov_xyz box in xy, plus the box's own z bounds. See the
        call site for why the circle rather than the rectangle. A rig shift of up to
        ``rig_shift_m`` follows the rotation, so the circle shrinks by that radius.
        """
        lo, hi = self.fov_xyz[0], self.fov_xyz[1]
        r_in = min(hi[0] - lo[0], hi[1] - lo[1]) / 2.0 - self.rig_shift_m
        xy = pc[:, :2].astype(np.float64)
        keep = (xy[:, 0] ** 2 + xy[:, 1] ** 2) <= r_in * r_in
        keep &= (pc[:, 2] >= lo[2]) & (pc[:, 2] <= hi[2])
        return int(keep.sum())

    def _map_pc_to_tile(self, pc, camera, ego_pose, min_dist):
        """Try tile poses on one camera until enough lidar points land in the tile.

        Returns ``(pc_cam, matching_pixels, tile_camera, tile_image)`` or ``None``. The pixels
        are in TILE coordinates, and the tile is rendered at exactly ``im_size``, so the resize
        in ImPcDataset.__getitem__ is a no-op and its pairing rescale is 1.0.
        """
        offset = self._sample_ovie_offset(camera, ego_pose)
        # An OVIE move that finds no usable tile pose falls back to the unmoved camera rather
        # than to another camera, so the move never changes which camera an item uses.
        for offset in ([offset, None] if offset is not None else [None]):
            got = self._try_tile_poses(pc, camera, ego_pose, min_dist, offset)
            if got is not None:
                return got
        return None

    def _try_tile_poses(self, pc, camera, ego_pose, min_dist, offset):
        for _ in range(self.tile_max_tries):
            spec = self._sample_tile_spec(camera)
            in_spec = None
            if offset is not None:
                in_spec, missing = self._ovie_move_missing(camera, spec, ego_pose, offset)
                if missing > self.ovie_max_missing:
                    continue
                self._item_ctx["ovie_missing"] = missing
                self._item_ctx["ovie_tile_spec"] = spec  # diagnostics only
            tile_camera = _build_tile_camera(camera, spec)
            if offset is not None:
                tile_camera = _translate_camera(tile_camera, offset)
            pc_cam, matching_pixels = map_pc_to_camera_py123d(pc, ego_pose, tile_camera, min_dist)
            if matching_pixels.shape[0] < self.tile_min_points:
                continue
            # Enough points VISIBLE in the view is not enough: ImPcDataset.__getitem__ crops to
            # fov_xyz afterwards, and bev_projection_for_loss fails on an empty cloud. So the
            # points are counted inside the inscribed circle of the fov_xyz box (and its z
            # bounds), the region that survives the crop whatever rig rotation is drawn in
            # between.
            if self._n_points_kept_after_crop(pc_cam) < self.tile_min_points:
                continue
            K_src, project, _fov = self._source_lens(camera)
            tile_im, _valid = render_tiles(camera.image, K_src, [spec], project=project)[0]
            if offset is not None:
                self._render_ovie_input(camera, spec, in_spec, offset)
            if self.teacher_tile_scale > 1:
                self._render_teacher_tile(pc_cam, camera, ego_pose, spec, min_dist, offset=offset)
            return pc_cam, matching_pixels, tile_camera, tile_im
        return None

    def _sample_ovie_offset(self, camera, ego_pose):
        """With prob ``ovie_prob``, the (3,) global offset ``dz * ego_up`` of an OVIE move
        (see _ovie_draw_dz). ``up`` is ego z in the global frame, not global z: the ego frame
        is the one whose ground the move must keep the camera above. ``None`` = no move.
        """
        dz = self._ovie_draw_dz(self._camera_height(camera, ego_pose))
        if dz is None:
            return None
        self._item_ctx["ovie_dz"] = dz
        return dz * ego_pose.rotation_matrix[:, 2]

    def _map_pc_to_moved_view(self, pc, camera, ego_pose, min_dist):
        """Untiled OVIE move: ``(pc_cam, matching_pixels, moved_camera)`` of the frame seen
        from the camera moved by the drawn offset, with OVIE's record in ``_item_ctx["ovie"]``;
        None when no move is drawn, the move needs content the frame lacks (see
        _view_ovie_move), or no point is visible from the moved camera. The image stays the
        unmoved frame, a placeholder the model replaces with OVIE's render warped onto it."""
        offset = self._sample_ovie_offset(camera, ego_pose)
        if offset is None:
            return None
        in_spec, missing = self._view_ovie_move(camera, ego_pose, offset)
        if missing > self.ovie_max_missing:
            return None
        moved = _translate_camera(camera, offset)
        pc_cam, matching_pixels = map_pc_to_camera_py123d(pc, ego_pose, moved, min_dist)
        if matching_pixels.shape[0] == 0:
            return None
        self._item_ctx["ovie"] = self._view_ovie_record(
            camera, in_spec, offset, self._item_ctx["ovie_dz"], missing, tuple(self.im_size))
        return pc_cam, matching_pixels, moved

    def _render_ovie_input(self, camera, spec, in_spec, offset):
        self._item_ctx["ovie"] = self._ovie_record(
            camera, spec, in_spec, offset, self._item_ctx["ovie_dz"], self._item_ctx["ovie_missing"])

    def _render_teacher_tile(self, pc_cam, camera, ego_pose, spec, min_dist, offset=None):
        """The student's tile at k x the focal and size, plus the pixels of the same points in it.

        K_teacher = k * K_student exactly (the principal point is the tile centre), so a point's
        teacher pixel is k x its student pixel and every point inside the student tile is inside
        the teacher one: the projection below keeps all of ``pc_cam``, row-aligned with the
        student pairing, which is what lets ImPcDataset.__getitem__ filter both with one index.

        Upsampling is allowed here, unlike for the student's view: at k = 2 the teacher focal
        can exceed a source camera's (nuScenes' CAM_BACK, 809), which only spends teacher
        compute on interpolated pixels.

        ``offset`` moves the teacher camera with the student's (the OVIE move), so the pairing
        indexes the moved view; the image stays the unmoved tile, a placeholder the model
        replaces with OVIE's render.
        """
        k = self.teacher_tile_scale
        t_spec = dataclasses.replace(
            spec, f_c=spec.f_c * k, n_w=spec.n_w * k, n_h=spec.n_h * k,
            W_t=spec.W_t * k, H_t=spec.H_t * k,
            f_c_y=None if spec.f_c_y is None else spec.f_c_y * k,
        )
        t_camera = _build_tile_camera(camera, t_spec)
        if offset is not None:
            t_camera = _translate_camera(t_camera, offset)
        _, t_pixels, mask = map_pc_to_camera_py123d(
            pc_cam, ego_pose, t_camera, min_dist, return_mask=True)
        assert mask.all(), "teacher tile lost points the student tile kept"
        K_src, project, _fov = self._source_lens(camera)
        t_im, _valid = render_tiles(camera.image, K_src, [t_spec], allow_upsample=True,
                                    project=project)[0]
        self._item_ctx["teacher_image"] = torch.from_numpy(t_im.transpose(2, 0, 1).copy())[None]
        self._item_ctx["pairing_images_teacher"] = t_pixels

    def map_pc_to_image(self, pc, index, min_dist=1.0):
        scene = self.scenes[index]
        ego_pose = self._item_ctx["ego_pose"]
        self._item_ctx["ovie"] = None

        # Random camera of this scene's own dataset; retry others if missing or without
        # matched points.
        cameras = self._camera_lists[self._scene_source[index]]
        order = torch.randperm(len(cameras)).tolist()
        for i in order:
            camera_name = cameras[i]
            camera = scene.get_camera_at_iteration(0, camera_name)
            if camera is None:
                continue

            if self.tiling:
                # The virtual camera IS the sample.
                got = self._map_pc_to_tile(pc, camera, ego_pose, min_dist)
                if got is None:
                    continue
                pc_cam, matching_pixels, tile_camera, tile_im = got
                self._item_ctx[camera_name] = tile_camera
                return pc_cam, [tile_im], matching_pixels, camera_name

            # Untiled: the whole frame, as the baselines read it (+ focal augmentation).
            camera, box = baseline_view_camera(
                camera, baseline_view_hw(camera.metadata.width, camera.metadata.height,
                                         self.im_size, self.patch_size),
                draw_focal_ratio(self.focal_aug_ratio))

            def in_box(pc_cam, matching_pixels):
                # points landing on the zoom-out border / padding pair with no source pixel
                r, c = matching_pixels[:, 1], matching_pixels[:, 2]
                keep = (r >= box[0]) & (r < box[1]) & (c >= box[2]) & (c < box[3])
                return pc_cam[keep], matching_pixels[keep]

            pc_cam, matching_pixels = in_box(*map_pc_to_camera_py123d(pc, ego_pose, camera, min_dist))
            if matching_pixels.shape[0] == 0:
                continue

            # OVIE move of the whole frame, drawn once the camera is chosen so the move never
            # changes which camera an item uses; a rejected move leaves it unmoved.
            moved = self._map_pc_to_moved_view(pc, camera, ego_pose, min_dist)
            if moved is not None:
                moved_pc, moved_pixels = in_box(moved[0], moved[1])
                if moved_pixels.shape[0] > 0:
                    self._item_ctx[camera_name] = moved[2]
                    return moved_pc, [camera.image], moved_pixels, camera_name
                self._item_ctx["ovie"] = None   # every moved point on the border: unmoved

            self._item_ctx[camera_name] = camera
            return pc_cam, [camera.image], matching_pixels, camera_name
        raise RuntimeError(f"No camera with matched lidar points at scene index {index}")

    def get_cam_emb(self, index, im_shape_orig, im_shape_resized, camera_name, rot=np.eye(2),
                    shift=None):
        return get_plucker_emb_py123d(
            self._item_ctx[camera_name], self._item_ctx["ego_pose"], im_shape_resized,
            self.patch_size, rot, shift)


class Py123dBEVVehicles(OvieMoveMixin, BEVDataset):
    """BEV vehicle segmentation on py123d scenes, labels from box detections.

    ``tiling=True`` (LoRD): every camera is rendered as a fixed grid of virtual cameras, each of
    exactly ``tile_patches`` patches at the focal ``tiling_focal``; their number (not their
    size) absorbs a camera's field of view. A training item draws ``num_camera`` cameras and
    ``tiles_per_camera`` virtual cameras of each; validation renders all of them.
    ``tiling=False`` (ablations): whole frames, preprocessed as the Table 1 baselines do
    (baseline_view_camera), optionally with CoIn3D's focal augmentation ``focal_aug_ratio``.
    """

    # py123d DefaultBoxDetectionLabel names accepted in configs
    _LABEL_LUT = {label.name.lower(): label for label in DefaultBoxDetectionLabel}

    def __init__(
        self,
        scene_filter=None,
        py123d_data_root=None,
        camera_ids=None,
        vehicle_labels=("vehicle",),
        tiling=False,
        tiling_focal=None,
        tile_patches=(16, 32),
        tiles_per_camera=None,
        tiling_source_distortion=False,
        untiled_rectify=False,
        focal_aug_ratio=None,
        ovie_prob=0.0,
        ovie_dz_range=(0.0, 0.0),
        ovie_height_range=None,
        ovie_size=512,
        ovie_min_cam_height=0.3,
        ovie_max_missing=0.02,
        ovie_scale=2,
        visibility_mask=None,
        **kwargs,
    ):
        super().__init__(**kwargs)
        # Evaluation region: a .npz of per-sample masks of the BEV cells inside the cameras'
        # field of view (mask k is this dataset's index k). At val, the other cells are labelled
        # ignore (255), so the IoU counts only the visible cells.
        self.visibility_mask = visibility_mask
        self._visible = None
        self.vehicle_labels = {self._LABEL_LUT[name.lower()] for name in vehicle_labels}

        self.tiling = tiling
        self.tiling_focal = tiling_focal
        self.tile_patches = tuple(tile_patches)
        # Train phase only: `num_camera` random cameras per item (all when None), and
        # `tiles_per_camera` random virtual cameras from each one's grid. The row count is
        # num_camera * tiles_per_camera on every item, whatever the cameras' intrinsics, and
        # every drawn camera is represented by the same number of views.
        self.tiles_per_camera = tiles_per_camera
        # Render the virtual cameras through each source camera's lens distortion (see
        # source_projection); it matters where frames are stored distorted (nuPlan, k1 = -0.36).
        # F-theta sources (NCore) always go through their own model.
        self.tiling_source_distortion = bool(tiling_source_distortion)
        # Untiled path: read a source that is not an ideal pinhole as one, as the Table 1
        # baselines do -- f-theta (NCore) rectified, a distorted pinhole undistorted where
        # tiling_source_distortion says its lens is modelled.
        self.untiled_rectify = bool(untiled_rectify)
        assert not (self.untiled_rectify and tiling), "untiled_rectify is for the untiled path"
        self._rectify_maps = {}
        # Untiled path, train only: CoIn3D's focal augmentation, a zoom factor U(lo, hi) per camera.
        self.focal_aug_ratio = None if focal_aug_ratio is None else tuple(float(x) for x in focal_aug_ratio)
        assert self.focal_aug_ratio is None or (not tiling and self.phase == "train"), (
            "focal_aug_ratio is a train-time augmentation of the untiled path")
        if self.tiling:
            assert self.tiling_focal is not None, "tiling=True requires tiling_focal"
            # The virtual camera IS the network input, so im_size must be its grid exactly.
            # Otherwise get_cam_emb rescales its intrinsics onto a patch grid the images were
            # never rendered at, and the Plucker rays silently stop matching the pixels.
            tile_hw = (self.tile_patches[0] * self.patch_size, self.tile_patches[1] * self.patch_size)
            assert tuple(self.im_size) == tile_hw, (
                f"tiling=True requires im_size == tile_patches * patch_size: im_size={tuple(self.im_size)} "
                f"vs tile_patches={self.tile_patches} * {self.patch_size} = {tile_hw}"
            )

        self.scenes = build_py123d_scenes(
            scene_filter,
            phase=self.phase,
            data_root=py123d_data_root,
            required_modalities=["ego_state_se3", "camera:any", "box_detections_se3"],
        )
        # One camera list, one layout of virtual cameras and one row-key list PER SOURCE
        # DATASET (see scene_sources).
        self._scene_source, first_of_source = scene_sources(self.scenes)
        # F-theta cameras need a pinhole rendering of them: virtual cameras, or untiled_rectify.
        self._camera_lists = {
            source: resolve_pinhole_camera_names(
                self.scenes[i], camera_ids, allow_ftheta=self.tiling or self.untiled_rectify)
            for source, i in first_of_source.items()
        }

        # Untiled: each camera's input shape, decided once per source (baseline_view_hw) from
        # the scene its camera list was resolved from. Not every log carries every camera, and a
        # missing frame still needs its (zero) image of the right shape.
        self._view_hw = {}
        if not self.tiling:
            for source, i in first_of_source.items():
                metas = self.scenes[i].get_camera_metadatas()
                for cam in self._camera_lists[source]:
                    m = metas[CameraID.from_arbitrary(cam)]
                    self._view_hw[(source, cam)] = baseline_view_hw(
                        m.width, m.height, self.im_size, self.patch_size)

        self._tile_layouts, self._row_keys_by_source = {}, {}
        if self.tiling:
            for source, cams in self._camera_lists.items():
                # Batching needs a row count that is constant across the items of a batch: every
                # camera on every item, unless tiles_per_camera fixes the row count by itself.
                assert self.num_camera is None or self.num_camera == len(cams) or (
                    self.tiles_per_camera is not None and 0 < self.num_camera <= len(cams)), (
                    "tiling=True requires num_camera=None (use every camera every item) unless "
                    f"tiles_per_camera is set; got num_camera={self.num_camera} over "
                    f"{len(cams)} cameras on {source}"
                )
                layout = self._build_tile_layout(first_of_source[source], cams)
                if self.tiles_per_camera is not None:
                    short = {c: len(t) for c, t in layout.items() if len(t) < self.tiles_per_camera}
                    assert not short, (
                        f"tiles_per_camera={self.tiles_per_camera} exceeds the tile grid of "
                        f"{source} cameras {short}")
                self._tile_layouts[source] = layout
                self._row_keys_by_source[source] = [
                    (cam_name, i)
                    for cam_name in cams
                    for i in range(len(layout[cam_name]))
                ]
        elif self.num_camera is not None:
            assert 0 < self.num_camera <= min(len(c) for c in self._camera_lists.values())
        assert self.tiling or self.tiles_per_camera is None, "tiles_per_camera requires tiling=True"

        # Vertical rig move through OVIE (see OvieMoveMixin): with prob `ovie_prob` per ITEM the
        # whole rig moves by one dz ~ U(ovie_dz_range) along ego z, and every view whose moved
        # version the source frame can supply (missing content <= ovie_max_missing) gets a
        # moved camera -- rays and box visibility -- plus an OVIE record; a view that cannot
        # stays unmoved (its pixels and rays still agree). The box labels do not depend on
        # camera height, so they are untouched. OVIE's input is rendered at ovie_scale x the
        # view's focal and the model area-averages the warped output back, as pretraining does
        # through its teacher view.
        self._init_ovie(ovie_prob, ovie_dz_range, ovie_size, ovie_min_cam_height,
                        ovie_max_missing, ovie_scale, "rear_axle",
                        ovie_height_range=ovie_height_range)

        # BEV grid quantization for box rasterization
        xbound = [
            self.fov_xyz[0][0],
            self.fov_xyz[1][0],
            (self.fov_xyz[1][0] - self.fov_xyz[0][0]) / self.bev_grid[0],
        ]
        ybound = [
            self.fov_xyz[0][1],
            self.fov_xyz[1][1],
            (self.fov_xyz[1][1] - self.fov_xyz[0][1]) / self.bev_grid[1],
        ]
        dx, bx, nx = gen_dx_bx(xbound, ybound)
        self.dx, self.bx, self.nx = dx.numpy(), bx.numpy(), nx.numpy()

        # Per-item cache: Camera objects + ego pose shared between load_images,
        # get_bev_map_from_boxes and get_cam_emb within one __getitem__ call.
        self._item_ctx = {}

    def __len__(self):
        return len(self.scenes)

    def __getitems__(self, indices):
        """Build a batch (the DataLoader calls this instead of per-index __getitem__): its
        items must come from one source dataset when their row count depends on the source,
        since the rows could not be stacked otherwise."""
        sources = {self._scene_source[i] for i in indices}
        if self._row_count_is_source_dependent and len(sources) > 1:
            raise AssertionError(
                f"batch mixes source datasets {sorted(sources)} while an item's row count "
                "depends on its source, so the rows cannot be stacked: use one source dataset "
                "per run, or give every item the same row count (num_camera, and "
                "tiles_per_camera when tiling)."
            )
        return [self[index] for index in indices]

    @property
    def _row_count_is_source_dependent(self):
        """Whether an item's row count changes with which dataset it came from.

          untiled, num_camera=k     k rows on every dataset -> independent
          untiled, num_camera=None  one row per camera -> depends (nuScenes 6, WOD 5)
          tiled                     every virtual camera of every camera -> depends, unless
                                    num_camera and tiles_per_camera fix it (train phase only)
        """
        if self.tiling:
            fixed = self.tiles_per_camera is not None and self.num_camera is not None
            return not (fixed and self.phase == "train")
        return self.num_camera is None

    def _cameras_for(self, index):
        """Every camera of this sample's source dataset."""
        return self._camera_lists[self._scene_source[index]]

    def _active_row_keys(self, index):
        """The (camera, tile index) rows this item renders: at train with tiles_per_camera,
        num_camera cameras then tiles_per_camera virtual cameras of each, drawn per item;
        otherwise every virtual camera of every camera."""
        source = self._scene_source[index]
        if self.tiles_per_camera is not None and self.phase == "train":
            layout = self._tile_layouts[source]
            cams = self._cameras_for(index)
            n_cam = len(cams) if self.num_camera is None else self.num_camera
            rows = []
            for c in sorted(torch.randperm(len(cams))[:n_cam].tolist()):
                cam = cams[c]
                tiles = torch.randperm(len(layout[cam]))[: self.tiles_per_camera].tolist()
                rows += [(cam, t) for t in sorted(tiles)]
            return rows
        return self._row_keys_by_source[source]

    def _build_tile_layout(self, scene_index, cameras):
        """{camera_name: [TileSpec, ...]}, resolved once per source from its first scene.

        The layout is a function of a camera's (focal, resolution, lens); py123d calibrations
        vary per log, but not enough to change it. Resolving it once per source also gives
        every item of that source the same row count, which batching needs.
        """
        metas = self.scenes[scene_index].get_camera_metadatas()
        layout = {}
        for cam_name in cameras:
            meta = metas[CameraID.from_arbitrary(cam_name)]
            K, _project, fov = source_projection(meta, self.tiling_source_distortion)
            layout[cam_name] = fixed_grid_tile_specs(
                f_src=float(K[0, 0]),
                W_src=meta.width,
                H_src=meta.height,
                n_w=self.tile_patches[1],
                n_h=self.tile_patches[0],
                f_c=self.tiling_focal,
                patch_size=self.patch_size,
                fov_deg=fov,
            )
        return layout


    def load_images(self, index):
        scene = self.scenes[index]
        ego_state = scene.get_ego_state_se3_at_iteration(0)
        assert ego_state is not None
        ego_pose, _ = resolve_ego_pose(ego_state)
        self._item_ctx = {"ego_pose": ego_pose}

        cv2.setNumThreads(0)

        # This sample's own cameras and layout of virtual cameras (per source dataset).
        cameras = self._cameras_for(index)
        tile_layout = self._tile_layouts.get(self._scene_source[index])

        if not self.tiling:
            # Choose which cameras to load
            if self.num_camera is not None:
                camera_list = [
                    cameras[i]
                    for i in torch.randperm(len(cameras))[: self.num_camera]
                ]
            else:
                camera_list = cameras

            # uint8 end to end (missing frames stay zero/black); normalized to [0, 1] on GPU.
            views = []
            im_shape_orig = None
            # OVIE: one rig move per item as on the tiled path below; a camera whose whole
            # moved frame the source cannot supply stays unmoved (OvieMoveMixin, untiled).
            ovie_move, ovie_dz = self._draw_rig_ovie()

            for row, camera_name in enumerate(camera_list):
                camera = scene.get_camera_at_iteration(0, camera_name)
                # The view's shape, from the camera's METADATA so a missing frame still gets
                # the right (zero) shape.
                th, tw = self._view_hw[(self._scene_source[index], camera_name)]
                if camera is None:
                    # Missing frame: zero image; boxes are not filtered by this camera
                    views.append(np.zeros((th, tw, 3), dtype=np.uint8))
                    continue
                if self.untiled_rectify:
                    camera = self._rectified_camera(camera)
                camera, _ = baseline_view_camera(camera, (th, tw), draw_focal_ratio(self.focal_aug_ratio))
                self._item_ctx[camera_name] = camera
                if im_shape_orig is None:
                    im_shape_orig = (camera.image.shape[0], camera.image.shape[1])
                views.append(cv2.resize(camera.image, (tw, th), interpolation=cv2.INTER_LINEAR))
                offset, cam_dz = self._camera_ovie_offset(camera, ego_pose, ovie_move, ovie_dz)
                if offset is not None:
                    in_spec, missing = self._view_ovie_move(camera, ego_pose, offset)
                    if missing <= self.ovie_max_missing:
                        self._item_ctx[camera_name] = _translate_camera(camera, offset)
                        rec = self._view_ovie_record(camera, in_spec, offset, cam_dz, missing, (th, tw))
                        rec["row"], rec["key"] = row, camera_name
                        self._item_ctx["ovie_rows"].append(rec)

            if im_shape_orig is None:
                im_shape_orig = (self.im_size[0], self.im_size[1])

            # One array when every view shares a shape, a list when a rig mixes portrait and
            # landscape cameras (AV2).
            if len({v.shape for v in views}) == 1:
                return np.stack(views), camera_list, im_shape_orig
            return views, camera_list, im_shape_orig

        # Tiled path: one row per (camera, tile index) of `row_keys`.
        target_h = self.tile_patches[0] * self.patch_size
        target_w = self.tile_patches[1] * self.patch_size
        row_keys = self._active_row_keys(index)
        images_array = np.zeros((len(row_keys), target_h, target_w, 3), dtype=np.uint8)
        im_shape_orig = None

        # Group the selected rows by camera: the source frame is decoded once per camera.
        by_camera = {}
        for row, (camera_name, tile_idx) in enumerate(row_keys):
            by_camera.setdefault(camera_name, []).append((row, tile_idx))

        ovie_move, ovie_dz = self._draw_rig_ovie()

        for camera_name, entries in by_camera.items():
            specs = tile_layout[camera_name]
            camera = scene.get_camera_at_iteration(0, camera_name)
            if camera is None:
                # Missing frame: zero tiles for this camera; boxes are not filtered by it
                # (check_box_in_camera looks the row key up in _item_ctx and finds nothing).
                continue
            if im_shape_orig is None:
                im_shape_orig = (camera.image.shape[0], camera.image.shape[1])

            selected = [specs[tile_idx] for _row, tile_idx in entries]
            # Per frame, not from the layout: py123d calibrations vary per log.
            K_src, project, _fov = source_projection(camera.metadata, self.tiling_source_distortion)
            rendered = render_tiles(camera.image, K_src, selected, project=project)
            offset, cam_dz = self._camera_ovie_offset(camera, ego_pose, ovie_move, ovie_dz)
            for (row, tile_idx), spec, (tile_im, _valid) in zip(entries, selected, rendered):
                images_array[row] = tile_im
                tile_camera = _build_tile_camera(camera, spec)
                if offset is not None:
                    in_spec, missing = self._ovie_move_missing(camera, spec, ego_pose, offset)
                    if missing <= self.ovie_max_missing:
                        tile_camera = _translate_camera(tile_camera, offset)
                        rec = self._ovie_record(camera, spec, in_spec, offset, cam_dz, missing)
                        rec["row"], rec["key"] = row, (camera_name, tile_idx)
                        self._item_ctx["ovie_rows"].append(rec)
                self._item_ctx[(camera_name, tile_idx)] = tile_camera

        if im_shape_orig is None:
            im_shape_orig = (target_h, target_w)

        return images_array, row_keys, im_shape_orig

    def _rectified_camera(self, camera):
        """``camera`` as an ideal pinhole at its own resolution, orientation and principal point
        (untiled_rectify): an f-theta lens rectified at the focal that keeps its full horizontal
        FOV (smaller side), a distorted pinhole undistorted with K kept, so this model reads
        each lens as the Table 1 baselines do. The rays and box visibility then come from the
        returned pinhole. An ideal pinhole is returned as is."""
        meta = camera.metadata
        is_ftheta = meta.camera_model == CameraModel.FTHETA
        K_src, project, fov = source_projection(meta, self.tiling_source_distortion)
        if project is None:
            return camera
        W, H = meta.width, meta.height
        # Calibrations vary per log: key the remap on the lens, keep a few.
        key = (W, H, np.asarray(K_src).tobytes(), repr(meta.intrinsics), repr(getattr(meta, "distortion", None)))
        if key not in self._rectify_maps:
            if is_ftheta:
                f = min(K_src[0, 2], W - 1 - K_src[0, 2]) / np.tan(np.radians(fov[0]) / 2.0)
                K = np.array([[f, 0.0, K_src[0, 2]], [0.0, f, K_src[1, 2]], [0.0, 0.0, 1.0]])
            else:
                K = np.asarray(K_src, dtype=np.float64)
            u, v = np.meshgrid(np.arange(W, dtype=np.float64), np.arange(H, dtype=np.float64))
            d = np.stack([(u - K[0, 2]) / K[0, 0], (v - K[1, 2]) / K[1, 1], np.ones_like(u)], -1)
            mx, my, ok = project(d)
            if len(self._rectify_maps) >= 32:
                self._rectify_maps.pop(next(iter(self._rectify_maps)))
            self._rectify_maps[key] = (K, np.where(ok, mx, -1.0).astype(np.float32),
                                       np.where(ok, my, -1.0).astype(np.float32))
        K, mx, my = self._rectify_maps[key]
        image = cv2.remap(camera.image, mx, my, cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT, borderValue=0)
        rect = PinholeCameraMetadata(
            camera_name=meta.camera_name, camera_id=meta.camera_id,
            intrinsics=PinholeIntrinsics.from_camera_matrix(K), distortion=None, width=W, height=H,
            camera_to_imu_se3=meta.camera_to_imu_se3, is_undistorted=True)
        return Camera(metadata=rect, image=image, camera_to_global_se3=camera.camera_to_global_se3,
                      timestamp=camera.timestamp)

    def _draw_rig_ovie(self):
        """``(ovie_move, ovie_dz)``: one OVIE draw per item, the rig moving as a whole (dz
        clipped per camera, _camera_ovie_offset). With ovie_height_range each camera instead
        draws its own absolute height: a rigid lift cannot turn one rig into another whose
        cameras sit at mixed heights (a truck's 1.2 m bumper, 2.1 m mirrors and 3.3 m roof
        cameras). Resets the item's OVIE rows."""
        ovie_dz = None
        ovie_move = False
        self._item_ctx["ovie_rows"] = []
        if self.ovie_prob > 0 and float(torch.rand(1)[0]) < self.ovie_prob:
            ovie_move = True
            if self.ovie_height_range is None:
                lo, hi = self.ovie_dz_range
                ovie_dz = lo + (hi - lo) * float(torch.rand(1)[0])
        return ovie_move, ovie_dz

    def _camera_ovie_offset(self, camera, ego_pose, ovie_move, ovie_dz):
        """``(offset, cam_dz)`` of this camera's part of the item's move; offset None = unmoved.
        A move that would put the camera below ovie_min_cam_height leaves it unmoved, as does
        an f-theta source. A distorted pinhole moves: OVIE's input is rendered through the same
        lens as the tiles (OvieMoveMixin._source_lens), so it is undistorted too."""
        offset = None
        cam_dz = ovie_dz
        if ovie_move and self.ovie_height_range is not None:
            lo, hi = self.ovie_height_range
            cam_dz = (lo + (hi - lo) * float(torch.rand(1)[0])
                      - self._camera_height(camera, ego_pose))
        if cam_dz is not None and camera.metadata.camera_model == CameraModel.PINHOLE and (
                self._camera_height(camera, ego_pose) + cam_dz >= self.ovie_min_cam_height):
            offset = cam_dz * ego_pose.rotation_matrix[:, 2]
        return offset, cam_dz

    def check_box_in_camera(self, corners_global, camera_name):
        """True if any of the 8 box corners projects inside the camera image."""
        camera = self._item_ctx.get(camera_name)
        if camera is None:
            return False
        _, in_fov, _ = camera.project_points_global(corners_global)
        return bool(in_fov.any())

    def get_bev_map_from_boxes(self, index, theta, camera_name, shift=None):
        """The BEV label grid of item ``index``; at val, cells outside ``visibility_mask`` -> 255."""
        img = self._bev_map_from_boxes(index, theta, camera_name, shift)
        if not self.visibility_mask or self.phase == "train":
            return img
        if self._visible is None:   # loaded lazily, once per worker: {log name: packed (H, W/8) mask}
            z = np.load(self.visibility_mask)
            self._visible = dict(zip(z["log_names"].tolist(), z["visible"]))
        log_name = self.scenes[index].log_name
        assert log_name in self._visible, f"{self.visibility_mask} has no mask for log {log_name}"
        visible = np.unpackbits(self._visible[log_name], axis=-1, count=img.shape[1]).astype(bool)
        img = img.copy()
        img[~visible] = 255
        return img

    def _bev_map_from_boxes(self, index, theta, camera_name, shift=None):
        """Vehicle footprints rasterized in the augmented ego frame, p -> p @ rot(theta) + shift
        (the rig rotation + shift of BEVDataset.__getitem__). Visibility is tested on the
        item's (possibly OVIE-moved) cameras in the global frame, which neither touches.
        ``camera_name``: the row keys of the item's views."""
        shift = np.zeros(2) if shift is None else np.asarray(shift, dtype=np.float64)
        scene = self.scenes[index]
        ego_pose = self._item_ctx["ego_pose"]

        img = np.zeros((self.nx[0], self.nx[1]), dtype="float")
        rot = np.array(
            [
                [np.cos(theta), np.sin(theta)],
                [-np.sin(theta), np.cos(theta)],
            ]
        )
        detections = scene.get_box_detections_se3_at_iteration(0)
        if detections is None:
            return img
        for det in detections:
            if det.attributes.default_label not in self.vehicle_labels:
                continue
            corners_global = det.bounding_box_se3.corners_array  # (8, 3), global frame
            if self.phase == "train":
                ok = False
                for c in camera_name:
                    ok |= self.check_box_in_camera(corners_global, c)
                if not ok:
                    continue
            # Footprint: bottom 4 corners, global -> ego frame
            corners_ego = abs_to_rel_points_3d_array(ego_pose, corners_global[:4])
            pts = corners_ego[:, :2] @ rot + shift
            pts = np.round((pts - self.bx[:2] + self.dx[:2] / 2.0) / self.dx[:2]).astype(np.int32)
            pts = pts[:, (1, 0)]
            cv2.fillPoly(img, [pts], 1.0)
        return img

    def get_cam_emb(self, index, im_shape_orig, im_shape_resized, camera_name, rot=np.eye(2),
                    shift=None):
        camera = self._item_ctx.get(camera_name)
        if camera is None:
            # Missing camera frame: zero embedding matching the zero image
            H, W = im_shape_resized
            return np.zeros((6, H // self.patch_size, W // self.patch_size), dtype=np.float32)
        return get_plucker_emb_py123d(
            camera, self._item_ctx["ego_pose"], im_shape_resized, self.patch_size, rot, shift)
