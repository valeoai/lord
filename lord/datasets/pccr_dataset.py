"""PCCR (Plentiful CARLA Camera Rigs) 3D object detection dataset.

Reads the rig info pkls with plain pickle and produces the input format of the scene
tokenizer: every camera re-rendered as virtual cameras (uint8 images) plus their Plucker ray
maps at patch resolution, together with GT boxes / labels for the detection head.

Conventions (must stay in sync with tokenizer pretraining):
- Everything is expressed in the EGO frame (rear axle, on the ground), which is common to all
  rigs; the LiDAR frame moves with the sensor mount (1.5-4.8 m high).
- The Plucker map is computed at patch resolution (H/patch, W/patch) with intrinsics rescaled
  to that grid, pixel centers at +0.5.
- GT boxes are taken from ``info["ann_infos"]`` (ego frame, valid_flag-filtered,
  gravity-center z, dims (l, w, h), yaw about +z).
"""

import os
import pickle
import random
from collections import defaultdict
from types import SimpleNamespace

import cv2
import dataclasses

import numpy as np
import torch
from pyquaternion import Quaternion
from torch.utils.data import Dataset, Sampler

from lord.geometry.tiling import fixed_grid_tile_specs
from lord.geometry.virtual_pinhole import render_tiles

from .py123d_dataset import OvieMoveMixin

# Every PCCR rig renders 1280x720; the rigs differ in focal length, camera count and mounts.
PCCR_NATIVE_HW = (720, 1280)

PCCR_CLASSES = (
    "car",
    "truck",
    "bus",
    "bicycle",
    "motorcycle",
    "adult",
    "child",
    "traffic_sign",
    "traffic_light",
)


def plucker_ray_map(K_orig, im_shape_orig, grid_hw, R_cam2out, t_cam2out):
    """Plucker ray map (6, h, w) for a camera, in the frame of (R, t)_cam2out.

    Intrinsics are rescaled from the original image shape to the (patch-resolution) grid,
    rays go through pixel centers, moments are m = o x d.
    """
    h, w = grid_hw
    H_orig, W_orig = im_shape_orig

    K = np.asarray(K_orig, dtype=np.float64).copy()
    K[0, :] *= w / W_orig
    K[1, :] *= h / H_orig

    pos_y, pos_x = np.meshgrid(np.arange(h) + 0.5, np.arange(w) + 0.5)
    pos_shape = pos_x.shape
    pixels = np.stack(
        [pos_x.reshape(-1), pos_y.reshape(-1), np.ones(pos_x.size)], axis=0)

    directions_cam = np.linalg.inv(K) @ pixels
    directions_cam /= np.linalg.norm(directions_cam, axis=0, keepdims=True)

    directions_out = R_cam2out @ directions_cam  # (3, N)
    origin_out = np.asarray(t_cam2out, dtype=np.float64)  # (3,)

    moments = np.cross(
        origin_out[None, :].repeat(directions_out.shape[1], axis=0),
        directions_out.T)

    plucker = np.concatenate([directions_out.T, moments], axis=1)  # (N, 6)
    rays = plucker.reshape(pos_shape[0], pos_shape[1], 6).transpose(2, 1, 0)
    return rays


def sensor2ego(cam_info, lidar2ego_rotation, lidar2ego_translation):
    """Compose sensor->lidar->ego into a single (R, t) camera->ego transform."""
    R_s2l = np.asarray(cam_info["sensor2lidar_rotation"], dtype=np.float64)
    t_s2l = np.asarray(cam_info["sensor2lidar_translation"], dtype=np.float64)
    R_l2e = Quaternion(lidar2ego_rotation).rotation_matrix
    t_l2e = np.asarray(lidar2ego_translation, dtype=np.float64)
    return R_l2e @ R_s2l, R_l2e @ t_s2l + t_l2e


def sample_bev_aug(cfg, rng):
    """Draw one global BEV transform.

    Returns (O (3,3) orthogonal, scale, flip_x, flip_y, yaw); BEVDet bda semantics.
    """
    yaw = np.deg2rad(rng.uniform(*cfg["rot_lim"]))
    scale = rng.uniform(*cfg["scale_lim"])
    flip_x = rng.random() < cfg["flip_dx_ratio"]
    flip_y = rng.random() < cfg["flip_dy_ratio"]
    c, s = np.cos(yaw), np.sin(yaw)
    O = np.array([[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]])
    if flip_x:
        O = np.diag([-1.0, 1.0, 1.0]) @ O
    if flip_y:
        O = np.diag([1.0, -1.0, 1.0]) @ O
    return O, scale, flip_x, flip_y, yaw


def ovie_view(image, K, R, t, image_wh):
    """A PCCR camera in the duck type OvieMoveMixin reads off a py123d camera.

    ``camera_to_global_se3`` is the camera -> ego transform: the mixin's "global" frame is the
    ego frame here, and its ``ego_pose`` the identity (``OVIE_EGO``). PCCR is an ideal pinhole
    (no distortion), so ``K`` alone describes the source; PCCROvieMixin._source_lens returns it.
    """
    return SimpleNamespace(
        image=image, K=np.asarray(K, dtype=np.float64),
        metadata=SimpleNamespace(width=int(image_wh[0]), height=int(image_wh[1])),
        camera_to_global_se3=SimpleNamespace(rotation_matrix=np.asarray(R, dtype=np.float64),
                                             array=np.asarray(t, dtype=np.float64)))


# The ego frame is the mixin's global frame (see ovie_view).
OVIE_EGO = SimpleNamespace(rotation_matrix=np.eye(3), array=np.zeros(3))


def boxes_in_views(boxes, views, min_depth=0.1):
    """(M,) bool: some corner of each box [x, y, z_center, l, w, h, yaw] projects inside one of
    the ``views`` ``(K, R_cam->ref, t, W, H)`` in front of the camera (as py123d's
    check_box_in_camera does for the nuScenes recipe)."""
    b = np.asarray(boxes, dtype=np.float64)
    c, s = np.cos(b[:, 6]), np.sin(b[:, 6])
    signs = np.array([[sx, sy, sz] for sx in (-.5, .5) for sy in (-.5, .5) for sz in (-.5, .5)])
    local = signs[None] * b[:, None, 3:6]                                    # (M, 8, 3)
    corners = np.stack([c[:, None] * local[..., 0] - s[:, None] * local[..., 1],
                        s[:, None] * local[..., 0] + c[:, None] * local[..., 1],
                        local[..., 2]], -1) + b[:, None, :3]
    seen = np.zeros(len(b), dtype=bool)
    for K, R, t, W, H in views:
        P = (corners - np.asarray(t)) @ np.asarray(R)                         # camera frame
        z = P[..., 2]
        with np.errstate(divide="ignore", invalid="ignore"):
            u = K[0, 0] * P[..., 0] / z + K[0, 2]
            v = K[1, 1] * P[..., 1] / z + K[1, 2]
        seen |= ((z > min_depth) & (u >= 0) & (u < W) & (v >= 0) & (v < H)).any(axis=1)
    return seen


class PCCROvieMixin(OvieMoveMixin):
    """OvieMoveMixin on PCCR's ideal-pinhole cameras, described by ovie_view."""

    def _source_lens(self, camera):
        return camera.K, None, None


class PCCRDetDataset(PCCROvieMixin, Dataset):
    """Multi-view PCCR samples in scene-tokenizer input format.

    Every camera is re-rendered as a grid of virtual cameras: rotated pinholes that all have
    the same pixel size (``im_size``) and the same focal (``tile_focal``), and differ only in
    where they point. A rig's focal lengths therefore never reach the model; only the number
    of views changes from rig to rig.

    Several rigs can be concatenated: all rigs cover the same CARLA drives with different
    camera layouts. The view count varies between rigs, and the tokenizer folds views with
    ``rearrange('(b n) t d -> b n t d', n=merge_views)``, which needs one count for the whole
    batch -- so a multi-rig dataset must be paired with :class:`RigBatchSampler`, which keeps
    every batch inside a single rig.

    Args:
        pccr_root: directory holding the rig folders, e.g. ``/.../pccr/data``.
        rigs: a rig name or a list of them. Each locates ``<rig>/<rig>_infos_<split>.pkl``.
        phase: "train" | "val" | "test", passed by ``TokenizerDataModule``. The augmentations
            (BEV aug, rig shift, random views, OVIE move) are training only.
        split: which info pkl to read; defaults to ``phase``. Decoupled so the validation
            dataloader can score the ``test`` split.
        im_size: (H, W) of a virtual camera; both must be multiples of ``patch_size``.
        bev_aug: dict of global BEV augmentation ranges (``rot_lim`` in degrees, ``scale_lim``,
            ``flip_dx_ratio``, ``flip_dy_ratio``) or None. It only transforms the camera
            extrinsics (hence the Plucker rays) and the boxes; no image is resampled.
        tiling_prefilter_k: width of the anti-aliasing blur applied before a virtual camera
            is resampled from the source image (see ``render_tiles``).
        tile_focal: focal of the virtual cameras, in pixels (isotropic).
        tile_clamp_rigs: the rig(s) the detector is trained on. The elevation of the virtual
            cameras' optical axes is clamped to the range these rigs cover (see
            :meth:`_auto_clamp_band`), so a rig with a taller field of view is not rendered at
            pitches the model never saw. Must be the same at training and evaluation.
        num_camera / tiles_per_camera: random views per training item: ``num_camera`` random
            cameras (all when None), then ``tiles_per_camera`` random virtual cameras of each
            one's grid. A box is then supervised only if one of its corners lands in a drawn
            view. Validation uses every virtual camera of every camera.
        rig_shift_m: the whole system -- camera centres and boxes -- is translated in the ego
            x-y plane, uniformly in a disc of this radius, after the BEV aug. Decouples the BEV
            origin from where the rig sits on the vehicle.
        ovie_prob, ovie_*: vertical camera move through OVIE (see ``OvieMoveMixin``). When it
            fires for an item, every camera draws its own move, and each of its virtual cameras
            whose moved view the source frame can supply gets the moved rays plus an OVIE
            record (input, pose, warp) for ``BEVDetection`` to render the moved pixels on the
            GPU. The image in ``views`` is the unmoved one, a placeholder. Boxes do not depend
            on camera height.
    """

    def __init__(
        self,
        pccr_root,
        rigs="R1",
        phase="train",
        split=None,
        im_size=(224, 448),
        patch_size=14,
        bev_aug=None,
        tiling_prefilter_k=0.5,
        tile_focal=549.4,
        tile_clamp_rigs="R1",
        num_camera=None,
        tiles_per_camera=None,
        rig_shift_m=0.0,
        ovie_prob=0.0,
        ovie_dz_range=(0.0, 0.0),
        ovie_height_range=None,
        ovie_size=512,
        ovie_min_cam_height=0.3,
        ovie_max_missing=0.02,
    ):
        super().__init__()
        assert phase in ("train", "val", "test"), phase
        self.pccr_root = pccr_root
        self.rigs = [rigs] if isinstance(rigs, str) else list(rigs)
        self.phase = phase
        self.split = split or phase
        self.im_size = tuple(im_size)
        self.patch_size = patch_size
        assert all(s % patch_size == 0 for s in self.im_size), (
            f"im_size must be multiples of patch_size {patch_size}, got {self.im_size}")
        self.classes = PCCR_CLASSES

        self.tiling_prefilter_k = float(tiling_prefilter_k)
        self.tile_focal = float(tile_focal)
        # A single rig may arrive as a plain string; wrap it before iterating.
        if isinstance(tile_clamp_rigs, str):
            tile_clamp_rigs = [tile_clamp_rigs]
        self._clamp_rigs = [str(r) for r in tile_clamp_rigs]
        self._auto_band = None
        # The layout of the virtual cameras is a pure function of the camera, so it is resolved
        # once per (rig camera, elevation) and reused.
        self._tile_cache = {}

        # Augmentation is a training-only transform, whatever the config says.
        self.bev_aug = bev_aug if (bev_aug and phase == "train") else None
        self._rng = np.random.default_rng()

        self.num_camera = None if num_camera is None else int(num_camera)
        self.tiles_per_camera = None if tiles_per_camera is None else int(tiles_per_camera)
        assert self.num_camera is None or self.tiles_per_camera is not None, (
            "num_camera < all needs tiles_per_camera (the view count must stay constant)")

        self.rig_shift_m = float(rig_shift_m)
        assert self.rig_shift_m == 0 or phase == "train", "rig_shift_m is a training augmentation"

        # OVIE at scale 1: its input is rendered at the focal of the virtual camera. `tiling`
        # is read by OvieMoveMixin: the views are virtual cameras, not whole images.
        self.tiling = True
        self.tile_patches = (self.im_size[0] // patch_size, self.im_size[1] // patch_size)
        self._init_ovie(ovie_prob, ovie_dz_range, ovie_size, ovie_min_cam_height,
                        ovie_max_missing, 1, "rear_axle", ovie_height_range=ovie_height_range)

        # Flat sample index over the (possibly several) rigs.
        self.rig_roots = []
        self.rig_ann_files = []
        self.rig_infos = []
        self.rig_cams = []
        self.samples = []
        for rig_idx, rig in enumerate(self.rigs):
            root = os.path.join(pccr_root, rig)
            ann_file = os.path.join(root, f"{rig}_infos_{self.split}.pkl")
            with open(ann_file, "rb") as f:
                data = pickle.load(f)
            infos = sorted(data["infos"], key=lambda info: info["timestamp"])
            self.rig_roots.append(root)
            self.rig_ann_files.append(ann_file)
            self.rig_infos.append(infos)
            # Camera layout is constant within a rig; fix an ordering once.
            self.rig_cams.append(sorted(infos[0]["cams"].keys()))
            self.samples.extend((rig_idx, i) for i in range(len(infos)))

    # The nuScenes-style evaluation reads `infos` / `data_root` / `ann_file` off the dataset
    # and has no notion of several rigs at once: a dataset that is evaluated holds one rig.
    def _single(self, attr):
        if len(self.rigs) != 1:
            raise ValueError(
                f"{type(self).__name__}.{attr} is single-rig only, but this dataset "
                f"holds {self.rigs}. Multi-rig is for training; evaluate one rig at a time.")
        return 0

    @property
    def data_root(self):
        return self.rig_roots[self._single("data_root")]

    @property
    def ann_file(self):
        return self.rig_ann_files[self._single("ann_file")]

    @property
    def infos(self):
        return self.rig_infos[self._single("infos")]

    def __len__(self):
        return len(self.samples)

    def sample_rig(self, index):
        """Which rig a flat index belongs to -- the key :class:`RigBatchSampler` groups on."""
        return self.samples[index][0]

    def _info(self, index):
        rig_idx, local = self.samples[index]
        return rig_idx, self.rig_infos[rig_idx][local]

    def sample_token(self, index):
        """Globally unique sample id.

        Rigs re-record the same drives, so ``info["token"]`` repeats across them; the rig
        prefix keeps tokens distinct when several are concatenated. Single-rig datasets --
        every dataset the evaluation ever sees -- keep the bare token.
        """
        rig_idx, info = self._info(index)
        return info["token"] if len(self.rigs) == 1 else f"{self.rigs[rig_idx]}/{info['token']}"

    def _load_image(self, cam_info, rig_idx):
        path = cam_info["data_path"]
        if not os.path.isabs(path):
            path = os.path.join(self.rig_roots[rig_idx], path)
        im = cv2.imread(path, cv2.IMREAD_COLOR)
        if im is None:
            raise FileNotFoundError(path)
        cv2.cvtColor(im, cv2.COLOR_BGR2RGB, dst=im)
        return im

    def _normalized_ann_labels(self, info, ann_labels):
        """Recompute ann labels from gt_names in ``self.classes`` order.

        The stored ann_infos labels follow the rig tables' category order
        (motorcycle before bicycle), not the paper's class order.
        """
        ann_labels = np.asarray(ann_labels, dtype=np.int64).reshape(-1)
        names = np.asarray(info["gt_names"])
        if "valid_flag" in info:
            valid_names = names[np.asarray(info["valid_flag"], dtype=bool)]
        else:
            valid_names = names
        if len(valid_names) != len(ann_labels):
            return ann_labels
        return np.array([
            self.classes.index(name) if name in self.classes else -1
            for name in valid_names
        ], dtype=np.int64)

    def get_gt(self, index):
        """(M, 7) boxes [x, y, z_center, l, w, h, yaw] in the ego frame + labels."""
        _, info = self._info(index)
        ann_boxes, ann_labels = info["ann_infos"]
        ann_boxes = np.asarray(ann_boxes, dtype=np.float64).reshape(-1, 9)
        ann_labels = self._normalized_ann_labels(info, ann_labels)
        keep = ann_labels >= 0
        boxes = ann_boxes[keep]
        return boxes[:, :7].astype(np.float32), ann_labels[keep]

    def _build_frame(self, info, aug, rig_idx, shift=None, ovie=False, cams=None, tiles=None):
        """Images + Plucker rays of one frame, as a flat list of views.

        A *view* is one image the tokenizer will encode: one virtual camera.

        ``aug`` is the BEV augmentation, ``shift`` the rig shift (2,) applied after it, ``ovie``
        whether the item's OVIE move fired; the OVIE records go to ``self._ovie_rows`` with
        their view index. ``cams`` restricts the frame to those cameras and ``tiles`` draws that
        many random virtual cameras of each; the drawn views' cameras (unaugmented ego frame)
        go to ``self._views_geom`` for the box filter of __getitem__.

        Returns:
            images: list of (H, W, 3) uint8, pluckers: list of (6, h, w) float32,
            ordered camera-major and tile-major within a camera.
        """
        O, scale, _, _, _ = aug
        shift_3d = np.zeros(3)
        if shift is not None:
            shift_3d[:2] = shift
        self._ovie_rows = []
        self._views_geom = []
        images, pluckers = [], []
        for cam_name in (self.rig_cams[rig_idx] if cams is None else cams):
            cam_info = info["cams"][cam_name]
            R_cam, t_cam = sensor2ego(
                cam_info, info["lidar2ego_rotation"],
                info["lidar2ego_translation"])
            im = self._load_image(cam_info, rig_idx)
            t = scale * (O @ t_cam) + shift_3d

            # OVIE move of this camera.
            offset = view = dz = None
            if ovie:
                dz = self._ovie_dz_for(float(t_cam[2]))
                if dz is not None:
                    offset = np.array([0.0, 0.0, dz])
                    view = ovie_view(im, cam_info["cam_intrinsic"], R_cam, t_cam,
                                     (im.shape[1], im.shape[0]))

            # Elevation of the optical axis in the ego frame, from the same R_cam the Plucker
            # map is built with. Camera convention is +z forward, so the axis is R_cam's third
            # column. Taken before `O`, a BEV yaw/flip that leaves elevation invariant.
            _axis = np.asarray(R_cam, dtype=np.float64)[:, 2]
            cam_elev_deg = float(np.degrees(np.arcsin(
                np.clip(_axis[2] / np.linalg.norm(_axis), -1.0, 1.0))))

            for view_im, spec in self._render_views(
                    im, cam_info["cam_intrinsic"], cam_name, cam_elev_deg, n_tiles=tiles):
                h = view_im.shape[0] // self.patch_size
                w = view_im.shape[1] // self.patch_size
                t_view, t_phys = t, t_cam
                if offset is not None:
                    in_spec, missing = self._ovie_move_missing(view, spec, OVIE_EGO, offset)
                    if missing <= self.ovie_max_missing:
                        rec = self._ovie_record(view, spec, in_spec, offset, dz, missing)
                        rec["row"] = len(images)
                        self._ovie_rows.append(rec)
                        t_phys = t_cam + offset
                        t_view = scale * (O @ t_phys) + shift_3d
                self._views_geom.append(
                    (spec.K_tile, R_cam @ spec.R_tile, t_phys, spec.W_t, spec.H_t))
                images.append(view_im)
                # The rays describe the virtual camera: its own intrinsics at its own
                # resolution, and R_tile right-multiplied because it is a rotation of the
                # camera about its own optical centre. float32: a float64 ray map would reach
                # the model's conv as a double.
                pluckers.append(
                    plucker_ray_map(spec.K_tile, view_im.shape[:2], (h, w),
                                    O @ R_cam @ spec.R_tile, t_view).astype(np.float32))
        return images, pluckers

    def _render_views(self, im, K, cam_name, cam_elev_deg, n_tiles=None):
        """One camera -> the list of ``(image, TileSpec)`` virtual cameras the tokenizer sees.
        ``n_tiles`` renders that many random ones of the camera's grid instead of all of them.
        """
        K_src = np.asarray(K, dtype=np.float64)
        specs = self._specs_for(cam_name, float(K_src[0, 0]), im.shape[1], im.shape[0], cam_elev_deg)
        if n_tiles is not None:
            assert len(specs) >= n_tiles, (
                f"{cam_name}: tiles_per_camera={n_tiles} exceeds its {len(specs)}-tile grid")
            specs = [specs[i] for i in sorted(torch.randperm(len(specs))[:n_tiles].tolist())]
        # Wide cameras are below the focal of the virtual cameras, hence allow_upsample.
        rendered = render_tiles(im, K_src, specs, prefilter_k=self.tiling_prefilter_k,
                                allow_upsample=True)
        return [(tile, spec) for spec, (tile, _) in zip(specs, rendered)]

    def _auto_clamp_band(self, n_h):
        """The absolute-elevation envelope training covered, in degrees.

        Derived from the cameras of ``tile_clamp_rigs``. Per camera, the centre of a virtual
        camera can sit up to ``reach = vFOV/2 - t_v`` away from the camera's own elevation
        ``e`` (``t_v`` is the vertical half-extent of a virtual camera), giving
        ``[e - reach, e + reach]``; the band is the largest SYMMETRIC interval inside the union,
        ``min(|lo|, |hi|)``, since the clamp itself is symmetric about ego-horizontal.

        Calibration is constant within a rig, so frame 0 of each rig answers it; cached.
        """
        if self._auto_band is not None:
            return self._auto_band

        t_v = np.degrees(np.arctan((n_h * self.patch_size) / (2.0 * self.tile_focal)))
        rigs = list(self._clamp_rigs)
        lo_all, hi_all = 0.0, 0.0
        seen = 0
        for rig in rigs:
            info = self._clamp_reference_info(rig)
            if info is None:
                continue
            for cam_name, cam_info in sorted(info["cams"].items()):
                K = np.asarray(cam_info["cam_intrinsic"], dtype=np.float64)
                f_src = float(K[0, 0])
                H_src = int(PCCR_NATIVE_HW[0])
                R_cam, _ = sensor2ego(cam_info, info["lidar2ego_rotation"],
                                      info["lidar2ego_translation"])
                # Same axis convention as the per-frame elevation in _build_frame: +z forward,
                # so the optical axis is column 2 and its rise is the pitch.
                axis = np.asarray(R_cam, dtype=np.float64)[:, 2]
                e = float(np.degrees(np.arcsin(
                    np.clip(axis[2] / np.linalg.norm(axis), -1.0, 1.0))))
                reach = max(0.0, float(np.degrees(np.arctan(H_src / (2.0 * f_src))) - t_v))
                lo_all = min(lo_all, e - reach)
                hi_all = max(hi_all, e + reach)
                seen += 1
        assert seen > 0, (
            f"found no cameras for tile_clamp_rigs={rigs}; "
            "it must name rigs present under pccr_root")
        self._auto_band = max(0.0, min(abs(lo_all), abs(hi_all)))
        return self._auto_band

    def _clamp_reference_info(self, rig):
        """Frame 0 of `rig`, for calibration only -- this dataset may not be reading that rig.

        At evaluation `self.rigs` is the held-out rig while the band belongs to the training
        rigs, so the pickle is opened directly when the rig is not one of ours. Always the
        `train` split: the band describes what training saw.
        """
        if rig in [str(r) for r in self.rigs]:
            infos = self.rig_infos[[str(r) for r in self.rigs].index(rig)]
            return infos[0] if infos else None
        path = os.path.join(self.pccr_root, rig, f"{rig}_infos_train.pkl")
        if not os.path.exists(path):
            return None
        with open(path, "rb") as f:
            data = pickle.load(f)
        infos = data["infos"]
        return infos[0] if infos else None

    def _specs_for(self, cam_name, f_src, W_src, H_src, cam_elev_deg):
        """Virtual-camera layout of one camera, resolved once and cached."""
        key = (cam_name, round(f_src, 6), W_src, H_src, round(float(cam_elev_deg), 6))
        if key not in self._tile_cache:
            H_out, W_out = self.im_size
            f_c = self.tile_focal
            n_w, n_h = W_out // self.patch_size, H_out // self.patch_size
            specs = fixed_grid_tile_specs(
                f_src, W_src, H_src,
                n_w=n_w,
                n_h=n_h,
                f_c=f_c,
                f_c_y=f_c,
                patch_size=self.patch_size,
            )
            # Bound the ABSOLUTE elevation of each optical axis to the band training covered:
            # phi in [-c-e, +c-e]. Then bound by the camera's own reach, because a centre
            # pushed past (fov_v/2 - t_v) leaves the source frustum.
            e = float(cam_elev_deg)
            fov_v = 2.0 * np.degrees(np.arctan(H_src / (2.0 * f_src)))
            t_v = np.degrees(np.arctan((n_h * self.patch_size) / (2.0 * f_c)))
            reach = max(0.0, float(fov_v / 2.0 - t_v))
            c = self._auto_clamp_band(n_h)
            lo, hi = -c - e, c - e
            specs = [dataclasses.replace(
                t,
                phi_deg=max(-reach, min(reach, max(lo, min(hi, t.phi_deg)))),
            ) for t in specs]
            self._tile_cache[key] = specs
        return self._tile_cache[key]

    def __getitem__(self, index):
        rig_idx, info = self._info(index)

        if self.bev_aug is not None:
            aug = sample_bev_aug(self.bev_aug, self._rng)
        else:
            aug = (np.eye(3), 1.0, False, False, 0.0)
        O, scale, flip_x, flip_y, yaw = aug

        # Rig shift, uniform in a disc; torch's RNG, which DataLoader reseeds per worker.
        shift = None
        if self.rig_shift_m > 0:
            r = self.rig_shift_m * float(torch.rand(1)[0]) ** 0.5
            a = 2 * np.pi * float(torch.rand(1)[0])
            shift = np.array([r * np.cos(a), r * np.sin(a)])
        ovie = self.ovie_prob > 0 and float(torch.rand(1)[0]) < self.ovie_prob
        cams = tiles = None
        if self.tiles_per_camera is not None and self.phase == "train":
            all_cams = self.rig_cams[rig_idx]
            n_cam = len(all_cams) if self.num_camera is None else self.num_camera
            cams = [all_cams[i] for i in sorted(torch.randperm(len(all_cams))[:n_cam].tolist())]
            tiles = self.tiles_per_camera
        images, pluckers = self._build_frame(
            info, aug, rig_idx, shift=shift, ovie=ovie, cams=cams, tiles=tiles)

        out = {
            "views": [torch.from_numpy(im.transpose(2, 0, 1).copy()) for im in images],
            "view_pos_emb": [torch.from_numpy(p) for p in pluckers],
            "index": index,
            "token": self.sample_token(index),
        }
        if self.ovie_prob > 0:
            out["ovie_rows"] = self._ovie_rows

        gt_boxes, gt_labels = self.get_gt(index)
        if cams is not None and len(gt_boxes):
            seen = boxes_in_views(gt_boxes, self._views_geom)
            gt_boxes, gt_labels = gt_boxes[seen], gt_labels[seen]
        if self.bev_aug is not None and len(gt_boxes):
            gt_boxes = gt_boxes.copy()
            gt_boxes[:, :3] = scale * (gt_boxes[:, :3] @ O.T)
            gt_boxes[:, 3:6] *= scale
            gt_boxes[:, 6] += yaw
            if flip_x:
                gt_boxes[:, 6] = np.pi - gt_boxes[:, 6]
            if flip_y:
                gt_boxes[:, 6] = -gt_boxes[:, 6]
        if shift is not None and len(gt_boxes):
            gt_boxes = gt_boxes.copy()
            gt_boxes[:, :2] += shift
        out["gt_boxes"] = torch.from_numpy(
            np.ascontiguousarray(gt_boxes, dtype=np.float32))
        out["gt_labels"] = torch.from_numpy(gt_labels)
        return out


class RigBatchSampler(Sampler):
    """Batches drawn from a single rig, so ``merge_views`` stays well defined.

    ``BEVDetection`` folds views with a ``rearrange`` on the per-sample view count, so a batch
    mixing rigs of different camera counts would reshape silently wrong. Grouping by rig is
    what makes multi-rig training possible without touching the model or the collate.

    DDP is handled here rather than by Lightning: the default ``DistributedSampler``
    strides indices across ranks, which would split a rig-homogeneous batch apart. Set
    ``trainer.use_distributed_sampler=false`` so Lightning does not wrap this again --
    ``__len__`` is already the per-rank batch count, which is also what the LR schedule
    reads through ``trainer.num_training_batches``.

    Args:
        balanced: draw one rig's worth of samples per epoch, evenly split across rigs,
            instead of the whole concatenation. This keeps the optimizer-step budget of a
            multi-rig run identical to a single-rig one. Set False to train on everything.
    """

    def __init__(self, dataset, batch_size, num_replicas=1, rank=0,
                 shuffle=True, drop_last=True, balanced=True, seed=0):
        super().__init__(None)
        self.dataset = dataset
        self.batch_size = batch_size
        self.num_replicas = max(1, num_replicas)
        self.rank = rank
        self.shuffle = shuffle
        self.drop_last = drop_last
        self.balanced = balanced
        self.seed = seed
        self.epoch = 0
        # Lightning reshuffles by calling `set_epoch` on `dataloader.batch_sampler.sampler`
        # (lightning.fabric.utilities.data._set_sampler_epoch), the attribute a plain
        # BatchSampler wraps. This sampler is not a wrapper, so it points at itself to be
        # found -- without this the epoch never advances and every epoch sees one order.
        self.sampler = self

        self.rig_indices = defaultdict(list)
        for i in range(len(dataset)):
            self.rig_indices[dataset.sample_rig(i)].append(i)
        self.rig_indices = [self.rig_indices[k] for k in sorted(self.rig_indices)]

        # Per-rig batch quota. Balanced spends one rig's worth of batches per epoch,
        # shared out over the rigs present, so the step budget does not grow with the
        # number of rigs. The remainder is handed to the first rigs rather than dropped,
        # which is what makes the total match a single-rig epoch exactly (a two-rig split
        # of 25 batches is 13 + 12, not 12 + 12).
        self._rig_quota = None
        if self.balanced:
            n_rigs = len(self.rig_indices)
            smallest = min(len(idx) for idx in self.rig_indices)
            total = max(n_rigs, smallest // self.batch_size)
            self._rig_quota = [
                total // n_rigs + (1 if i < total % n_rigs else 0)
                for i in range(n_rigs)
            ]

    def set_epoch(self, epoch):
        """Reshuffle for a new epoch. Every rank must be given the same value."""
        self.epoch = epoch

    def _batches(self):
        rng = random.Random(self.seed + self.epoch)
        batches = []
        for rig_idx, indices in enumerate(self.rig_indices):
            indices = list(indices)
            if self.shuffle:
                rng.shuffle(indices)
            bs = self.batch_size
            rig_batches = [indices[i:i + bs] for i in range(0, len(indices), bs)]
            if self.drop_last and rig_batches and len(rig_batches[-1]) < bs:
                rig_batches.pop()
            if self._rig_quota is not None:
                rig_batches = rig_batches[:self._rig_quota[rig_idx]]
            batches.extend(rig_batches)
        if self.shuffle:
            rng.shuffle(batches)

        # Every rank must yield the same number of batches or DDP deadlocks at the
        # shorter one's last step.
        usable = (len(batches) // self.num_replicas) * self.num_replicas
        return batches[self.rank:usable:self.num_replicas]

    def __iter__(self):
        return iter(self._batches())

    def __len__(self):
        return len(self._batches())


class CollatePCCRDet:
    """Stack multi-view samples view-major-within-sample, grouped by pixel shape.

    Views are ordered sample-major then camera-major, which is the ``merge_views`` convention
    (``rearrange('(b n) t d -> b n t d', n=views_per_sample)``). They are emitted as one group
    per pixel shape (the virtual cameras all share ``im_size``, so there is one group):

        image_groups[g]  (M_g, 3, H_g, W_g)     posemb_groups[g] (M_g, 6, h_g, w_g)
        group_slots[g]   (M_g,)  where each view belongs in the flat view ordering

    GT stays ragged: the head consumes per-sample tensors.
    """

    def __call__(self, list_data):
        views = [v for b in list_data for v in b["views"]]
        pos = [p for b in list_data for p in b["view_pos_emb"]]

        counts = {len(b["views"]) for b in list_data}
        assert len(counts) == 1, (
            f"samples in a batch disagree on view count {sorted(counts)}; RigBatchSampler is "
            "supposed to keep every batch inside one rig")

        order = defaultdict(list)
        for i, v in enumerate(views):
            order[tuple(v.shape[-2:])].append(i)

        # Sorted so the group order does not depend on dict insertion.
        groups = [order[shape] for shape in sorted(order)]
        out = {
            "image_groups": [torch.stack([views[i] for i in g]) for g in groups],
            "posemb_groups": [torch.stack([pos[i] for i in g]) for g in groups],
            "group_slots": [torch.tensor(g, dtype=torch.long) for g in groups],
            "num_views": counts.pop(),
            "index": torch.tensor([b["index"] for b in list_data], dtype=torch.long),
            "token": [b["token"] for b in list_data],
        }
        if "gt_boxes" in list_data[0]:
            out["gt_boxes"] = [b["gt_boxes"] for b in list_data]
            out["gt_labels"] = [b["gt_labels"] for b in list_data]
        # OVIE-moved views (PCCRDetDataset.ovie_prob): flat view index s * num_views + row,
        # which is also the index inside the single shape group they are wired for.
        recs = [(s * out["num_views"] + r["row"], r)
                for s, b in enumerate(list_data) for r in b.get("ovie_rows", [])]
        if recs:
            assert len(groups) == 1, "OVIE rows are only wired for one view shape per batch"
            out["ovie_input"] = torch.stack([r["input"] for _, r in recs])   # (N, 3, S, S) uint8
            out["ovie_pose"] = torch.stack([r["pose"] for _, r in recs])     # (N, 4, 4)
            out["ovie_warp"] = torch.stack([r["warp"] for _, r in recs])     # (N, 3, 3)
            out["ovie_index"] = torch.tensor([j for j, _ in recs], dtype=torch.long)
            out["ovie_dz"] = torch.tensor([r["dz"] for _, r in recs])        # (N,) metres
        return out
