"""Tokenizer pretraining (BEV distillation) on the PCCR / CARLA rigs, using their LiDAR.

Implements the ``ImPcDataset`` hooks (``load_pc``, ``map_pc_to_image``, ``get_cam_emb``,
``to_geometry_frame``), so ``ImPcDataset.__getitem__`` and ``CollateTokenizer`` are reused
unchanged.

Every camera and the LiDAR of a PCCR sample share one timestamp and one ego pose (it is
simulation output), so ``sensor2lidar_rotation/translation`` *is* the camera->lidar transform
and no ego-motion compensation is needed.

Frame convention: the Plucker rays and the point cloud used for the BEV supervision are in
the ego frame (rear axle, on the ground), obtained from ``lidar2ego_*``. Rig LiDAR mounts
differ a lot (1.5-4.8 m high), so only the ego frame makes rigs comparable; it is also the
frame of the PCCR detection task.

An item is one virtual camera: a rotated pinhole of fixed pixel size and fixed focal, rendered
from one random camera of the frame at a random orientation inside that camera's field of
view. The token count and the angle spanned by a token are therefore the same for every rig.
"""

import math
import os

import cv2
import numpy as np
import torch
from pyquaternion import Quaternion

from lord.geometry.tiling import assign_rung, free_tile_spec, hfov_deg
from lord.geometry.virtual_pinhole import render_tile

from .im_pc_dataset import ImPcDataset
from .pccr_dataset import OVIE_EGO, PCCROvieMixin, ovie_view, plucker_ray_map, sensor2ego
from .pccr_eval import load_infos


def _uniform(lo, hi):
    """One uniform draw from torch's RNG.

    torch, not numpy: the DataLoader reseeds torch per worker but leaves numpy's global RNG
    forked identically, so numpy draws would repeat across workers.
    """
    return lo + (hi - lo) * float(torch.rand(1))


def project_to_camera(pc_lidar, K, R, t, image_wh, min_dist=1.0):
    """Project LiDAR-frame points into a camera; return (row, col) pixels and the keep mask.

    Returns:
        matching_pixels: (M, 3) int64 ``[batch_idx=0, row, col]``.
        mask: (N,) bool over the input rows.
    """
    R = np.asarray(R, dtype=np.float64)
    t = np.asarray(t, dtype=np.float64)
    im_w, im_h = image_wh

    # camera <- lidar: p_cam = R^T (p_lidar - t).
    p_cam = (np.asarray(pc_lidar[:, :3], dtype=np.float64) - t) @ R

    depths = p_cam[:, 2]
    with np.errstate(divide="ignore", invalid="ignore"):
        uv = p_cam @ np.asarray(K, dtype=np.float64).T
        uv = uv[:, :2] / uv[:, 2:3]

    mask = (
        (depths > min_dist)
        & (uv[:, 0] > 0) & (uv[:, 0] < im_w - 1)
        & (uv[:, 1] > 0) & (uv[:, 1] < im_h - 1)
    )

    # (row, col) with a leading batch-index column that CollateTokenizer overwrites.
    matching_pixels = np.floor(np.flip(uv[mask], axis=1)).astype(np.int64)
    matching_pixels = np.concatenate(
        [np.zeros((matching_pixels.shape[0], 1), dtype=np.int64), matching_pixels], axis=1)
    return matching_pixels, mask


class PCCRDistill(PCCROvieMixin, ImPcDataset):
    """One virtual camera per sample + the LiDAR points it sees, on PCCR/CARLA rigs.

    Args:
        pccr_root: directory holding the rig folders, e.g. ``/.../pccr/data``.
        rigs: a rig name or a list of them (concatenated).
        phase: "train" | "val", passed by ``TokenizerDataModule``.
        split: which info pkl to read; defaults to ``phase``.
        image_shape: native (H, W) of the rig cameras, used to test in-image visibility
            before decoding the JPEG.
        tiling_rungs: focal(s) of the virtual camera, in pixels. A source camera gets the
            largest one not exceeding its own focal, or the smallest one if it is below all
            of them (the virtual camera is then upsampled).
        tile_patches: (rows, cols) of patches of the virtual camera; ``im_size`` must be
            ``tile_patches * patch_size``.
        tile_rotate: draw a random yaw / pitch that keeps the virtual camera inside the
            source image; False keeps it on the optical axis (validation).
        tiling_prefilter_k: width of the anti-aliasing blur applied before resampling (see
            ``render_tile``); jittered by a factor in [0.8, 1.25] per sample.
        tile_max_tries / tile_min_points: a drawn orientation is kept only if at least
            ``tile_min_points`` of its points are guaranteed to survive the later ``fov_xyz``
            crop; otherwise it is redrawn, up to ``tile_max_tries`` times per camera.
        ovie_prob, ovie_*: vertical camera move through OVIE (see ``OvieMoveMixin``): the
            camera is lifted by dz along ego z, the LiDAR pairing and the Plucker rays describe
            the moved camera, and the item carries OVIE's input (an ``ovie_size``^2 pinhole at
            the virtual camera's focal, from the unmoved camera) for ``SceneTokenizer`` to
            render the moved pixels on the GPU.
    """

    def __init__(
        self,
        pccr_root,
        rigs="R1",
        phase="train",
        split=None,
        image_shape=(720, 1280),
        tiling_rungs=(549.4,),
        tile_rotate=True,
        tile_patches=(16, 32),
        tiling_prefilter_k=0.5,
        tile_max_tries=8,
        tile_min_points=16,
        ovie_prob=0.0,
        ovie_dz_range=(0.0, 0.0),
        ovie_height_range=None,
        ovie_size=512,
        ovie_min_cam_height=0.3,
        ovie_max_missing=0.02,
        **kwargs,
    ):
        super().__init__(phase=phase, **kwargs)
        self.tiling_rungs = tuple(tiling_rungs)
        self.tile_rotate = bool(tile_rotate)
        self.tile_patches = (int(tile_patches[0]), int(tile_patches[1]))
        self.tiling_prefilter_k = float(tiling_prefilter_k)
        self.tile_max_tries = int(tile_max_tries)
        self.tile_min_points = int(tile_min_points)
        # The virtual camera IS the image, so the base class must not resize it afterwards;
        # keeping im_size equal to it makes ImPcDataset.resize_im an identity and its pairing
        # rescale a no-op, which is what keeps pairing_images in its pixels.
        tile_hw = (self.tile_patches[0] * self.patch_size,
                   self.tile_patches[1] * self.patch_size)
        assert tuple(self.im_size) == tile_hw, (
            f"im_size {tuple(self.im_size)} must equal the virtual camera size {tile_hw} "
            f"(tile_patches {self.tile_patches} x patch_size {self.patch_size})")
        # OVIE at scale 1: the teacher reads the student's image. `tiling` is read by
        # OvieMoveMixin: the item is a virtual camera, not a whole image.
        self.tiling = True
        self._init_ovie(ovie_prob, ovie_dz_range, ovie_size, ovie_min_cam_height,
                        ovie_max_missing, 1, "rear_axle", ovie_height_range=ovie_height_range)

        # Per-item scratch space, reset in load_pc (the first hook __getitem__ calls) so no
        # state can leak between items in a worker.
        self._item_ctx = {}
        # Native camera resolution (all PCCR rigs render 1280x720). Known up front so the
        # in-image test runs before the JPEG is decoded; asserted against the loaded image.
        self.image_shape = tuple(image_shape)

        self.pccr_root = pccr_root
        self.rigs = [rigs] if isinstance(rigs, str) else list(rigs)
        self.split = split or phase

        # Flat sample index over the (possibly several) rigs.
        self.rig_roots = []
        self.rig_infos = []
        self.rig_cams = []
        self.samples = []
        for rig_idx, rig in enumerate(self.rigs):
            root = os.path.join(pccr_root, rig)
            infos, _ = load_infos(os.path.join(root, f"{rig}_infos_{self.split}.pkl"))
            self.rig_roots.append(root)
            self.rig_infos.append(infos)
            # Camera layout is constant within a rig; fix an ordering once.
            self.rig_cams.append(sorted(infos[0]["cams"].keys()))
            self.samples.extend((rig_idx, i) for i in range(len(infos)))

        if self.ovie_prob > 0:
            # The OVIE move is along ego z and is applied to LiDAR-frame translations, which
            # is only correct while lidar->ego is a pure translation. True on all 14 rigs
            # (they differ in mount height, never in orientation); assert rather than assume.
            for rig, infos in zip(self.rigs, self.rig_infos):
                q = Quaternion(infos[0]["lidar2ego_rotation"])
                assert np.degrees(abs(q.angle)) < 1e-6, (
                    f"rig {rig} has a rotated lidar2ego ({np.degrees(q.angle):.3f} deg); the "
                    "OVIE move assumes LiDAR axes are ego-aligned")

    def __len__(self):
        return len(self.samples)

    def _sample(self, index):
        """(rig root, info dict, camera names) of a flat index."""
        rig_idx, info_idx = self.samples[index]
        return (self.rig_roots[rig_idx], self.rig_infos[rig_idx][info_idx],
                self.rig_cams[rig_idx])

    def load_pc(self, index):
        """Load the keyframe sweep as (N, 4) [x, y, z, intensity] in the LIDAR frame.

        The lidar frame is the file's native frame and the one the camera extrinsics are
        given in, so projection happens here; ``to_geometry_frame`` moves the surviving
        points to the ego frame afterwards (the base ``__getitem__`` calls it right after
        ``map_pc_to_image``).
        """
        # First hook of __getitem__, so this is where the per-item scratch space is cleared.
        self._item_ctx = {}
        root, info, _ = self._sample(index)
        path = info["lidar_path"]
        if not os.path.isabs(path):
            path = os.path.join(root, path)
        pc = np.fromfile(path, dtype=np.float32)
        return pc.reshape((-1, 5))[:, :4]

    def _n_points_guaranteed_kept(self, pc_lidar, info):
        """How many of these points are certain to survive the later FOV crop.

        The base ``__getitem__`` crops to ``fov_xyz`` *after* ``map_pc_to_image``: a view can
        keep a handful of points that all then fall outside the box, leaving an empty cloud.

        Counts against the box's inscribed cylinder rather than the box, so the answer is a
        lower bound that also holds under ``joint_pts_im_rotation`` (a square xy box is not
        rotation invariant; a circle is).
        """
        xyz = np.asarray(pc_lidar[:, :3], dtype=np.float64)
        # To the ego frame (lidar2ego is a pure translation on every rig).
        xyz = xyz + np.asarray(info["lidar2ego_translation"], dtype=np.float64)
        # A rig shift of up to rig_shift_m follows the rotation, so the circle shrinks by it.
        radius = float(np.min(np.abs(self.fov_xyz[:, :2]))) - self.rig_shift_m
        inside = (np.hypot(xyz[:, 0], xyz[:, 1]) <= radius)
        inside &= (xyz[:, 2] >= self.fov_xyz[0, 2]) & (xyz[:, 2] <= self.fov_xyz[1, 2])
        return int(inside.sum())

    def _sample_tile(self, f_src, W_src, H_src):
        """Draw one rotated virtual pinhole from this camera: focal, then a pose it can support.

        The focal sets the virtual camera's angular extent (``t = atan(nP / 2f)``) and the
        extent sets how far it can be swung before it leaves the source.
        """
        # Wide cameras are below the focal of the virtual camera, hence allow_upsample.
        f_c = assign_rung(f_src, self.tiling_rungs, allow_upsample=True)

        n_h, n_w = self.tile_patches
        spec = free_tile_spec(f_c, n_w, n_h, 0.0, 0.0, f_src, patch_size=self.patch_size)
        if not self.tile_rotate:
            return spec
        alpha, beta = hfov_deg(f_src, W_src) / 2.0, hfov_deg(f_src, H_src) / 2.0
        t_h, t_v = spec.t_h_deg, spec.t_v_deg

        # Keep the view's CORNERS inside the source, not just its centre. The source's usable
        # pitch narrows with yaw (tan(phi_max) = tan(beta) cos(psi)), so a view that fits at
        # psi=0 can hang off the frame once swung.
        psi_lim = max(0.0, alpha - t_h)
        psi = _uniform(-psi_lim, psi_lim) if psi_lim > 0 else 0.0
        phi_max = math.degrees(math.atan(math.tan(math.radians(beta))
                                         * math.cos(math.radians(psi))))
        phi_lim = max(0.0, phi_max - t_v)
        phi = _uniform(-phi_lim, phi_lim) if phi_lim > 0 else 0.0

        # When the view is wider than the source (low f), psi_lim/phi_lim clamp to 0 and the
        # view is centred, with its periphery left empty.
        return free_tile_spec(f_c, n_w, n_h, psi, phi, f_src, patch_size=self.patch_size)

    def _render_tile(self, im, K, spec):
        """Re-render the source frame as one virtual pinhole, with a synthetic-realism jitter.

        An image downsampled from the native frame is *cleaner* than a genuinely short-focal
        camera -- averaging 4 px cuts noise 2x -- and carries a Gaussian MTF rather than a lens
        one. Both are cues the model could learn to detect, so the prefilter width is jittered
        and noise is added back in proportion to how much downsampling happened.
        """
        k = self.tiling_prefilter_k * _uniform(0.8, 1.25)
        tile, valid = render_tile(im, K, spec, prefilter_k=k, allow_upsample=True)
        # sigma grows with the downsample factor, matching the noise the averaging removed.
        sigma = 2.0 * (1.0 / spec.resample_factor - 1.0)
        if sigma > 0.05:
            noise = (torch.randn(tile.shape) * sigma).numpy()
            tile = np.clip(tile.astype(np.float32) + noise, 0, 255).astype(np.uint8)
        return tile, valid

    def map_pc_to_image(self, pc, index, min_dist=1.0):
        """Project the cloud into a virtual camera of one random camera; retry the other
        cameras if none matches.

        Projection goes through the virtual camera itself, so ``pairing_images`` comes back
        already in its pixels and ``ImPcDataset.resize_im`` -- whose ``im_size`` equals it --
        leaves it alone.
        """
        root, info, cam_names = self._sample(index)
        im_h, im_w = self.image_shape

        for i in torch.randperm(len(cam_names)).tolist():
            cam_name = cam_names[i]
            cam_info = info["cams"][cam_name]
            K = np.asarray(cam_info["cam_intrinsic"], dtype=np.float64)
            R = np.asarray(cam_info["sensor2lidar_rotation"], dtype=np.float64)
            t = np.asarray(cam_info["sensor2lidar_translation"], dtype=np.float64)

            # Cheap reject before the JPEG is decoded: a camera the cloud misses entirely cannot
            # have a virtual camera that sees it either.
            _, mask = project_to_camera(pc, K, R, t, (im_w, im_h), min_dist)
            if not mask.any():
                continue

            # OVIE move: dz along ego z, which is LiDAR z too (lidar2ego is asserted a pure
            # translation whenever ovie_prob > 0). A move that finds no usable orientation falls
            # back to the unmoved camera rather than to another camera.
            offset, view, dz = None, None, None
            if self.ovie_prob > 0:
                R_e, t_e = sensor2ego(cam_info, info["lidar2ego_rotation"],
                                      info["lidar2ego_translation"])
                dz = self._ovie_draw_dz(float(t_e[2]))
                if dz is not None:
                    offset = np.array([0.0, 0.0, dz])
                    view = ovie_view(None, K, R_e, t_e, (im_w, im_h))

            im = None
            for off in ([offset, None] if offset is not None else [None]):
                for _ in range(self.tile_max_tries):
                    spec = self._sample_tile(float(K[0, 0]), im_w, im_h)
                    in_spec = missing = None
                    if off is not None:
                        in_spec, missing = self._ovie_move_missing(view, spec, OVIE_EGO, off)
                        if missing > self.ovie_max_missing:
                            continue
                    pairing, m = project_to_camera(
                        pc, spec.K_tile, R @ spec.R_tile, t if off is None else t + off,
                        (spec.W_t, spec.H_t), min_dist)
                    # Count what survives the LATER fov_xyz crop, not what the view catches
                    # now: a view holding a handful of distant points would reach the BEV
                    # projection with none left.
                    if self._n_points_guaranteed_kept(pc[m], info) < self.tile_min_points:
                        continue
                    if im is None:
                        im = self._load_image(root, cam_info)
                        assert im.shape[:2] == self.image_shape, (
                            f"{cam_name}: image is {im.shape[:2]}, expected {self.image_shape}")
                    tile, _ = self._render_tile(im, K, spec)
                    self._item_ctx["tile_spec"] = spec
                    if off is not None:
                        # The image is the unmoved one, a placeholder the model replaces with
                        # OVIE's render; pairing and (get_cam_emb) rays describe the moved camera.
                        view.image = im
                        self._item_ctx["ovie"] = self._ovie_record(
                            view, spec, in_spec, off, dz, missing)
                        self._item_ctx["ovie_offset"] = off
                    return pc[m], [tile], pairing, cam_name

        raise RuntimeError(f"No camera with matched lidar points at sample index {index}")

    @staticmethod
    def _load_image(root, cam_info):
        path = cam_info["data_path"]
        if not os.path.isabs(path):
            path = os.path.join(root, path)
        im = cv2.imread(path, cv2.IMREAD_COLOR)
        if im is None:
            raise FileNotFoundError(path)
        cv2.cvtColor(im, cv2.COLOR_BGR2RGB, dst=im)
        return im

    def get_cam_emb(self, index, im_shape_orig, im_shape_resized, camera_name, rot=np.eye(2),
                    shift=None):
        """Plucker ray map (6, h, w) of the item's virtual camera at patch resolution, in the
        ego frame.

        Follows the OVIE move when one fired, and the augmentation of
        ImPcDataset.__getitem__, which maps a point ``p -> p @ rot + shift`` in the x-y plane:
        the optical centre moves with it.
        """
        _, info, _ = self._sample(index)
        h = im_shape_resized[0] // self.patch_size
        w = im_shape_resized[1] // self.patch_size

        R_cam, t_cam = sensor2ego(info["cams"][camera_name], info["lidar2ego_rotation"],
                                  info["lidar2ego_translation"])
        offset = self._item_ctx.get("ovie_offset")
        if offset is not None:
            # Ego z and LiDAR z coincide (lidar2ego asserted a pure translation with OVIE on).
            t_cam = t_cam + offset

        # Augmentation rotation (rot is the 2x2 xy rotation the base __getitem__ also applied
        # to the points) and shift, applied to the extrinsics.
        rot_3d = np.eye(3)
        rot_3d[:2, :2] = np.asarray(rot).T
        shift_3d = np.zeros(3)
        if shift is not None:
            shift_3d[:2] = np.asarray(shift, dtype=np.float64)

        # The virtual camera's own intrinsics at its own resolution, and R_tile
        # RIGHT-multiplied (a rotation of the camera about its optical centre).
        # im_shape_orig is ignored because no resize happened.
        spec = self._item_ctx["tile_spec"]
        return plucker_ray_map(
            spec.K_tile, (spec.H_t, spec.W_t), (h, w),
            rot_3d @ R_cam @ spec.R_tile, rot_3d @ t_cam + shift_3d,
        )

    def to_geometry_frame(self, pc, index):
        """Re-express the (already projected) points in the ego frame: p_ego = R_l2e p + t_l2e.

        Only xyz is transformed; intensity is kept.
        """
        _, info, _ = self._sample(index)
        R = Quaternion(info["lidar2ego_rotation"]).rotation_matrix
        t = np.asarray(info["lidar2ego_translation"], dtype=np.float64)
        pc = pc.copy()
        pc[:, :3] = pc[:, :3] @ R.T + t
        return pc
