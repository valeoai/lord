# Copyright 2024 - Valeo Comfort and Driving Assistance - valeo.ai
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#      http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

import cv2
import torch
from collections import defaultdict

import numpy as np
import lord.utils.transforms as tr
from .pc_dataset import PCDataset


def gen_dx_bx(xbound, ybound):
    """Cell size, first cell centre and cell count of a BEV grid, from (min, max, step) per axis."""
    dx = torch.Tensor([row[2] for row in [xbound, ybound]])
    bx = torch.Tensor([row[0] + row[2]/2.0 for row in [xbound, ybound]])
    nx = torch.LongTensor([(row[1] - row[0]) / row[2] for row in [xbound, ybound]])
    return dx, bx, nx


class ImPcDataset(PCDataset):
    """Pretraining sample: one camera view, its Plucker ray map, and the LiDAR points seen in it
    with their pixel and their BEV cell (the supervision of the distillation loss).

    Subclasses implement the hooks:
        load_pc(index) -> (N, >=3) points
        map_pc_to_image(pc, index) -> (points in the view, [image (H, W, 3) uint8],
            (M, 3) int64 [0, row, col] pixels of those points, camera_name)
        to_geometry_frame(pc, index) -> the points in the frame of the BEV grid and the rays
        get_cam_emb(index, im_shape_orig, im_shape_resized, camera_name, rot, shift=)
            -> (6, H / patch_size, W / patch_size) Plucker ray map
    and may leave in ``self._item_ctx``: ``teacher_image`` + ``pairing_images_teacher`` (a
    higher-resolution view for the teacher and the pixels of the same points in it) and
    ``ovie`` (the record of a vertical camera move, rendered by the model).

    Args:
        max_points: cap on the number of points per sample (None: no cap).
        im_size: (H, W) of the network input.
        bev_grid_shape: (H, W) cells of the BEV grid spanning ``fov_xyz`` in x-y.
        joint_pts_im_rotation: random rotation of the whole rig (points + rays) about z.
        rig_shift_m: random translation of the whole rig in the ground plane, uniform in a
            disc of this radius (metres).
        patch_size: patch size of the image backbone.
    """

    def __init__(
        self,
        max_points=None,
        im_size=[224, 448],
        bev_grid_shape=None,
        joint_pts_im_rotation=False,
        rig_shift_m=0.0,
        patch_size=-1,
        **kwargs
    ):
        super().__init__(**kwargs)

        # Image size at input of image backbone
        self.im_size = (int(im_size[0]), int(im_size[1]))

        # Limit number of points. Training keeps the points nearest to a random one
        # (augmentation); val/test keep the nearest to the origin, so the metric is reproducible.
        self.max_points = max_points
        if max_points is not None:
            self.limit_num_points = tr.LimitNumPoints(
                dims=(0, 1, 2),
                max_point=max_points,
                random=(self.phase == "train"),
            )

        # The camera embedding is a Plucker ray map with one ray per patch
        self.patch_size = patch_size
        assert self.patch_size > 0

        # Random rotation of the whole sensor setup (camera + lidar) about z
        self.joint_pts_im_rotation = joint_pts_im_rotation
        if joint_pts_im_rotation: assert self.phase == "train"
        # Random translation of the whole sensor setup in the ground plane. Like the rotation, a
        # relabelling of the ego frame: images are untouched, points and ray origins move
        # together, so it is exact by construction.
        self.rig_shift_m = float(rig_shift_m)
        if self.rig_shift_m > 0: assert self.phase == "train"

        # Size of bev grid to compute loss
        self.bev_grid = None if bev_grid_shape is None else np.array(bev_grid_shape)

    def resize_im(self, im, pairing_images):
        """Resize (N, H, W, 3) uint8 images to im_size and return a (N, 3, h, w) uint8 tensor,
        with the (M, 3) [0, row, col] pixel pairings rescaled accordingly.

        The images stay uint8; the [0, 1] normalization happens on GPU.
        """
        # Rescale pixel coordinates
        rescale = [1.0, self.im_size[0] / im.shape[1], self.im_size[1] / im.shape[2]]
        pairing_images = np.floor(np.multiply(pairing_images, rescale))
        pairing_images = pairing_images.astype(np.int64)
        # Rescale images
        resized = np.empty(
            (im.shape[0], self.im_size[0], self.im_size[1], im.shape[3]), dtype=im.dtype
        )
        for i in range(im.shape[0]):
            resized[i] = cv2.resize(
                im[i], (self.im_size[1], self.im_size[0]), interpolation=cv2.INTER_LINEAR
            )
        im = torch.from_numpy(resized.transpose(0, 3, 1, 2).copy())  # (N, 3, h, w)
        return im, pairing_images

    def to_geometry_frame(self, pc, index):
        """Hook to express the point cloud in the frame of the BEV grid and the Plucker rays,
        after the projection to the image. Default: the points are already in it."""
        return pc

    def bev_projection_for_loss(self, pc):
        """Index of the BEV cell of each point, (1, N): row-major over (x, y)."""
        grid = self.bev_grid
        # Compute grid resolution
        res = (self.fov_xyz[1, (0, 1)] - self.fov_xyz[0, (0, 1)]) / grid[None]
        # Shift and quantize point cloud
        pc_quant = ((pc[:, (0, 1)] - self.fov_xyz[0, (0, 1)]) / res).astype("int")
        # Check that the point cloud fits on the grid
        min, max = pc_quant.min(0), pc_quant.max(0)
        assert min[0] >= 0 and min[1] >= 0, print(
            "Some points are outside the FOV:", pc[:, :3].min(0), self.fov_xyz
        )
        assert max[0] < grid[0] and max[1] < grid[1], print(
            "Some points are outside the FOV:", pc[:, :3].max(0), self.fov_xyz
        )
        # Transform quantized coordinates to cell indices for projection on 2D plane
        temp = pc_quant[:, 0] * grid[1] + pc_quant[:, 1]
        return temp[None]

    def __getitem__(self, index):
        pc = self.load_pc(index)

        # Voxelization
        pc = self.downsample(pc)

        # Project point cloud to image
        pc, images, pairing_images, camera_name = self.map_pc_to_image(pc, index)

        images = np.stack(images)  # (N_cam, H, W, 3) uint8 RGB
        assert len(pairing_images) > 0

        # Optional higher-resolution teacher view: its own image and the pixels of the SAME
        # points in it, row-aligned with pairing_images, so it goes through the same point
        # filters. Never resized: it is not the network input.
        ctx = getattr(self, "_item_ctx", {})
        teacher_image = ctx.get("teacher_image", None)
        pairing_teacher = ctx.get("pairing_images_teacher", None)

        # Express the points in the frame of the BEV grid and the Plucker rays (after the
        # projection, which needs them in the frame map_pc_to_image expects).
        pc = self.to_geometry_frame(pc, index)

        # Joint rotation of whole system
        if self.joint_pts_im_rotation:
            # Rotation matrix
            theta = (2 * torch.rand(1)[0] - 1) * np.pi
            c, s = np.cos(theta), np.sin(theta)
            rot = np.array([[c, s], [-s, c]])
            # Rotate point cloud
            pc[:, (0, 1)] = pc[:, (0, 1)] @ rot
        else:
            rot = np.eye(2)

        # Joint translation of whole system, applied after the rotation: p -> p @ rot + shift.
        # Uniform in a disc (sqrt of the radius draw); torch RNG like the yaw, because the numpy
        # global RNG is not reseeded per DataLoader worker.
        shift = np.zeros(2)
        if self.rig_shift_m > 0:
            r = self.rig_shift_m * float(torch.rand(1)[0]) ** 0.5
            a = 2 * np.pi * float(torch.rand(1)[0])
            shift = np.array([r * np.cos(a), r * np.sin(a)])
            pc[:, (0, 1)] = pc[:, (0, 1)] + shift

        if self.max_points is not None:
            # Limit number of points and ...
            pc, idx = self.limit_num_points(pc)
            # ... adapt (points, pixels) pairs
            pairing_images = pairing_images[idx]
            if pairing_teacher is not None:
                pairing_teacher = pairing_teacher[idx]

        # Resize image and pairing coordinates
        im_shape_orig = images.shape[1:3]
        images, pairing_images = self.resize_im(images, pairing_images)

        im_pos_emb = self.get_cam_emb(index, im_shape_orig, images.shape[2:], camera_name, rot,
                                      shift=shift)

        # Crop to fov and ...
        pc, where = self.crop_to_fov(pc)
        # ... adapt (points, pixels) pairs
        pairing_images = pairing_images[where]
        if pairing_teacher is not None:
            pairing_teacher = pairing_teacher[where]

        # BEV projection
        bev_proj = self.bev_projection_for_loss(pc)

        return (
            images,
            # The supervision pairing indexes the image the TEACHER reads.
            pairing_images if pairing_teacher is None else pairing_teacher,
            im_pos_emb,
            bev_proj,
            teacher_image,
            # Vertical camera move: OVIE's input + pose, rendered on the GPU.
            ctx.get("ovie", None),
        )


class BEVDataset(ImPcDataset):
    """Finetuning sample: every view of a rig, their Plucker ray maps, and the BEV label map.

    Subclasses implement the hooks:
        load_images(index) -> (views, view_names, im_shape_orig); views is a (N, H, W, 3) uint8
            array, or a list of (H, W, 3) arrays when the views have different shapes
        get_bev_map_from_boxes(index, theta, view_names, shift=) -> (H_bev, W_bev) label map in
            the ego frame moved by p -> p @ rot(theta) + shift
        get_cam_emb(index, im_shape_orig, im_shape_resized, view_name, rot, shift=)

    Args:
        num_camera: number of cameras randomly drawn per training item (None: all).
    """

    def __init__(self, num_camera=None, **kwargs):
        # No point cloud here: the labels come from the boxes.
        super().__init__(max_points=None, **kwargs)
        self.num_camera = num_camera

    def __getitem__(self, index):
        # Load images, uint8 (normalized to [0, 1] on GPU).
        images, camera_list, im_shape_orig = self.load_images(index)
        # A LIST when the views have different shapes (portrait and landscape cameras of one
        # rig): each view stays its own tensor and CollateBEV groups them by shape; otherwise
        # one stacked tensor.
        if isinstance(images, list):
            images = [torch.from_numpy(v.transpose(2, 0, 1)) for v in images]
        else:
            images = torch.from_numpy(images.transpose(0, 3, 1, 2))

        # Random rotation of the whole rig about z ...
        theta = (2 * torch.rand(1)[0] - 1) * np.pi if self.joint_pts_im_rotation else 0
        c, s = np.cos(theta), np.sin(theta)
        rot = np.array([[c, s], [-s, c]])
        # ... then its shift, uniform in a disc: p -> p @ rot + shift, as ImPcDataset.__getitem__.
        shift = None
        if self.rig_shift_m > 0:
            r = self.rig_shift_m * float(torch.rand(1)[0]) ** 0.5
            a = 2 * np.pi * float(torch.rand(1)[0])
            shift = np.array([r * np.cos(a), r * np.sin(a)], dtype=np.float64)
            if not np.any(shift):
                shift = None

        # Ground truth
        labels_bev = self.get_bev_map_from_boxes(index, theta, camera_list, shift=shift)
        assert labels_bev.shape[0] == self.bev_grid[0]
        assert labels_bev.shape[1] == self.bev_grid[1]

        im_pos_emb = []
        for v, camera_name in enumerate(camera_list):
            # Each view's OWN shape: with mixed orientations the Plucker grid of a portrait
            # view is the transpose of the others', and K is scaled per axis to match it.
            shape = images[v].shape[1:] if isinstance(images, list) else images.shape[2:]
            # The rays are computed in the rotated and shifted frame
            emb = self.get_cam_emb(index, im_shape_orig, shape, camera_name, rot, shift=shift)
            im_pos_emb.append(emb)

        if isinstance(images, list):
            im_pos_emb = [np.asarray(e, dtype=np.float32) for e in im_pos_emb]
        else:
            im_pos_emb = np.array(im_pos_emb, dtype=np.float32)

        out = (images, im_pos_emb, labels_bev[None])
        if self.ovie_prob > 0:
            # Views moved vertically through OVIE: their records, rendered by the model.
            out += (self._item_ctx.get("ovie_rows", []),)
        return out


class CollateBEV:
    """Collate function of BEVDataset.

    Views of one shape: ``images`` (B * N_views, 3, H, W) uint8, ``im_pos_emb``
    (B * N_views, 6, H / ps, W / ps), ``labels`` (B, H_bev, W_bev). Views of several shapes:
    ``image_groups`` / ``posemb_groups`` / ``group_slots`` / ``num_views`` instead of the
    first two.
    """

    def __call__(self, list_data):

        # Extract all data
        list_of_data = [list(data) for data in zip(*list_data)]
        # A 4th field: the OVIE rows of each item (BEVDataset with ovie_prob > 0).
        ovie = list_of_data.pop() if len(list_of_data) == 4 else None
        images, im_pos_emb, labels_bev = list_of_data

        # Mixed view shapes inside an item cannot share one pixel tensor, so views are batched
        # BY SHAPE -- CollatePCCRDet's layout, which SceneTokenizer.forward_groups consumes.
        # Views are flattened sample-major then camera-major, and group_slots records where
        # each one sits in that order. Uniform batches take the single-tensor path below.
        if any(isinstance(x, list) for x in images):
            assert not (ovie and any(ovie)), "OVIE rows are not carried by mixed-shape batches"
            views = [v for item in images for v in (item if isinstance(item, list) else list(item))]
            pos = [torch.from_numpy(np.asarray(p)).float()
                   for item in im_pos_emb for p in item]
            counts = {len(item) for item in images}
            assert len(counts) == 1, (
                f"samples in a batch disagree on view count {sorted(counts)}; a batch must stay "
                "inside one source dataset")
            order = defaultdict(list)
            for i, v in enumerate(views):
                order[tuple(v.shape[-2:])].append(i)
            # Sorted, so the group order does not depend on dict insertion.
            groups = [order[shape] for shape in sorted(order)]
            return {
                "image_groups": [torch.stack([views[i] for i in g]) for g in groups],
                "posemb_groups": [torch.stack([pos[i] for i in g]) for g in groups],
                "group_slots": [torch.tensor(g, dtype=torch.long) for g in groups],
                "num_views": counts.pop(),
                "labels": torch.from_numpy(np.vstack(labels_bev)).long(),
            }

        # Concatenate along batch dimension (images stay uint8, normalized on GPU)
        row_starts = np.cumsum([0] + [len(x) for x in images])
        images = torch.cat(images, 0)
        labels_bev = torch.from_numpy(np.vstack(labels_bev)).long()
        im_pos_emb = torch.from_numpy(np.vstack(im_pos_emb)).float()

        # Prepare output variables
        out = {
            "images": images,
            "labels": labels_bev,
            "im_pos_emb": im_pos_emb,
        }

        if ovie is not None:
            # OVIE rows, indexed into the concatenated images (item i's rows start at the sum
            # of the earlier items' row counts) -- the layout CollateTokenizer emits too.
            recs = [(int(row_starts[i]) + r["row"], r) for i, rows in enumerate(ovie) for r in rows]
            if recs:
                out["ovie_input"] = torch.stack([r["input"] for _, r in recs])   # (N, 3, S, S) uint8
                out["ovie_pose"] = torch.stack([r["pose"] for _, r in recs])     # (N, 4, 4)
                out["ovie_warp"] = torch.stack([r["warp"] for _, r in recs])     # (N, 3, 3)
                out["ovie_index"] = torch.tensor([j for j, _ in recs], dtype=torch.long)
                out["ovie_dz"] = torch.tensor([r["dz"] for _, r in recs])         # (N,) metres

        return out


class CollateTokenizer:
    """Collate function of ImPcDataset (tokenizer pretraining).

    - images: (B, 3, H, W) uint8
    - im_pos_emb: (B, 6, H / ps, W / ps)
    - pairing_images: (N_points_total, 3) with (batch_idx, row, col)
    - bev_proj: (N_points_total,) BEV cell of each point
    - teacher_image: (B, 3, kH, kW) uint8, when the dataset renders one
    - ovie_*: the vertical camera moves of the batch, when there are some
    """

    def __call__(self, list_data):
        # Extract all data
        list_of_data = (list(data) for data in zip(*list_data))
        images, pairing_images, im_pos_emb, bev_proj, teacher_image, ovie = list_of_data

        # Stack images; kept uint8 (4x less pinned memory / H2D bandwidth),
        # normalized to [0, 1] on GPU.
        images = torch.cat(images, 0)  # (B, 3, H, W)

        im_pos_emb = torch.stack([torch.from_numpy(emb) if isinstance(emb, np.ndarray) else emb
                                  for emb in im_pos_emb], 0).float()  # (B, C, H, W)

        # Concatenate pairing_images, writing the batch index in the first column
        pairing_images_batched = []
        for batch_idx, pairing in enumerate(pairing_images):
            pairing_with_batch = pairing.copy()
            pairing_with_batch[:, 0] = batch_idx
            pairing_images_batched.append(pairing_with_batch)
        pairing_images_concat = np.concatenate(pairing_images_batched, axis=0)  # (N_points_total, 3)
        pairing_images_concat = torch.from_numpy(pairing_images_concat).long()

        # Concatenate bev_proj: (1, N_points) each -> (N_points_total,)
        bev_proj_concat = np.concatenate([proj for proj in bev_proj], axis=1)
        bev_proj_concat = torch.from_numpy(bev_proj_concat).long().squeeze(0)

        out = {
            "images": images,
            "im_pos_emb": im_pos_emb,
            "pairing_images": pairing_images_concat,
            "bev_proj": bev_proj_concat,
        }
        # Higher-resolution teacher view: pairing_images then indexes THIS image, and the model
        # reads its patch grid from teacher_image.shape.
        if teacher_image[0] is not None:
            out["teacher_image"] = torch.cat(teacher_image, 0)  # (B, 3, kH, kW) uint8
        # OVIE-moved rows: the model renders them and overwrites those rows of images /
        # teacher_image (which hold the unmoved views until then).
        ovie_rows = [i for i, o in enumerate(ovie) if o is not None]
        if ovie_rows:
            out["ovie_input"] = torch.stack([ovie[i]["input"] for i in ovie_rows])  # (N, 3, S, S) uint8
            out["ovie_pose"] = torch.stack([ovie[i]["pose"] for i in ovie_rows])    # (N, 4, 4)
            out["ovie_warp"] = torch.stack([ovie[i]["warp"] for i in ovie_rows])    # (N, 3, 3)
            out["ovie_index"] = torch.tensor(ovie_rows, dtype=torch.long)          # (N,)
            out["ovie_dz"] = torch.tensor([ovie[i]["dz"] for i in ovie_rows])      # (N,) metres
        return out
