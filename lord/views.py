"""From the cameras of a rig to the inputs of LoRD: the virtual cameras of every camera and the Plücker rays of their patches.

Every camera is re-rendered as ideal pinholes of ``tile_patches`` x 14 pixels at ``tiling_focal``
(``lord.geometry``); the number of virtual cameras follows from the camera's field of view. Rays are
expressed in the *ray frame*, the ego frame the model was trained in: x forward, y left, z up, origin at the
rear axle projected on the road (planners trained on NAVSIM: at nuPlan's rear axle).
"""

import dataclasses
import math

import numpy as np
import torch

from lord.geometry.tiling import fixed_grid_tile_specs
from lord.geometry.virtual_pinhole import render_tiles

PATCH = 14  # DINOv2 ViT/14
MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32)
STD = np.array([0.229, 0.224, 0.225], dtype=np.float32)


def plucker_rays(cam_Ks, ray_to_cams, width, height):
    """Plücker coordinates (direction, moment) of the ray through each patch centre.

    :param cam_Ks: N intrinsics (3, 3) of images of ``width`` x ``height`` pixels
    :param ray_to_cams: N transforms (4, 4) from the ray frame to each camera (x right, y down, z forward)
    :return: (N, 6, height // 14, width // 14) float32
    """
    rows, cols = height // PATCH, width // PATCH
    y, x = np.meshgrid((np.arange(rows) + 0.5) * PATCH, (np.arange(cols) + 0.5) * PATCH, indexing="ij")
    pixels = np.stack([x.ravel(), y.ravel(), np.ones(rows * cols)], axis=0)  # (3, P)
    rays = []
    for K, ray_to_cam in zip(cam_Ks, ray_to_cams):
        rotation, translation = ray_to_cam[:3, :3], ray_to_cam[:3, 3]
        direction = np.linalg.inv(K) @ pixels
        direction /= np.linalg.norm(direction, axis=0, keepdims=True)
        direction = rotation.T @ direction
        centre = -rotation.T @ translation  # of the camera, in the ray frame
        moment = np.cross(np.broadcast_to(centre[:, None], direction.shape).T, direction.T).T
        rays.append(np.concatenate([direction, moment], axis=0).reshape(6, rows, cols))
    return torch.from_numpy(np.stack(rays)).float()


def clamp_elevation(specs, camera_to_ray, K, height, band_deg):
    """Keep the centres of the virtual cameras within ``band_deg`` of the horizon, whatever the mount
    of the camera, and inside its frustum (the camera's own grid is centred on its optical axis)."""
    elevation = math.degrees(math.asin(np.clip(camera_to_ray[2, 2], -1.0, 1.0)))  # of the optical axis
    reach = max(0.0, math.degrees(math.atan(height / (2.0 * K[1, 1])) - math.atan(specs[0].H_t / (2.0 * specs[0].f_c))))
    return [
        dataclasses.replace(s, phi_deg=max(-reach, min(reach, max(-band_deg - elevation, min(band_deg - elevation, s.phi_deg)))))
        for s in specs
    ]


def rig_views(cameras, tiling_focal, tile_patches, elevation_band_deg=None, normalize=True):
    """Model inputs of one frame of a rig.

    :param cameras: ``[(image (H, W, 3) uint8 RGB, K (3, 3), camera_to_ray (4, 4)), ...]``, ideal pinholes
    :param tiling_focal: focal of the virtual cameras, in pixels
    :param tile_patches: ``(rows, cols)`` patches of a virtual camera
    :param elevation_band_deg: see :func:`clamp_elevation`; ``None`` keeps each camera's own grid
    :param normalize: ImageNet normalisation, what the planners feed their encoder. ``False`` gives images in
        [0, 1], what ``SceneTokenizer`` takes (pretraining, segmentation, detection).
    :return: ``image`` (N, 3, rows * 14, cols * 14), ``cam_emb`` (N, 6, rows, cols), and the number of virtual
        cameras of each camera
    """
    rows, cols = (int(v) for v in tile_patches)
    images, tile_Ks, ray_to_tiles, counts = [], [], [], []
    for image, K, camera_to_ray in cameras:
        K = np.asarray(K, dtype=np.float64)
        height, width = image.shape[:2]
        specs = fixed_grid_tile_specs(
            f_src=float(K[0, 0]), W_src=width, H_src=height, n_w=cols, n_h=rows, f_c=float(tiling_focal), patch_size=PATCH
        )
        if elevation_band_deg is not None:
            specs = clamp_elevation(specs, camera_to_ray, K, height, float(elevation_band_deg))
        # one canonical focal for every rig: a camera of lower focal is upsampled
        for spec, (tile, _valid) in zip(specs, render_tiles(image, K, specs, allow_upsample=True)):
            tile_to_camera = np.eye(4)
            tile_to_camera[:3, :3] = spec.R_tile
            tile = np.asarray(tile, dtype=np.float32) / 255.0
            images.append(torch.from_numpy((tile - MEAN) / STD if normalize else tile).permute(2, 0, 1))
            tile_Ks.append(spec.K_tile)
            ray_to_tiles.append(np.linalg.inv(camera_to_ray @ tile_to_camera))
        counts.append(len(specs))
    return {"image": torch.stack(images), "cam_emb": plucker_rays(tile_Ks, ray_to_tiles, cols * PATCH, rows * PATCH)}, counts
