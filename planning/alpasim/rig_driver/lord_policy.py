"""A LoRD planner behind the driver's policy boundary: ``predict_batch(list[InferenceInput]) -> list[Prediction]``.

Same model and inputs as the nav123d evaluation (``planning/nav123d/lord_agents``): every camera of the rig is
re-rendered as the full grid of virtual cameras, with the Plücker rays of its patches in the frame of the
pretraining. On AlpaSim's nuPlan track the rig frame is that frame: nuPlan's rear axle, x forward, y left, z up.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass

import cv2
import numpy as np
import torch
from lord_agents.planner import build_planner, load_checkpoint
from lord_agents.views import rig_views
from omegaconf import OmegaConf

NUPLAN_REAR_AXLE_HEIGHT = 0.4385  # m above the road: the origin of the rig frame
# The centres of the virtual cameras stay within this elevation of the horizon, the band they cover on
# nuPlan's cameras: a rig whose cameras look up or down is read at the elevations seen in training.
ELEVATION_BAND_DEG = 12.3
THREADS = 4  # per driver: several shards share a node


@dataclass(frozen=True)
class InferenceInput:
    images: Mapping[str, np.ndarray]  # camera id -> (H, W, 3) uint8 RGB
    rig: Mapping[str, Mapping]  # camera id -> {"camera_to_rig" (4, 4), "K" (3, 3), "hw"}: RigViews.rig
    command_one_hot: np.ndarray
    velocity_xy: np.ndarray
    acceleration_xy: np.ndarray


@dataclass(frozen=True)
class Prediction:
    trajectory: np.ndarray  # (8, 3): x, y, heading in the rig frame, every 0.5 s


class LoRDPolicy:
    def __init__(self, agent_config: str, checkpoint: str) -> None:
        """:param agent_config: a file of planning/nav123d/config/agent
        :param checkpoint: the Lightning checkpoint of the NAVSIM training"""
        cv2.setNumThreads(THREADS)  # OpenCV renders the virtual cameras
        self.cfg = OmegaConf.load(agent_config).config
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.planner = load_checkpoint(build_planner(self.cfg), checkpoint).to(self.device).eval()
        self.rig_to_ray = np.eye(4)
        self.rig_to_ray[2, 3] = NUPLAN_REAR_AXLE_HEIGHT - float(self.cfg.ray_origin_height_above_road)

    def features(self, request: InferenceInput) -> dict[str, torch.Tensor]:
        cameras = []
        for cam, calib in request.rig.items():
            image = request.images[cam]
            if image.shape[:2] != tuple(calib["hw"]):
                raise ValueError(f"{cam}: image {image.shape[1]}x{image.shape[0]}, calibration for {calib['hw'][1]}x{calib['hw'][0]}")
            cameras.append((image, calib["K"], self.rig_to_ray @ calib["camera_to_rig"]))
        features, _ = rig_views(cameras, self.cfg.tiling_focal, self.cfg.tile_patches, elevation_band_deg=ELEVATION_BAND_DEG)
        features["velocity"] = torch.as_tensor(request.velocity_xy, dtype=torch.float32)
        features["acceleration"] = torch.as_tensor(request.acceleration_xy, dtype=torch.float32)
        features["command"] = torch.as_tensor(request.command_one_hot, dtype=torch.float32)
        return features

    @torch.no_grad()
    def predict_batch(self, requests: list[InferenceInput]) -> list[Prediction]:
        out = []
        for request in requests:
            features = {k: v.unsqueeze(0).to(self.device) for k, v in self.features(request).items()}
            trajectory = self.planner(features)["trajectory"][0].float().cpu().numpy()
            if trajectory.shape != (8, 3) or not np.isfinite(trajectory).all():
                raise ValueError(f"bad trajectory {trajectory.shape}")
            out.append(Prediction(trajectory=trajectory))
        return out
