"""A LoRD planner trained on NAVSIM as a nav123d agent (inference only).

The agent needs nothing of nav123d but its base classes: point Hydra at ``planning/nav123d/config`` and put
``planning/nav123d`` and the LoRD repository on PYTHONPATH (``planning/nav123d/eval.sh``).
"""

from typing import Dict, List

import numpy as np
import torch
from omegaconf import DictConfig, OmegaConf
from py123d.datatypes import CameraID, ModalityType
from py123d.datatypes.sensors.base_camera import ALL_PINHOLE_CAMERA_IDS

from nav123d.agents.base_torch_agent import BaseFeatureBuilder, BaseTargetBuilder, BaseTorchAgent, DatasetSplit
from nav123d.api.base_agent_api import AgentAPI, ObservationType
from nav123d.api.utils.route_utils import _get_scene_api_from_agent_api
from nav123d.datatypes.trajectory import TrajectorySampling

from .planner import build_planner, load_checkpoint
from .views import rig_views

# Driving command, as the nav123d DrivoR agents derive it: the heading change of the logged future at 50 m
# (30 m when the log is shorter, else after 3 s), left / right beyond 20 degrees.
_COMMAND_DISTANCES_M = (50.0, 30.0)
_COMMAND_HORIZON_S = 3.0
_COMMAND_MAX_LOOKUP_S = 60.0
_COMMAND_HEADING_RAD = float(np.deg2rad(20.0))


def _wrap_to_pi(angle: float) -> float:
    return float((angle + np.pi) % (2.0 * np.pi) - np.pi)


class LoRDFeatureBuilder(BaseFeatureBuilder):
    """py123d AgentAPI -> the virtual cameras of the rig with their rays, and the ego status of the current frame."""

    def __init__(self, config) -> None:
        self._config = config
        cameras = config.cameras
        self._cameras = None if cameras == "all" else [CameraID[str(c).upper()] for c in cameras]

    def get_unique_name(self) -> str:
        """Inherited, see superclass."""
        cameras = "all" if self._cameras is None else "-".join(c.serialize() for c in self._cameras)
        rows, cols = self._config.tile_patches
        return f"lord_f{self._config.tiling_focal:g}_p{rows}x{cols}_{cameras}"

    def compute_features(self, agent_api: AgentAPI, split: DatasetSplit = DatasetSplit.TEST) -> Dict[str, torch.Tensor]:
        """Inherited, see superclass."""
        features, _ = rig_views(self._load_cameras(agent_api), self._config.tiling_focal, self._config.tile_patches)
        # The last ego state the agent may see (at or just before the current frame).
        now_us = agent_api.get_all_ego_state_se3_timestamps(include_history=True)[-1].time_us
        ego = agent_api.get_ego_state_se3_at_timestamp(now_us, criteria="nearest")
        features["velocity"] = torch.tensor(ego.dynamic_state_se3.velocity_2d.array, dtype=torch.float32)
        features["acceleration"] = torch.tensor(ego.dynamic_state_se3.acceleration_2d.array, dtype=torch.float32)
        features["command"] = self._driving_command(agent_api)
        return features

    def _load_cameras(self, agent_api: AgentAPI):
        """``(image, K, camera_to_ray)`` of the configured cameras the dataset has, at native resolution."""
        ego = agent_api.get_ego_state_se3_at_iteration(0)
        # Ray frame: the rear axle re-seated at a fixed height above the road. py123d's rear-axle frame is on the
        # road for some fleets (nuScenes, WOD) and at the wheel centre for others (0.30 m on AV2, 0.44 m on nuPlan);
        # the height of a log's frame follows from its vehicle metadata.
        m = ego.metadata
        height = m.height / 2.0 - (m.center_to_imu_se3.z - m.rear_axle_to_imu_se3.z)
        global_to_ray = np.eye(4)
        global_to_ray[2, 3] = float(height) - float(self._config.ray_origin_height_above_road)
        global_to_ray = global_to_ray @ ego.rear_axle_se3.inverse.transformation_matrix

        available = set(agent_api.available_camera_ids)
        cameras = []
        for camera_id in ALL_PINHOLE_CAMERA_IDS if self._cameras is None else self._cameras:
            if camera_id not in available:
                continue
            camera = agent_api.get_camera_at_iteration(0, camera_id, scale=None, target_size=None)
            if camera is None or camera.image is None or camera.metadata.intrinsics is None:
                continue
            K = np.asarray(camera.metadata.intrinsics.camera_matrix, dtype=np.float64)
            cameras.append((camera.image, K, global_to_ray @ camera.camera_to_global_se3.transformation_matrix))
        assert cameras, "none of the configured cameras is available in this scene"
        return cameras

    def _driving_command(self, agent_api: AgentAPI) -> torch.Tensor:
        """One-hot (LEFT, STRAIGHT, RIGHT, UNKNOWN). NAVSIM's command comes from the route, which several
        datasets do not have, so it is read from the logged future of the ego."""
        one_hot = torch.zeros(4, dtype=torch.float32)
        ego = agent_api.get_ego_state_se3_at_iteration(0)
        if ego is None:
            one_hot[3] = 1.0
            return one_hot
        scene_api = _get_scene_api_from_agent_api(agent_api)
        yaw, now_us = float(ego.rear_axle_se2.yaw), ego.timestamp.time_us
        states = list(scene_api.get_modality_between_timestamps(
            now_us, now_us + int(_COMMAND_MAX_LOOKUP_S * 1e6), ModalityType.EGO_STATE_SE3, inclusive="both"))

        delta_yaw = None
        if len(states) >= 2:
            xy = np.array([[s.rear_axle_se2.x, s.rear_axle_se2.y] for s in states], dtype=np.float64)
            arc = np.concatenate([[0.0], np.cumsum(np.linalg.norm(np.diff(xy, axis=0), axis=1))])
            distance = next((d for d in _COMMAND_DISTANCES_M if float(arc[-1]) >= d), None)
            if distance is not None:
                delta_yaw = _wrap_to_pi(float(states[int(np.searchsorted(arc, distance))].rear_axle_se2.yaw) - yaw)
        if delta_yaw is None:
            future = scene_api.get_ego_state_se3_at_timestamp(now_us + int(_COMMAND_HORIZON_S * 1e6), criteria="nearest")
            if future is None:
                one_hot[3] = 1.0
                return one_hot
            delta_yaw = _wrap_to_pi(float(future.rear_axle_se2.yaw) - yaw)
        one_hot[0 if delta_yaw > _COMMAND_HEADING_RAD else 2 if delta_yaw < -_COMMAND_HEADING_RAD else 1] = 1.0
        return one_hot


class LoRDAgent(BaseTorchAgent):
    def __init__(self, config, checkpoint_path: str,
                 trajectory_sampling: TrajectorySampling = TrajectorySampling(time_horizon=4, interval_length=0.5)) -> None:
        """:param config: ``config`` block of ``config/agent/*.yaml``
        :param checkpoint_path: Lightning checkpoint of the NAVSIM training (planning/navsim/rows)"""
        super().__init__(trajectory_sampling=trajectory_sampling)
        self._config = config if isinstance(config, DictConfig) else OmegaConf.create(config)
        self._checkpoint_path = checkpoint_path
        self.planner = build_planner(self._config)

    def name(self) -> str:
        """Inherited, see superclass."""
        return f"LoRD_{self._config.decoder}"

    def initialize(self) -> None:
        """Inherited, see superclass."""
        load_checkpoint(self.planner, self._checkpoint_path)

    def get_observation_type(self) -> ObservationType:
        """Inherited, see superclass."""
        return ObservationType.SENSOR

    def get_feature_builders(self) -> List[BaseFeatureBuilder]:
        """Inherited, see superclass."""
        return [LoRDFeatureBuilder(self._config)]

    def get_target_builders(self) -> List[BaseTargetBuilder]:
        """Inference only: no targets."""
        return []

    def forward(self, features: Dict[str, torch.Tensor]) -> Dict[str, torch.Tensor]:
        """Inherited, see superclass."""
        return self.planner(features)

    def compute_loss(self, *args, **kwargs):
        raise NotImplementedError("inference only: train with planning/navsim")

    def get_optimizers(self, *args, **kwargs):
        raise NotImplementedError("inference only: train with planning/navsim")
