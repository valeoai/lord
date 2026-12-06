"""GTRS-Dense with the LoRD tokenizer as its perception: the "GTRS + ours" planner.

Everything downstream of the image features is the vendored NVlabs/GTRS code, unchanged: the
16,384-trajectory vocabulary, the trajectory head (HydraTrajHead: vocabulary embedding, transformer
decoder over the scene features, one head per PDM sub-score + imitation), the loss
(hydra_kd_imi_agent_loss_dropout, GTRSAgent.compute_loss), the selection rule and the optimizer
(GTRSAgent.get_optimizers). The scorer targets are GTRS's real-PDM sub-scores of the vocabulary on
navtrain (navtrain_16384.pkl), read from a memory-mapped score store (convert_gtrs_scores.py) because
the 30 GB pickle cannot be loaded by every rank and dataloader worker.

What changes is the perception, nothing else:

- GTRS-Dense: the 3 front cameras (l0, f0, r0) stitched into one 2048x512 image, DD3D V2-99 (VoVNet),
  its 16x64 feature map projected to tf_d_model plus a learned position embedding -> 1,024 keys/values.
- here: the SAME 3 cameras (by default; ``cameras`` selects others), as virtual-pinhole tiles at f 900 through each lens (DrivoRFeatureBuilder:
  random tiles in training, the fixed grid otherwise), the pretrained SceneTokenizer (DINOv2 ViT-S +
  cross-attention, LoRA, built by DrivoRModel's own methods) -> its tokens projected to tf_d_model
  plus a learned per-token embedding -> num_tokens keys/values.

Rays: DrivoRFeatureBuilder builds them from OpenScene's sensor2lidar, whose "lidar" frame is the nuPlan
rear axle (lidar2ego is the identity), the frame the nuPlan tokenizer was pretrained in.

Ego status: GTRS's own (driving command, velocity, acceleration of the current frame), as a tensor
rather than GTRS's one-element list so that it batches in every code path of this repo.
"""

import json
import logging
from pathlib import Path
from typing import Any, Dict, List

import numpy as np
import pytorch_lightning as pl
import torch
import torch.nn as nn
from omegaconf import OmegaConf
from pytorch_lightning.callbacks import ModelCheckpoint

from navsim.agents.abstract_agent import AbstractAgent
from navsim.agents.drivoR.drivor_features import DrivoRFeatureBuilder
from navsim.agents.drivoR.tokenizer_encoder import TokenizerEncoder
from navsim.agents.gtrs_dense.gtrs_agent import GTRSAgent, hydra_kd_imi_agent_loss_dropout
from navsim.agents.gtrs_dense.hydra_config import HydraConfig
from navsim.agents.gtrs_dense.hydra_model import HydraTrajHead
from navsim.common.dataclasses import AgentInput, Scene, SensorConfig
from navsim.planning.training.abstract_feature_target_builder import AbstractFeatureBuilder, AbstractTargetBuilder

log = logging.getLogger(__name__)

# drivoR's agent defaults: the tokenizer / tiling keys of `tok_config` override them.
_DRIVOR_YAML = Path(__file__).resolve().parents[2] / "planning/script/config/common/agent/drivoR.yaml"
_ALL_CAMERAS = ("cam_f0", "cam_l0", "cam_l1", "cam_l2", "cam_r0", "cam_r1", "cam_r2", "cam_b0")


class ScoreStore:
    """{token: {metric: float32 [vocab]}} over the shard directories written by convert_gtrs_scores.py.

    Each shard holds tokens.json (row order), meta.json (vocab size, metrics, dtype) and one
    <metric>.bin file [rows, vocab]. float16 keeps 0, 0.5 and 1 exact, which GTRS's three_to_two_classes
    compares against. Opened lazily, so every dataloader worker and DDP rank maps the files itself."""

    def __init__(self, root):
        self.root = Path(root)
        self._shards = sorted(p for p in self.root.glob("shard_*") if (p / "done").exists())
        if not self._shards:
            raise FileNotFoundError(f"no finished shard under {self.root}")
        meta = json.loads((self._shards[0] / "meta.json").read_text())
        self.vocab_size, self.metrics, self.dtype = meta["vocab_size"], meta["metrics"], np.dtype(meta["dtype"])
        self._where = {}
        for k, shard in enumerate(self._shards):
            for row, token in enumerate(json.loads((shard / "tokens.json").read_text())):
                self._where[token] = (k, row)
        self._maps = None

    def _open(self):
        self._maps = []
        for shard in self._shards:
            n = len(json.loads((shard / "tokens.json").read_text()))
            self._maps.append({m: np.memmap(shard / f"{m}.bin", dtype=self.dtype, mode="r",
                                            shape=(n, self.vocab_size)) for m in self.metrics})

    def __len__(self):
        return len(self._where)

    def __contains__(self, token):
        return token in self._where

    def __getitem__(self, token) -> Dict[str, np.ndarray]:
        if self._maps is None:
            self._open()
        k, row = self._where[token]
        return {m: self._maps[k][m][row].astype(np.float32) for m in self.metrics}


class TokHydraModel(nn.Module):
    """HydraModel's forward with the scene features from TokenizerEncoder instead of the VoVNet."""

    def __init__(self, config: HydraConfig, tok_config):
        super().__init__()
        self._config = config
        self._backbone = TokenizerEncoder(tok_config, config.tf_d_model)
        self._keyval_embedding = nn.Embedding(self._backbone.num_tokens, config.tf_d_model)
        self._status_encoding = nn.Linear((4 + 2 + 2) * config.num_ego_status, config.tf_d_model)
        self._trajectory_head = HydraTrajHead(
            num_poses=config.trajectory_sampling.num_poses,
            d_ffn=config.tf_d_ffn,
            d_model=config.tf_d_model,
            nhead=config.vadv2_head_nhead,
            nlayers=config.vadv2_head_nlayers,
            vocab_path=config.vocab_path,
            config=config,
        )

    def forward(self, features: Dict[str, torch.Tensor], interpolated_traj=None) -> Dict[str, torch.Tensor]:
        status_encoding = self._status_encoding(features["status_feature"])
        keyval = self._backbone(features["image"], features["cam_emb"])
        keyval = keyval + self._keyval_embedding.weight[None]
        return self._trajectory_head(keyval, status_encoding, interpolated_traj)


class TokGTRSFeatureBuilder(AbstractFeatureBuilder):
    """drivoR's tiled cameras + rays, and GTRS's ego status."""

    def __init__(self, tok_config):
        self._tiles = DrivoRFeatureBuilder(tok_config)

    def set_split(self, split: str) -> None:
        # run_training_full marks the training set's builders "train" (random tiles); else the fixed grid.
        self._tiles.set_split(split)

    def get_unique_name(self) -> str:
        return "tok_gtrs_feature"

    def compute_features(self, agent_input: AgentInput) -> Dict[str, torch.Tensor]:
        camera = self._tiles._get_camera_feature(agent_input)
        ego = agent_input.ego_statuses[-1]
        status = torch.cat([torch.tensor(ego.driving_command, dtype=torch.float32),
                            torch.tensor(ego.ego_velocity, dtype=torch.float32),
                            torch.tensor(ego.ego_acceleration, dtype=torch.float32)])
        return {"image": camera["image"], "cam_emb": camera["cam_emb"], "status_feature": status}


class ExpertTrajectoryTargetBuilder(AbstractTargetBuilder):
    """The expert trajectory at 0.5 s, plus the scene's row of the score store (score_<metric>, float16 [vocab]).

    GTRSAgent.compute_loss reads the store in the training step, on the main process: 9 metrics x 22 tokens of
    32 KB random reads per step from GPFS took ~5.6 s of a ~7.7 s step (smoke 2671089). Read here, the dataloader
    workers fetch them in parallel ahead of the step. Same values (the store is float16, as GTRS's targets)."""

    def __init__(self, store: "ScoreStore" = None):
        self._store = store

    def get_unique_name(self) -> str:
        return "tok_gtrs_target"

    def compute_targets(self, scene: Scene) -> Dict[str, torch.Tensor]:
        future = scene.get_future_trajectory(num_trajectory_frames=int(4 // 0.5))
        targets = {"trajectory": torch.tensor(future.poses)}
        token = scene.scene_metadata.initial_token
        if self._store is not None and token in self._store:
            k, row = self._store._where[token]
            if self._store._maps is None:
                self._store._open()
            for m in self._store.metrics:
                targets[f"score_{m}"] = torch.from_numpy(np.array(self._store._maps[k][m][row]))
        return targets


class TokGTRSAgent(AbstractAgent):
    def __init__(self, config: HydraConfig, tok_config: Dict[str, Any], lr: float, cameras: List[str],
                 checkpoint_path: str = None, pdm_gt_path: str = None, num_gpus: int = None,
                 progress_bar: bool = None):
        super().__init__()
        # GTRSAgent.__init__'s settings (the loss weights its compute_loss reads), without its model.
        config.trajectory_pdm_weight = {
            "no_at_fault_collisions": 3.0, "drivable_area_compliance": 3.0,
            "time_to_collision_within_bound": 4.0, "ego_progress": 50.0 if config.regression_ep else 2.0,
            "driving_direction_compliance": 1.0, "lane_keeping": 2.0, "traffic_light_compliance": 3.0,
            "history_comfort": 1.0,
        }
        self._config = config
        self._lr = lr
        self.metrics = list(config.trajectory_pdm_weight.keys())
        self.backbone_wd = config.backbone_wd
        self.scheduler = config.scheduler
        self._checkpoint_path = checkpoint_path
        # 40 poses at 0.1 s: read by the batched predict step (agent_lightning_module) for Trajectory().
        self.trajectory_sampling_for_eval = config.trajectory_sampling

        base = OmegaConf.load(_DRIVOR_YAML).config
        self._tok_config = OmegaConf.merge(base, OmegaConf.create(dict(tok_config)))
        assert set(cameras) <= set(_ALL_CAMERAS), f"unknown cameras in {cameras}"
        self._cameras = {cam: [3] if cam in cameras else [] for cam in _ALL_CAMERAS}
        for cam, frames in self._cameras.items():
            self._tok_config[cam] = frames
        assert self._tok_config.tiling and self._tok_config.tokenizer_mode != "img_encoder"
        self.model = TokHydraModel(config, self._tok_config)
        self.vocab_pdm_score_full = ScoreStore(pdm_gt_path) if pdm_gt_path else None

    def name(self) -> str:
        return self.__class__.__name__

    def initialize(self) -> None:
        state_dict = torch.load(self._checkpoint_path, map_location="cpu", weights_only=False)["state_dict"]
        state_dict = {k.replace("agent.", "", 1): v for k, v in state_dict.items()}
        self.load_state_dict(state_dict, strict=True)

    def get_sensor_config(self) -> SensorConfig:
        return SensorConfig(**self._cameras, lidar_pc=[])

    def get_feature_builders(self) -> List[AbstractFeatureBuilder]:
        return [TokGTRSFeatureBuilder(self._tok_config)]

    def get_target_builders(self) -> List[AbstractTargetBuilder]:
        return [ExpertTrajectoryTargetBuilder(self.vocab_pdm_score_full)]

    def forward(self, features: Dict[str, torch.Tensor]) -> Dict[str, torch.Tensor]:
        return self.model(features)

    def compute_loss(self, features, targets, predictions, tokens=None):
        if all(f"score_{m}" in targets for m in self.metrics):  # prefetched by ExpertTrajectoryTargetBuilder
            scores = {m: targets[f"score_{m}"].float() for m in self.metrics}
            loss, loss_dict = hydra_kd_imi_agent_loss_dropout(targets, predictions, self._config, scores,
                                                              regression_ep=self._config.regression_ep,
                                                              three2two=self._config.three2two)
        else:
            if tokens is None:
                tokens = features["scenario_token"]
            loss, loss_dict = GTRSAgent.compute_loss(self, features, targets, predictions, tokens)
        return {"loss": loss, **loss_dict}

    get_optimizers = GTRSAgent.get_optimizers

    def get_training_callbacks(self) -> List[pl.Callback]:
        return [ModelCheckpoint(save_top_k=-1, save_last=True, every_n_epochs=1, save_on_train_epoch_end=True,
                                filename="{epoch:02d}-{step:05d}")]
