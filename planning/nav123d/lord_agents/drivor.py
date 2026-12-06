"""LoRD + DrivoR: DrivoR's trajectory decoder and scorer on LoRD scene tokens (inference only).

The decoder is the one of valeoai/DrivoR (``drivor_decoder/``, see VENDORED.md), in the setting of the
paper: one query per proposal, the ego status of the current frame, six predicted sub-scores.
"""

import torch
import torch.nn as nn

from .drivor_decoder.mlp import MLP
from .drivor_decoder.transformer_decoder import TransformerDecoder, TransformerDecoderScorer
from .encoder import LoRDEncoder

SCORES = ("no_at_fault_collisions", "drivable_area_compliance", "time_to_collision_within_bound", "ego_progress",
          "driving_direction_compliance", "comfort")


class Scorer(nn.Module):
    """The score heads of DrivoR's ``Scorer``: one logit per proposal and sub-score."""

    def __init__(self, d_model: int, d_ffn: int):
        super().__init__()
        self.pred_score = nn.ModuleDict(
            {name: nn.Sequential(nn.Linear(d_model, d_ffn), nn.ReLU(), nn.Linear(d_ffn, 1)) for name in SCORES}
        )

    def forward(self, x):
        return {name: head(x).squeeze(-1) for name, head in self.pred_score.items()}


class DrivoRLoRD(LoRDEncoder):
    checkpoint_prefix = "agent._drivor_model."  # of this model in a checkpoint of planning/navsim/rows/drivor_lord_s.sh

    def __init__(self, config):
        d_model, d_ffn = config.tf_d_model, config.tf_d_ffn
        super().__init__(config, out_dim=d_model)
        self._config = config
        self.num_poses = config.num_poses
        self.hist_encoding = nn.Linear(11, d_model)
        self.init_feature = nn.Embedding(config.proposal_num, d_model)
        self.trajectory_decoder = TransformerDecoder(proj_drop=0.1, drop_path=0.2, config=config)
        self.scorer_attention = TransformerDecoderScorer(
            num_layers=config.scorer_ref_num, d_model=d_model, proj_drop=0.1, drop_path=0.2, config=config
        )
        self.pos_embed = nn.Sequential(nn.Linear(self.num_poses * 3, d_ffn), nn.ReLU(), nn.Linear(d_ffn, d_model))
        # one head per refinement step; the last one gives the proposals
        self.traj_head = nn.ModuleList([MLP(d_model, d_ffn, self.num_poses * 3) for _ in range(config.ref_num + 1)])
        self.scorer = Scorer(d_model, d_ffn)

    def forward(self, features):
        """``image``, ``cam_emb`` (see ``LoRDEncoder.encode``), ``velocity`` (B, 2), ``acceleration`` (B, 2),
        ``command`` (B, 4) -> ``trajectory`` (B, num_poses, 3): x, y, heading in the ego frame, every 0.5 s."""
        velocity, acceleration, command = features["velocity"], features["acceleration"], features["command"]
        # NAVSIM's ego status of the current frame: its pose in its own frame (zero), velocity, acceleration, command
        status = torch.cat([velocity.new_zeros(velocity.shape[0], 3), velocity, acceleration, command], dim=-1)
        ego_token = self.hist_encoding(status)[:, None]
        scene_tokens = self.encode(features["image"], features["cam_emb"])

        queries = self.trajectory_decoder(ego_token + self.init_feature.weight[None], scene_tokens)[-1]
        proposals = self.traj_head[-1](queries).reshape(queries.shape[0], -1, self.num_poses, 3)

        scored = self.scorer_attention(self.pos_embed(proposals.flatten(2)), scene_tokens) + ego_token
        logit = self.scorer(scored)
        c = self._config
        pdm_score = (
            c.noc * logit["no_at_fault_collisions"].sigmoid().log()
            + c.dac * logit["drivable_area_compliance"].sigmoid().log()
            + c.ddc * logit["driving_direction_compliance"].sigmoid().log()
            + (c.ttc * logit["time_to_collision_within_bound"].sigmoid() + c.ep * logit["ego_progress"].sigmoid()
               + c.comfort * logit["comfort"].sigmoid()).log()
        )
        best = pdm_score.argmax(dim=1)
        return {"trajectory": proposals[torch.arange(len(best)), best], "proposals": proposals, "pdm_score": pdm_score}
