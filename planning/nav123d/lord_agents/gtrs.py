"""LoRD + GTRS-Dense: GTRS-Dense's trajectory scorer on LoRD scene tokens (inference only).

The scorer (``gtrs_dense/hydra_head.py``, from NVlabs/GTRS, see VENDORED.md) ranks a fixed vocabulary of
16384 trajectories of 40 poses at 10 Hz. The vocabulary is a parameter of the head, so it comes with the
checkpoint.
"""

import torch
import torch.nn as nn

from .encoder import LoRDEncoder
from .gtrs_dense.hydra_head import HydraTrajHead

POSES = 40  # 4 s at 10 Hz


class GTRSLoRD(nn.Module):
    checkpoint_prefix = "agent.model."  # of this model in a checkpoint of planning/navsim/rows/gtrs_lord_b.sh

    def __init__(self, config):
        super().__init__()
        d_model = config.tf_d_model
        self._backbone = LoRDEncoder(config, out_dim=d_model)
        self._keyval_embedding = nn.Embedding(self._backbone.num_tokens, d_model)
        self._status_encoding = nn.Linear(4 + 2 + 2, d_model)
        self._trajectory_head = HydraTrajHead(
            num_poses=POSES, d_ffn=config.tf_d_ffn, d_model=d_model, nhead=config.vadv2_head_nhead,
            nlayers=config.vadv2_head_nlayers, vocab_size=config.vocab_size,
        )

    def forward(self, features):
        """Same inputs as ``DrivoRLoRD.forward`` -> ``trajectory`` (B, 8, 3): the selected trajectory every 0.5 s."""
        status = torch.cat([features["command"], features["velocity"], features["acceleration"]], dim=-1)
        keyval = self._backbone.encode(features["image"], features["cam_emb"]) + self._keyval_embedding.weight[None]
        trajectory = self._trajectory_head(keyval, self._status_encoding(status))
        return {"trajectory": trajectory[:, 4::5]}
