# SPDX-FileCopyrightText: Copyright (c) 2025 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
# http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
#
# Modified from navsim/agents/gtrs_dense/hydra_model.py of NVlabs/GTRS (92a740d): only HydraTrajHead, only its
# inference path in GTRS-Dense's released setting (normalize_vocab_pos, no NeRF encoding), and the vocabulary is
# allocated here and filled by the checkpoint instead of being read from a file.

import torch
import torch.nn as nn

from .attn import MemoryEffTransformer

SCORES = ("no_at_fault_collisions", "drivable_area_compliance", "time_to_collision_within_bound", "ego_progress",
          "driving_direction_compliance", "lane_keeping", "traffic_light_compliance")


class HydraTrajHead(nn.Module):
    def __init__(self, num_poses: int, d_ffn: int, d_model: int, nhead: int, nlayers: int, vocab_size: int):
        super().__init__()
        self.transformer = nn.TransformerDecoder(
            nn.TransformerDecoderLayer(d_model, nhead, d_ffn, dropout=0.0, batch_first=True), nlayers
        )
        self.vocab = nn.Parameter(torch.zeros(vocab_size, num_poses, 3), requires_grad=False)
        self.heads = nn.ModuleDict(
            {name: nn.Sequential(nn.Linear(d_model, d_ffn), nn.ReLU(), nn.Linear(d_ffn, 1)) for name in SCORES}
        )
        self.heads["imi"] = nn.Sequential(
            nn.Linear(d_model, d_ffn), nn.ReLU(), nn.Linear(d_ffn, d_ffn), nn.ReLU(), nn.Linear(d_ffn, 1)
        )
        self.encoder = MemoryEffTransformer(d_model=d_model, nhead=nhead, dim_feedforward=d_model * 4, dropout=0.0)
        self.pos_embed = nn.Sequential(nn.Linear(num_poses * 3, d_ffn), nn.ReLU(), nn.Linear(d_ffn, d_model))

    def forward(self, bev_feature, status_encoding) -> torch.Tensor:
        """Scene tokens (B, T, C) and the ego status embedding (B, C) -> the best trajectory of the vocabulary (B, num_poses, 3)."""
        vocab = self.vocab.data
        embedded_vocab = self.encoder(self.pos_embed(vocab.flatten(1))[None]).repeat(bev_feature.shape[0], 1, 1)
        dist_status = self.transformer(embedded_vocab, bev_feature) + status_encoding.unsqueeze(1)
        result = {name: head(dist_status).squeeze(-1) for name, head in self.heads.items()}
        scores = (
            0.03 * result["imi"].softmax(-1).log()
            + 0.1 * result["traffic_light_compliance"].sigmoid().log()
            + 0.1 * result["no_at_fault_collisions"].sigmoid().log()
            + 0.9 * result["drivable_area_compliance"].sigmoid().log()
            + 0.2 * result["driving_direction_compliance"].sigmoid().log()
            + 6.0 * (7.0 * result["time_to_collision_within_bound"].sigmoid() + 7.0 * result["ego_progress"].sigmoid()
                     + 3.0 * result["lane_keeping"].sigmoid()).log()
        )
        return vocab[scores.argmax(1)]
