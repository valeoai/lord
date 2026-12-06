"""The official GTRS-Dense (NVlabs/GTRS, V2-99) as an inference agent of this NAVSIM v1 harness.

GTRSAgent's ``__init__`` passes ``trajectory_sampling`` to its base, which NAVSIM v2's AbstractAgent takes and
ours does not. ``_V1Base`` sits between GTRSAgent and AbstractAgent in the MRO and drops it, so GTRSAgent,
its model, feature builder and forward run unchanged. The model predicts 40 poses at 0.1 s:
``trajectory_sampling_for_eval`` tells the multi-GPU scorer so (see AgentLightningModule.predict_step).

The checkpoint is loaded with GTRSAgent's rule (the vocabulary from ``vocab_path``, not from the checkpoint),
then every other missing or unexpected key is an error: GTRSAgent itself loads with ``strict=False``.
"""

from typing import Any, Dict

import torch

from navsim.agents.backbones.vov import VoVNet
from navsim.agents.abstract_agent import AbstractAgent
from navsim.agents.gtrs_dense.gtrs_agent import GTRSAgent
from navsim.agents.gtrs_dense.hydra_config import HydraConfig


class _V1Base(AbstractAgent):
    def __init__(self, trajectory_sampling=None, **kwargs):
        super().__init__(**kwargs)


class GTRSOfficialAgent(GTRSAgent, _V1Base):
    def __init__(self, config: HydraConfig, lr: float = 0.0, checkpoint_path: str = None, pdm_gt_path=None):
        # HydraBackbone always calls VoVNet.init_weights (the DD3D init from vov_ckpt); without vov_ckpt it would
        # open '': skip it, the checkpoint carries every weight.
        init_weights = VoVNet.init_weights
        if not config.vov_ckpt:
            VoVNet.init_weights = lambda self: None
        try:
            super().__init__(config=config, lr=lr, checkpoint_path=checkpoint_path, pdm_gt_path=pdm_gt_path)
        finally:
            VoVNet.init_weights = init_weights
        self.trajectory_sampling_for_eval = config.trajectory_sampling

    def initialize(self) -> None:
        state_dict: Dict[str, Any] = torch.load(self._checkpoint_path, map_location="cpu", weights_only=False)["state_dict"]
        state_dict = {k.replace("agent.", ""): v for k, v in state_dict.items() if "model._trajectory_head.vocab" not in k}
        msg = self.load_state_dict(state_dict, strict=False)
        missing = [k for k in msg.missing_keys if "_trajectory_head.vocab" not in k]
        if missing or msg.unexpected_keys:
            raise RuntimeError(f"GTRS checkpoint mismatch: missing {missing[:10]}, unexpected {msg.unexpected_keys[:10]}")
        print(f"Loaded official GTRS checkpoint {self._checkpoint_path} ({len(state_dict)} tensors)")
