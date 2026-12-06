"""Build a LoRD planner from its config (``config/agent/*.yaml``) and a NAVSIM training checkpoint."""

import torch

from .drivor import DrivoRLoRD
from .gtrs import GTRSLoRD

DECODERS = {"drivor": DrivoRLoRD, "gtrs_dense": GTRSLoRD}


def build_planner(config):
    return DECODERS[config.decoder](config)


def load_checkpoint(planner, path):
    """Strict load of the planner's weights from a Lightning checkpoint of planning/navsim."""
    prefix = planner.checkpoint_prefix
    checkpoint = torch.load(path, map_location="cpu", weights_only=False)
    state_dict = {k[len(prefix):]: v for k, v in checkpoint["state_dict"].items() if k.startswith(prefix)}
    if not state_dict:
        raise ValueError(f"no key with prefix {prefix!r} in {path}: not a checkpoint of this planner")
    planner.load_state_dict(state_dict, strict=True)
    return planner
