# Third-party code in this package

- `drivor_decoder/{transformer_decoder,timm_layers,mlp}.py`: the trajectory decoder of
  [valeoai/DrivoR](https://github.com/valeoai/DrivoR) (`navsim/agents/drivoR`, commit `62ec73d`), unmodified
  apart from one import path. `encoder.LoRAQKV` and `drivor.Scorer` restate two of its classes
  (`_LoRA_qkv_timm`, the score heads of `Scorer`) with the same parameter names.
- `gtrs_dense/attn.py`: `navsim/agents/utils/attn.py` of [NVlabs/GTRS](https://github.com/NVlabs/GTRS)
  (commit `92a740d`, Apache-2.0), unmodified. `gtrs_dense/hydra_head.py`: `HydraTrajHead` of
  `navsim/agents/gtrs_dense/hydra_model.py`, reduced to its inference path (see the header of the file).
  Licence texts: `planning/navsim/overlay/navsim/agents/gtrs_dense/THIRD_PARTY_LICENSES`.

The training-side copies of both planners are in `external/DrivoR` after `planning/navsim/setup.sh`.
