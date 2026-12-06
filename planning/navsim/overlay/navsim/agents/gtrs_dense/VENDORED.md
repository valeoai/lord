# Vendored from NVlabs/GTRS

Source: https://github.com/NVlabs/GTRS at commit 92a740d (Apache-2.0, see LICENSE and THIRD_PARTY_LICENSES).
Copied unmodified:

- `navsim/agents/gtrs_dense/{gtrs_agent,hydra_backbone,hydra_config,hydra_features,hydra_model}.py`
- `navsim/agents/backbones/vov.py`
- `navsim/agents/transfuser/{transfuser_config,transfuser_model,transfuser_backbone,transfuser_features}.py`
- `navsim/agents/utils/{attn,nerf}.py`

Ours: `tok_gtrs_agent.py` (GTRS-Dense with the LoRD tokenizer as its perception, the 3 front
cameras, real-PDM targets from a memory-mapped score store), `navsim/planning/script/convert_gtrs_scores.py`
(GTRS's navtrain_16384.pkl -> score store), `config/common/agent/gtrs_dense_tok.yaml`.

GTRSAgent itself cannot be constructed in this repo: its `__init__` passes `trajectory_sampling` to an
AbstractAgent (NAVSIM v2) that ours (NAVSIM v1) does not have. TokGTRSAgent reuses its compute_loss and
get_optimizers unchanged.
