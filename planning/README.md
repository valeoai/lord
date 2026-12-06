# Planning rows (Table 3, AlpaSim figure)

The planner is not ours: LoRD replaces the image encoder of an existing planner and the rest of
that planner (decoder, losses, optimiser, evaluation) is used as released. So this folder holds
no training framework. It holds, per external code base, **a pinned commit, a patch, the files
we add, and one script per paper row**.

| stage | external code | what is here |
|---|---|---|
| 1. pretrain LoRD on nuPlan | none (this repo) | `configs/planning/lord_{s,b}/pretrain.yaml` |
| 2. train the planner on NAVSIM v1, score navtest (PDMS) | [valeoai/DrivoR](https://github.com/valeoai/DrivoR) @ `62ec73d` (a NAVSIM v1 fork) | `navsim/` |
| 3. zero-shot open loop on WOD / AV2 / nuScenes (EPDMS) | nav123d | `nav123d/` |
| 4. closed loop on 17 camera rigs | [AlpaSim](https://github.com/NVlabs/alpasim), nuPlan track | `alpasim/` |

| paper row | navtest PDMS | nav123d EPDMS WOD / AV2 / nuSc | AlpaSim, mean of 17 rigs |
|---|---|---|---|
| LoRD-S (DrivoR decoder) | 94.1 | 82.4 / 79.6 / 87.6 | 84.3 |
| LoRD-B (GTRS-Dense decoder) | 89.7 | 78.4 / 78.8 / 86.5 | 81.3 |

## 1. Pretraining

```bash
python -m lord.train configs/planning/lord_s/pretrain.yaml    # 4 GPUs, 15 epochs on nuPlan trainval
python -m lord.train configs/planning/lord_b/pretrain.yaml
```

Data: the nuPlan logs of OpenScene trainval converted to py123d **with LiDAR** (the tokenizer is
distilled from LiDAR-lifted teacher features). The cameras are kept distorted and the lens is
modelled when the virtual cameras are rendered (`tiling_source_distortion: true`).

## 2. NAVSIM v1 (`navsim/`)

```bash
bash planning/navsim/setup.sh                 # external/DrivoR = upstream 62ec73d + lord.patch + overlay/, pip-installed
cp planning/navsim/env.example.sh planning/navsim/env.sh   # then edit the data paths
bash planning/navsim/rows/drivor_lord_s.sh train
bash planning/navsim/rows/drivor_lord_s.sh eval
bash planning/navsim/rows/gtrs_lord_b.sh train             # needs GTRS's vocabulary and PDM scores
bash planning/navsim/rows/gtrs_lord_b.sh eval
```

`setup.sh` installs DrivoR, its nuplan-devkit and `lord` with `pip` into the active Python
environment: use an environment of its own (python 3.10) that has `pip`, not the `uv` one of the
perception rows. Runs are written to `$LORD_RUNS/planning/ke/<row>/`.

- `lord.patch`: our edits to 18 upstream files. LoRD as an image branch of the DrivoR agent
  (`agent.config.tokenizer_mode`, virtual cameras in the feature builder), a cosine schedule that
  spans the real number of training samples, a process-pool PDM scorer for multi-GPU training,
  SQLAlchemy 2 fixes in nuplan-devkit.
- `overlay/`: new files copied over the tree. `agents/drivoR/tokenizer_encoder.py` (LoRD as a
  standalone encoder), `agents/gtrs_dense/tok_gtrs_agent.py` + `gtrs_dense_tok.yaml` (GTRS-Dense
  on LoRD tokens) and GTRS-Dense's own model files, vendored unmodified from NVlabs/GTRS
  `92a740d` (see `agents/gtrs_dense/VENDORED.md` and its licence).
- `rows/*.sh`: the complete list of overrides of each row, nothing inherited from elsewhere.

The patch keeps options of the DrivoR agent that the rows do not use (other `tokenizer_mode`s,
focal jitter, ...). They are upstream-style switches, off in both rows.

## 3. nav123d (`nav123d/`)

```bash
export NAV123D_DEVKIT_ROOT=... PY123D_DATA_ROOT=...
bash planning/nav123d/cache_metrics.sh /path/to/metric_cache      # once: the PDM metric cache of the scene lists
export NAV123D_METRIC_CACHE=/path/to/metric_cache
bash planning/nav123d/eval.sh drivor_lord_s <checkpoint from step 2>
bash planning/nav123d/eval.sh gtrs_lord_b   <checkpoint from step 2>
```

Nothing is copied into the nav123d checkout: `eval.sh` adds `config/` to Hydra's search path and
`lord_agents/` and this repository to `PYTHONPATH`. It runs in nav123d's Python environment.

- `lord_agents/`: the two planners at inference, self-contained. `views.py` (virtual cameras and
  rays of a rig), `encoder.py` (ViT + tokenizer + LoRA, with the parameter names of the training
  checkpoint), `drivor.py` and `gtrs.py` (the two decoders, `VENDORED.md` lists the third-party
  files), `planner.py` (build from a config, strict load of the checkpoint of step 2). These import
  torch, OpenCV and `lord` only. `nav123d_agent.py` is the nav123d wrapper: it reads the cameras and
  the ego status of a scene and needs nothing of nav123d but its base classes.
- `config/agent/<row>.yaml`: the model of the row and its evaluation protocol. The same file
  configures the AlpaSim driver.
- `config/test_scene_filter/lord_*.yaml`: **the evaluation scenes, as explicit scene ids** (WOD 1058,
  AV2 663, nuScenes 834). They were selected once with the NAVSIM window (4 frames of history at
  2 Hz, 4 s horizon): scenes where replaying the log scores PDMS > 0.8 and a constant-velocity
  plan scores < 0.8. The lists are the definition of the benchmark, do not regenerate them. They
  carry a `lord_` prefix because nav123d ships other lists under the dataset names, and its own
  config directory wins over an added one.

## 4. AlpaSim (`alpasim/`)

```bash
cp planning/alpasim/env.example.sh planning/alpasim/env.sh   # the AlpaSim checkout and the track's data
bash planning/alpasim/run_rig.sh drivor_lord_s <checkpoint from step 2> <rig> <run dir>
bash planning/alpasim/run_rig.sh gtrs_lord_b   <checkpoint from step 2> <rig> <run dir>
```

`run_rig.sh` also takes the driver script of another planner in place of the row name, and `eval.sh` any
nav123d agent: see [`BENCHMARKS.md`](../BENCHMARKS.md).

One call runs the 1485 `navtest` scenes of the nuPlan track on one rig, one rollout per scene, on
every GPU of the machine (2 shards per GPU, each with its own driver, renderer and runtime), and
writes `<run dir>/metrics.txt`. Calling it again finishes the shards that did not. It runs in
AlpaSim's Python environment, which has what the driver needs; no nav123d checkout is involved.

- `rigs/rig/<rig>.yaml`: **the camera rigs**, one Hydra file per rig, added to AlpaSim's wizard
  by `run_shard.sh`. Every camera is an ideal pinhole with the rig's intrinsics and mounting pose.
  The 17 rigs of the paper are the rig of the track itself (`nuplan`) plus `nuscenes pandaset
  kitti360 waymo pccr_R1 pccr_R1-f pccr_R1-r pccr_R1-t pccr_R2 ... pccr_R9`. LoRD reads every
  camera of the rig file. The `_4cams`, `_front`, `_blackF0_4cams`, `_blackLR_4cams` variants are
  what the baselines read (they need a fixed set of views, missing ones are black); their drivers
  are not part of this repository.
  Generated by `make_alpasim_rigs.py` (dataset rigs), `make_pccr_rigs.py` (PCCR rigs) and
  `make_front_rigs.py`.
- `rig_driver/`: the AlpaSim driver (gRPC service). `lord_policy.py` builds the planner of
  `LORD_AGENT_CONFIG` / `LORD_CHECKPOINT` with `nav123d/lord_agents` and gives it the virtual
  cameras of every camera of the rig, their centres kept within 12.3 degrees of the horizon (the
  band they cover on nuPlan).
- `mtgs_rig_server.py`: replaces AlpaSim's renderer entry point so that it renders the cameras
  of a rig file instead of the recorded ones.
- `run_local.py`: runs the services the wizard describes as host processes (no containers).
- `eval_fix/`: the scorer with AlpaSim's corridor-exit fix (commit `1b024f0`), used for every
  number of the paper.

**What was checked.** The planners, the feature code and the driver of this repository were compared
with the versions that produced the paper numbers: identical outputs on the checkpoints and, on one
cluster, identical nav123d scores scene by scene for both rows (LoRD-S 82.4 / 79.8 / 87.7, LoRD-B
78.4 / 78.8 / 86.5; the paper's LoRD-S row was scored on another cluster). From this repository, with
the paper's checkpoints: navtest PDMS of LoRD-S 94.07 (`rows/drivor_lord_s.sh eval`), and
`run_rig.sh` for LoRD-S on `nuplan` (86.7) and `pccr_R5` (85.8) and for LoRD-B on `kitti360` (82.4),
against 86.5, 85.9 and 82.4 in the paper. Not run: the other rigs, the nuPlan pretrainings of step 1
and the GTRS-D + LoRD-B training.
