# Evaluating another method on the benchmarks of the paper

Each benchmark below is defined by files of this repository (samples, labels, scene lists, camera
rigs) and scored by code that does not depend on LoRD. This page says, per benchmark, what defines
it, what your method has to produce and which command scores it.

| benchmark | paper | defined by | scored by |
|---|---|---|---|
| BEV vehicle segmentation, 7 datasets | Table 1 | `configs/seg/eval/*.yaml`, `assets/visibility/` | `python -m lord.tools.seg_benchmark` |
| 3D detection on PCCR, 14 rigs | Table 2 | the PCCR test split of each rig | `python -m lord.tools.score_det` |
| open-loop planning (nav123d), 3 datasets | Table 3 | `planning/nav123d/config/test_scene_filter/` | `planning/nav123d/eval.sh` |
| closed-loop planning (AlpaSim), 17 rigs | rig figure | `planning/alpasim/rigs/rig/` | `planning/alpasim/run_rig.sh` |

NAVSIM navtest (PDMS) is the public benchmark, unchanged.

## 1. BEV vehicle segmentation

Trained on nuScenes train, scored on nuScenes val and, without any training on them, on AV2,
KITTI-360, nuPlan, WOD, PandaSet and NCore. Data: the py123d conversions of `README.md`.

```bash
source env.sh                                                                # PY123D_DATA_ROOT
python -m lord.tools.seg_benchmark export wod /data/seg_bench/wod --images     # once per dataset
#   ... your method writes /data/my_method/wod/<index>.npy for every sample ...
python -m lord.tools.seg_benchmark score /data/seg_bench/wod /data/my_method/wod
```

- **Samples.** Every frame the evaluation of the LoRD rows reads (keyframes 0.5 s apart; for
  example 1648 on PandaSet and 8069 on WOD). `export` writes one `samples/<index>.npz` per frame
  with the ground truth, the cells that count, the log name and timestamp, and the calibration of
  every camera (intrinsics, distortion, camera-to-ego pose); `--images` adds the frames as JPEG.
  `--shard i/n` exports in parallel.
- **Target.** A 200 x 200 grid of 0.5 m cells over [-50, 50] m around the ego vehicle, `gt[i, j]`
  being x-bin `i` (forward) and y-bin `j` (left). A cell is positive when the footprint of a
  vehicle or two-wheeler box covers it; every box counts, seen by a camera or not. The ego frame
  is the rear axle projected on the road.
- **Scored cells.** All of them, except on WOD and KITTI-360, whose cameras do not cover 360
  degrees: there only the cells inside the cameras' horizontal field of view count (`valid`, one
  mask per log in `assets/visibility/`). The mask is the same for every method.
- **Prediction.** One `<index>.npy` per sample in the layout of `gt`: a binary mask, or
  probabilities (positive above 0.5).
- **Metric.** IoU of the positive class over the scored cells of all samples together, in percent.
- **What a method may use.** Any camera of the rig, at any resolution, with the calibration.
  Lenses are as stored: nuPlan frames are distorted (`distortion`), NCore cameras are f-theta
  (`cam_models`; `lord.datasets.py123d_dataset.source_projection` gives the projection).

The baselines of Table 1 were run this way: exported once, predicted in each method's own
environment with its nuScenes preprocessing, scored with the same ground truth and IoU.

## 2. 3D detection on PCCR

Trained on Rig 1 (`R1` train), scored on the test split of `R1` and of the 13 other rigs
(`R1-f R1-r R1-t R1-c6 R1-c10 R2 ... R9`), each rig alone. Data: PCCR as released.

```bash
source env.sh                                              # PCCR_ROOT
python -m lord.tools.score_det my_results_R3.json R3
```

The results file is a nuScenes detection submission for the rig's test split (boxes in the global
frame). `lord.datasets.pccr_eval.format_results_to_nusc_json` writes it from boxes in the ego
frame. The protocol is PCCR's: its nine classes and ranges, mAP as the headline number, velocity
left out. In our runs `traffic_light` scores 0, also for a submission built from the annotations of the
info files; it is part of the mean.

## 3. Open-loop planning with nav123d

A planner trained on NAVSIM (nuPlan cameras) is evaluated without any adaptation on WOD, AV2 and
nuScenes with nav123d's EPDMS.

```bash
export NAV123D_DEVKIT_ROOT=/code/nav123d PY123D_DATA_ROOT=/data/py123d_datasets
bash planning/nav123d/cache_metrics.sh /data/nav123d_metric_cache          # once, CPU
export NAV123D_METRIC_CACHE=/data/nav123d_metric_cache
bash planning/nav123d/eval.sh <agent> <checkpoint or ->                    # results.csv per dataset
```

- **Scenes.** `planning/nav123d/config/test_scene_filter/lord_<dataset>_val.yaml`: explicit scene
  ids (WOD 1058, AV2 663, nuScenes 834), chosen once as the scenes where replaying the log scores
  PDMS > 0.8 and a constant-velocity plan scores < 0.8. Do not regenerate them. nav123d ships
  lists with similar names and other contents: use the `lord_` ones.
- **Your planner.** A nav123d agent (`nav123d.agents.base_torch_agent.BaseTorchAgent`) and its
  Hydra config. `<agent>` is the name of that config, in nav123d's own `config/common/agent/` or copied
  to `planning/nav123d/config/agent/`. `planning/nav123d/lord_agents/nav123d_agent.py`
  is a complete, small example: feature builder, strict checkpoint load, `forward` returning 8
  poses at 0.5 s.
- **Score.** The mean of `pdm_score` over the scenes of `results.csv`, times 100. Check that no
  row has `scene_failed`.
- **Inputs.** The agent sees the cameras, the ego state and the history; the driving command is
  not provided by these datasets, our agent derives it from the logged future (see
  `LoRDFeatureBuilder._driving_command`), as nav123d's own agents do.

`cache_metrics.sh` calls nav123d's own `run_metric_caching.py` on these three lists.

## 4. Closed-loop planning on other camera rigs (AlpaSim)

AlpaSim's nuPlan track (the 1485 navtest scenes, MTGS renderer) with the cameras of another
vehicle: the scenes and the scoring are AlpaSim's, only the rig changes.

```bash
cp planning/alpasim/env.example.sh planning/alpasim/env.sh      # AlpaSim checkout and data
bash planning/alpasim/run_rig.sh /path/to/my_driver.sh <argument> <rig> <run dir>
```

- **Rigs.** `planning/alpasim/rigs/rig/<rig>.yaml`, ideal pinhole cameras with the intrinsics and
  mounting poses of the rig. The 17 rigs of the paper: `nuplan` (the track's own), `nuscenes`,
  `pandaset`, `kitti360`, `waymo`, `pccr_R1`, `pccr_R1-f`, `pccr_R1-r`, `pccr_R1-t`, `pccr_R2` to
  `pccr_R9`. A rig holds at most 8 cameras, named with nuPlan's ids (`CAM_F0`, `CAM_L0`, ...).
- **Fixed-view planners.** A planner that expects nuPlan's views can use `<rig>_4cams` (the slots
  `CAM_F0`, `CAM_L0`, `CAM_R0`, `CAM_B0`, each holding the closest camera of the rig) or `<rig>_front`
  (the cameras looking within 80 degrees of straight ahead). `kitti360_blackLR_4cams`, `pccr_R5_blackLR_4cams`
  and `pccr_R2_blackF0_4cams` are the rigs where a slot has no camera looking that way: the planner
  must feed a black image for it. These are the rigs the baselines of the paper read.
- **Your planner.** A script that starts an AlpaSim driver, the `EgodriverService` of
  `alpasim_grpc`, on `localhost:$ALPASIM_DRIVER_PORT`, on the GPU of `$CUDA_VISIBLE_DEVICES`, and
  answers `get_version` once its weights are loaded. It is called with `<argument>` as `$1`.
  The calibration of the rig arrives in `start_session` (`rollout_spec.vehicle.available_cameras`),
  the images in `submit_image_observation`. `planning/alpasim/rig_driver/` is a working driver:
  to reuse it, replace `lord_policy.LoRDPolicy` by a class with the same
  `predict_batch(requests) -> [Prediction]` (a trajectory of 8 poses at 0.5 s in the rig frame).
- **Score.** `<run dir>/metrics.txt`, "Scene score": the mean over the 1485 scenes, in percent.
  About ten scenes are rejected by AlpaSim's route check for every planner and count as 0. The
  scorer includes AlpaSim's corridor-exit fix (`planning/alpasim/eval_fix/`).
- **Cost.** About half an hour on eight A100 GPUs per rig.
