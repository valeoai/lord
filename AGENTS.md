# Guide for coding agents (and new contributors)

Read `README.md` first: it maps every paper row to its config. This file says how the code is
organised and what must not be broken.

## Mental model

```
source cameras ──► virtual cameras (tiles)         lord/geometry, done in the dataset
                   + Plücker ray map per tile
tiles ──► DINOv2 ViT ──► patch features            SceneTokenizer.compute_image_features
patch features + rays ──► Tokenizer                N scene queries cross-attend per tile,
                                                   token sets of all tiles are max-pooled
scene tokens ──► BevLossDecoder ──► BEV features   BEV queries cross-attend to the tokens
BEV features ──► distillation loss (pretraining) | BevEncode head (seg) | CenterPoint head (det)
scene tokens ──► planner decoder (DrivoR, GTRS-Dense)                     planning/
```

- **Frames.** Everything is in the ego frame at the rear axle projected on the ground
  (x forward, y left, z up). Rays are Plücker coordinates (direction, moment) in that frame, so
  the ray origin must be the same in pretraining and in every downstream use.
- **A virtual camera** is a `TileSpec`: an ideal pinhole with the canonical focal `tiling_focal`
  and `tile_patches` x 14 pixels, rotated by yaw/pitch inside the source camera. The number of
  tiles of a camera follows from its field of view. Training may draw a random subset
  (`num_camera`, `tiles_per_camera`); evaluation reads the full grid of every camera.
- **Pose augmentations** (training only): `joint_pts_im_rotation` (rotation of the reference
  frame), `rig_shift_m` (horizontal shift of the frame), `ovie_prob` + `ovie_dz_range` or
  `ovie_height_range` (vertical camera move, rendered on the GPU by OVIE inside the model's
  training step; the dataset only prepares the inputs).
- **Teacher.** A frozen DINOv2 ViT-L sees the same tiles (at `teacher_tile_scale` x resolution);
  its patch features are lifted to BEV cells through the LiDAR points (`pairing_images`,
  `bev_proj` in the batch) and are the regression target of the decoder.

## Config rules

- `python -m lord.train a.yaml [b.yaml ...] [key=value ...]`: plain merge, left to right. There
  is no defaults list, no config groups, no interpolation across files other than
  `${runs_dir}`, `${name}`, `${output_dir}` and `${oc.env:VAR}`.
- Paths of the machine come from the environment (`env.sh`, copied from `env.example.sh`), never from a config:
  a config reads them as `${oc.env:VAR}`, and `lord.train.check_environment` stops with the name of a missing one.
- A row config is complete: `data` (datamodule, dataset class, `train_dataset_config`,
  `val_dataset_config`), `model`, `trainer`, `checkpoint`. To make a variant, copy the file and
  edit it; do not add an option whose only purpose is to select between variants in one file.
- Overlays are the only shared files: `configs/debug.yaml`, `configs/seg/eval/<dataset>.yaml`,
  `configs/seg/eval/untiled.yaml`, `configs/det/eval.yaml`.
- `_target_` values are import paths; constructor arguments are exactly the YAML keys. If you
  add a constructor argument, add it to the row configs that need it.

## Invariants (check before you change code)

1. Released checkpoints must keep loading: do not rename modules or parameters
   (`state_dict` keys), do not reorder module construction in `__init__` (it changes the random
   initialisation of a seeded run).
2. Random draws in datasets happen in a fixed order (python `random`, numpy, torch). Adding a
   draw on the path of an existing recipe changes its data stream.
3. `lord/geometry/*.py` must import only the standard library, numpy and OpenCV, and
   `lord/models/{tokenizer,modules,lora}.py` nothing beyond torch, torchvision, einops and
   lightning: the planners import them in the environments of NAVSIM, nav123d and AlpaSim, where
   `lord` is on `PYTHONPATH` but its other dependencies are not installed.
4. The planners import `lord.models.tokenizer.{SceneTokenizer, Tokenizer, build_image_backbone}`,
   `lord.models.modules.Preprocessing`, `lord.models.lora`, `lord.geometry.tiling.{fixed_grid_tile_specs,
   free_tile_spec, hfov_deg}` and `lord.geometry.virtual_pinhole.{pinhole_lens, render_tiles}`,
   and `lord.views.{rig_views, plucker_rays}`.
5. `planning/nav123d/lord_agents` loads the NAVSIM training checkpoints strictly: its module and
   parameter names mirror `DrivoRModel` / `TokHydraModel` of `planning/navsim`.
6. Licences: the repository is Apache-2.0 except `lord/models/lss_bev.py` (NVIDIA Source Code License,
   non-commercial). Keep that code in that file, and when you copy or adapt third-party code, add it to
   `licenses/README.md` with its licence text if it is not Apache-2.0.

## How to check a change

```bash
python -m lord.train configs/seg/lord_s/pretrain.yaml configs/debug.yaml   # then finetune.yaml, then an eval overlay
python -m lord.train configs/det/lord_s/pretrain.yaml configs/debug.yaml
```

`configs/debug.yaml` runs 3 epochs of 4 batches into `$LORD_RUNS/debug/`. With
`model.log_on_step=true trainer.log_every_n_steps=1 data.num_workers=0` the loss of step 0 in
`csv/train/metrics.csv` is a deterministic function of the code and the seed: compare it
before and after a refactoring. Evaluation passes are deterministic as well. Later training
steps are not (GPU nondeterminism grows quickly), so do not compare those to the last digit.

## Known quirks, kept on purpose because the paper numbers were produced with them

- `PCCRDetDataset` draws its BEV augmentation from an unseeded `np.random.default_rng()`
  created in `__init__`, so detection finetunes are not reproducible to the bit, and
  forked dataloader workers start from the same generator state.
- Segmentation finetunes save `last.ckpt` as a link to the best `val/iou_vehicle` epoch
  (`checkpoint.save_last: link`), and that is the checkpoint the evaluations score.
- The nuPlan mini evaluation set uses 0.5 s anchors, which keeps 15 of the 19 logs.
