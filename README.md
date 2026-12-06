<div align="center">

# Lord of the Rigs: One Tokenizer to Drive Them All

[Nicolas Sereyjol-Garros](https://scholar.google.com/citations?user=9Mr--hUAAAAJ)<sup>1,2</sup> &nbsp;·&nbsp;
[Nermin Samet](https://nerminsamet.github.io/)<sup>1</sup> &nbsp;·&nbsp;
[Alexandre Boulch](https://aboulch.github.io/)<sup>1</sup> &nbsp;·&nbsp;
[Renaud Marlet](http://imagine.enpc.fr/~marletr/)<sup>1,2</sup> &nbsp;·&nbsp;
[Vincent Lepetit](https://vincentlepetit.github.io/)<sup>2</sup>

<sup>1</sup>[Valeo.ai](https://valeoai.github.io/), Paris, France &nbsp;&nbsp;
<sup>2</sup>LIGM, CNRS, Univ Gustave Eiffel, ENPC, Institut Polytechnique de Paris, France

[![arXiv](https://img.shields.io/badge/arXiv-XXXX.XXXXX-b31b1b.svg)](https://arxiv.org/abs/XXXX.XXXXX)
[![Project page](https://img.shields.io/badge/project%20page-coming%20soon-2563EB.svg)](https://valeoai.github.io/publications/lord/)
[![Licence](https://img.shields.io/badge/licence-Apache--2.0-blue.svg)](LICENSE)

<img src="assets/teaser.png" alt="Rig diversity, native versus virtual cameras, and results across rigs" width="100%">

</div>

**One tokenizer for any rig.** *Top:* autonomous driving rigs present a wide variety, from sensor count to camera
intrinsics and extrinsics. *Middle left:* prior architectures designed for specific camera rigs struggle to generalize
to unseen rigs, particularly when the focal length changes, altering their depth perception. *Middle right:* LoRD
combines a tokenizer architecture designed to be rig adaptive with a pretraining process that enables such behavior.
We train and infer with virtual pinhole cameras of canonical intrinsics, resulting in a consistent representation of
depth. *Bottom:* LoRD shows state-of-the-art generalization across rigs on three driving tasks.

## Abstract

Vision-centric autonomous driving models are typically developed for fixed camera configurations, limiting their
generalization to vehicles with different camera rigs. Existing geometry-based approaches rely on explicit spatial
representations that constrain architectural scalability, while geometry-agnostic models often struggle with camera
variations. We introduce LoRD, a scalable transformer-based scene tokenizer that encodes arbitrary camera
configurations into a fixed-size set of latent tokens. LoRD operates on canonical virtual cameras to improve
robustness to intrinsic variations. We pretrain it by combining geometry-aware pretraining with camera-rig
augmentation to learn spatially grounded representations without explicit geometric transformations at inference.
Our experiments demonstrate that LoRD significantly improves cross-rig generalization across three distinct
downstream tasks: 3D object detection, BEV vehicle segmentation, and end-to-end trajectory planning, on real-world
and synthetic datasets.

## Method

<div align="center">
<img src="assets/tokenizer.png" alt="The rig-agnostic scene tokenizer" width="100%">
</div>

**Rig-agnostic scene tokenizer.** Each of the *N* camera images is reprojected into tiles by virtual cameras with
the canonical intrinsics and their own rotation. Every tile follows the same path independently: a ViT encodes it
into patch features, to which positional embeddings computed from the Plücker ray map of its camera are added, and
shared learnable queries compress the result into a token set by cross-attention. The token sets of all tiles of all
cameras are max-pooled into the scene tokens, which feed the downstream tasks: BEV segmentation, 3D detection and
planning. The tokenizer is pretrained by distilling LiDAR-lifted DINOv2 features into a BEV decoder, with pose
augmentations (reference-frame rotation, horizontal rig shift, vertical camera move by novel view synthesis).

## What is in this repository

The code to train and evaluate LoRD on the three tasks of the paper: BEV vehicle segmentation, 3D object detection
and trajectory planning. Every result of the paper has its own folder of configuration files.

## Install

You need Linux, an NVIDIA GPU, Python 3.10 and [uv](https://docs.astral.sh/uv/).

```bash
git clone https://github.com/valeoai/lord.git
cd lord
bash scripts/setup_external.sh
uv sync
cp env.example.sh env.sh
```

This fetches the third-party code (OVIE and py123d, at the versions we used), creates the Python environment in
`.venv` and creates `env.sh`. Open `env.sh` and set the paths of your machine:

| variable in `env.sh` | set it to | needed for |
|---|---|---|
| `PY123D_DATA_ROOT` | the folder of the py123d datasets (it contains `logs/` and `maps/`) | segmentation, planning pretraining |
| `PCCR_ROOT` | the `data/` folder of PCCR (it contains `R1/`, `R2/`, ...) | detection |
| `LORD_RUNS` | where checkpoints, logs and scores are written (default: `runs/` in this repository) | everything |

Then, in every new terminal:

```bash
source .venv/bin/activate
source env.sh
```

To check the installation, run a three-epoch toy training. If a path is missing or wrong, the command stops and
tells you which variable to fix. Run all commands from the root of the repository.

```bash
python -m lord.train configs/seg/lord_s/pretrain.yaml configs/debug.yaml
```

## Released weights

To evaluate a model of the paper without training it:

```bash
python -m lord.tools.weights download seg/lord_s
python -m lord.train configs/seg/lord_s/finetune.yaml configs/seg/eval/wod.yaml
```

The first command downloads the weights of one result from [Hugging Face](https://huggingface.co/nsereyjol/lord) and
stores them in `$LORD_RUNS` exactly as if the model had been trained here. The second is the usual evaluation
command. The released weights are the checkpoints behind the numbers of the paper. The argument of `download` is
one of `seg/lord_s`, `seg/lord_b`, `seg/lord_l` (segmentation) or `planning/drivor_lord_s` (the LoRD-S planner). The
detection models and the LoRD-B planner will be added. The weights are for non-commercial use (see
[`NOTICE.md`](NOTICE.md)).

### Using the tokenizer in your own code

```python
import torch
from lord.models.tokenizer import load_pretrained_tokenizer
from lord.views import rig_views

tokenizer = load_pretrained_tokenizer("runs/seg_lord_s_pretrain/checkpoints/last.ckpt").eval()

cameras = [(image, K, camera_to_ego) for image, K, camera_to_ego in my_rig]
views, _ = rig_views(cameras, tiling_focal=379.93, tile_patches=(8, 16), normalize=False)
with torch.no_grad():
    tokens, _ = tokenizer(views["image"], views["cam_emb"], merge_views=len(views["image"]))
```

| name | what it is |
|---|---|
| `image` | one camera image, `(H, W, 3)` RGB `uint8`, any size |
| `K` | its `3 x 3` intrinsics (pinhole) |
| `camera_to_ego` | its `4 x 4` pose in the ego frame. Camera axes: x right, y down, z forward. Ego frame: origin at the rear axle projected on the road, x forward, y left, z up |
| `tiling_focal`, `tile_patches` | the virtual cameras the model was trained with: the values of the same names in the config files of the result |
| `tokens` | the scene tokens, `(1, 2048, 384)` for this model, whatever the number of cameras |

Any number of cameras can be given, with any intrinsics: `rig_views` re-renders each one as virtual cameras with
the same focal length and computes the ray of every image patch.

## How to use it

### One result = three commands

A model is built in two trainings, then evaluated. For LoRD-S on segmentation:

```bash
python -m lord.train configs/seg/lord_s/pretrain.yaml
python -m lord.train configs/seg/lord_s/finetune.yaml
python -m lord.train configs/seg/lord_s/finetune.yaml configs/seg/eval/wod.yaml
```

| line | step | what it does |
|---|---|---|
| 1 | Pretraining | Trains the tokenizer without labels, by distillation of LiDAR-lifted image features. |
| 2 | Finetuning | Adds the segmentation head and trains on nuScenes labels. It starts from the checkpoint of line 1. |
| 3 | Evaluation | Scores the finetuned model on one dataset, here WOD, and prints its IoU. No training. |

Line 3 has two files: the model to evaluate, then the dataset to evaluate it on. The datasets are the files of
`configs/seg/eval/`: `nuscenes`, `av2`, `kitti360`, `nuplan`, `wod`, `pandaset`, `ncore`.

Detection works the same way with the files of `configs/det/`. Its evaluation takes the name of the camera rig:

```bash
python -m lord.train configs/det/lord_s/finetune.yaml configs/det/eval.yaml data.val_dataset_config.rigs=R3
```

To run both trainings and every evaluation of a result in one go:

```bash
bash scripts/reproduce_seg.sh seg/lord_s
bash scripts/reproduce_det.sh det/lord_s
```

The argument is the folder of the result under `configs/`, as listed in the tables of the next section. These two
scripts load `.venv` and `env.sh` themselves, can be relaunched after an interruption, and print the scores at the end.

### Where the outputs are

Each training writes to `$LORD_RUNS/<name>/`, where `<name>` is the `name` field of its config file
(`seg_lord_s_pretrain`, `seg_lord_s_finetune`, ...):

| file | content |
|---|---|
| `checkpoints/last.ckpt` | the trained model, read by the next step |
| `csv/train/metrics.csv` | losses and validation scores during training |
| `eval_<dataset>.txt` | the score of each evaluation (written by the `reproduce` scripts) |
| `DONE` | marks a finished training |

If a training is interrupted, run the same command again: it continues from its last checkpoint. If it is finished,
the command does nothing, so a script can always be relaunched from the start.

### Changing a setting

Add `key=value` after the files to override any value of the config, without editing it:

```bash
python -m lord.train configs/seg/lord_s/pretrain.yaml data.num_workers=8
python -m lord.train configs/seg/lord_s/pretrain.yaml wandb_project=my_project
python -m lord.train configs/seg/lord_s/pretrain.yaml configs/debug.yaml
```

The first changes the number of data loading workers, the second also logs the run to Weights & Biases (install it
with `uv sync --extra wandb`), and the third is a quick test of any config: three epochs of four batches, written under `$LORD_RUNS/debug/`.

## Results of the paper and their folders

Give the folder in the second column to the commands above.

### Table 1: BEV vehicle segmentation

IoU of the vehicle class. Trained on nuScenes; the six other datasets are never seen in training.

| result | folder | nuScenes | average of the 6 others | AV2 | KITTI-360 | nuPlan | WOD | PandaSet | NCore |
|---|---|---|---|---|---|---|---|---|---|
| LoRD-S | `seg/lord_s` | 39.9 | 33.3 | 35.9 | 39.0 | 36.3 | 31.4 | 30.2 | 27.2 |
| LoRD-B | `seg/lord_b` | 41.8 | 34.3 | 37.0 | 40.1 | 37.1 | 32.9 | 30.8 | 28.1 |
| LoRD-L | `seg/lord_l` | 43.6 | 35.8 | 38.7 | 40.4 | 38.4 | 34.6 | 32.7 | 30.1 |

Ablations of LoRD-S:

| result | folder | nuScenes | average of the 6 others | AV2 | KITTI-360 | nuPlan | WOD | PandaSet | NCore |
|---|---|---|---|---|---|---|---|---|---|
| without pretraining | `seg/ablations/no_pretraining` | 32.7 | 25.5 | 28.4 | 26.7 | 28.8 | 25.1 | 23.6 | 20.6 |
| without virtual cameras | `seg/ablations/no_virtual_cameras` | 36.6 | 16.2 | 23.3 | 5.6 | 30.3 | 15.9 | 11.6 | 10.2 |
| without virtual cameras, with focal augmentation | `seg/ablations/focal_aug` | 37.2 | 18.9 | 25.6 | 13.8 | 31.0 | 16.3 | 14.2 | 12.2 |
| mean pooling instead of max pooling | `seg/ablations/mean_pooling` | 39.0 | 31.3 | 34.6 | 37.5 | 35.0 | 30.5 | 26.6 | 23.6 |
| without novel view synthesis | `seg/ablations/no_novel_view` | 39.3 | 29.6 | 34.5 | 38.4 | 30.6 | 24.3 | 24.6 | 25.2 |
| without pose augmentation | `seg/ablations/no_augmentation` | 37.5 | 23.0 | 27.8 | 33.4 | 26.4 | 14.4 | 19.4 | 16.7 |

The two results without virtual cameras read whole images. When you evaluate them by hand, add
`configs/seg/eval/untiled.yaml` after the dataset file; `scripts/reproduce_seg.sh` does it for you.

### Table 2: 3D object detection on PCCR

mAP. Trained on Rig 1; the 13 other rigs are never seen in training.

| result | folder | Rig 1 | average of the 13 others |
|---|---|---|---|
| LoRD-S | `det/lord_s` | 25.1 | 20.4 |
| LoRD-B | `det/lord_b` | 28.1 | 24.3 |
| LoRD-L | `det/lord_l` | 31.9 | 28.0 |

### Table 3: trajectory planning

The planner is an existing one (DrivoR or GTRS-Dense) whose image encoder is replaced by LoRD. It needs other code
bases and has its own guide: [`planning/README.md`](planning/README.md).

| result | NAVSIM navtest (PDMS) | nav123d, average of 3 datasets (EPDMS) | AlpaSim closed loop, average of 17 rigs |
|---|---|---|---|
| LoRD-S with the DrivoR decoder | 94.1 | 83.2 | 84.3 |
| LoRD-B with the GTRS-Dense decoder | 89.7 | 81.2 | 81.3 |

## Evaluating your own method on these benchmarks

[`BENCHMARKS.md`](BENCHMARKS.md) explains, for each benchmark, which samples are used, what a method has to predict
and how it is scored, with one command per benchmark that scores the predictions of any method.

## Data

| data | used for | how to get it |
|---|---|---|
| nuScenes, AV2 sensor, WOD perception, KITTI-360, nuPlan, PandaSet, NCore | segmentation, planning pretraining | Download each dataset from its provider and convert it with py123d (the version in `external/py123d` after installation; see its documentation). Training sets must be converted with LiDAR, evaluation sets only need cameras and boxes. |
| PCCR | detection | Download it as released; no conversion. |
| `assets/visibility/` | segmentation on WOD and KITTI-360 | Already in the repository. The cameras of these two datasets do not see all around the vehicle, so the IoU only counts the cells they can see. |

## Code overview

```
lord/
  train.py                      the single entry point for training and evaluation
  views.py                      from camera images and calibration to the inputs of the tokenizer
  models/tokenizer.py           the tokenizer, and the pretraining model built around it
  models/bev_loss.py            BEV decoder and distillation loss used in pretraining
  models/segment.py             segmentation model: tokenizer + BEV decoder + segmentation head
  models/lss_bev.py             the segmentation head, from Lift, Splat, Shoot (non-commercial licence)
  models/detection.py           detection model: tokenizer + BEV decoder + CenterPoint head
  models/lora.py                LoRA adapters, used by the planners
  geometry/tiling.py            where the virtual cameras of a camera are placed
  geometry/virtual_pinhole.py   how the image of a virtual camera is rendered
  nvs/ovie.py                   novel view synthesis (OVIE) for the vertical camera move
  datasets/                     data loading for py123d datasets and PCCR, detection metric
  tools/                        download of the released weights, scoring tools for other methods
configs/                        one folder per result of the paper
planning/                       everything for the planning results
scripts/                        installation of third-party code, one script per table
assets/                         figures of this page, visibility masks
```

## Acknowledgment

We are grateful to Gilles Puy for his valuable contributions to this work during his time at Valeo.ai; he is
presently employed by Meta. We acknowledge EuroHPC Joint Undertaking for awarding the project ID
EHPC-DEV-2026D07-192 access to Karolina, Czech Republic and the project ID EHPC-AIF-2026FL01-1113 access to Jupiter,
Germany.

## Citation

```bibtex
@article{sereyjol2026lord,
  title   = {Lord of the Rigs: One Tokenizer to Drive Them All},
  author  = {Sereyjol-Garros, Nicolas and Samet, Nermin and Boulch, Alexandre and Marlet, Renaud and Lepetit, Vincent},
  journal = {arXiv preprint arXiv:XXXX.XXXXX},
  year    = {2026}
}
```

## Licence

The code is released under the Apache-2.0 licence ([`LICENSE`](LICENSE)), except `lord/models/lss_bev.py`, which is
derived from Lift, Splat, Shoot and is for non-commercial use only. The model weights are for non-commercial use, and
every dataset keeps its own terms. Everything is provided "as is", without warranty: see [`NOTICE.md`](NOTICE.md) for
the notice and disclaimer and [`licenses/README.md`](licenses/README.md) for the list of all components and their
licences. To report a problem with rights or content, open an issue at https://github.com/valeoai/lord/issues.
