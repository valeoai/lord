"""The BEV vehicle segmentation benchmark of Table 1, for any method.

    python -m lord.tools.seg_benchmark export wod /path/to/export [--images]
    python -m lord.tools.seg_benchmark score  /path/to/export /path/to/predictions

``export`` writes, for every evaluation sample of a dataset (nuscenes, av2, kitti360, nuplan, wod,
pandaset, ncore), what a method needs to predict and to be scored exactly as the LoRD rows are:
the ground truth, the cells that count, the identity of the frame and the calibration of its
cameras. The samples, the labels and the evaluation region are those of
``configs/seg/eval/<dataset>.yaml``. ``score`` reads one predicted mask per sample and prints the
vehicle IoU of the paper.

One file per sample, ``samples/<index>.npz``:

    gt            (200, 200) uint8   1 = vehicle (vehicles and two-wheelers), from the 3D boxes
    valid         (200, 200) bool    cells that are scored: all of them, except on WOD and
                                     KITTI-360, whose cameras do not cover 360 degrees
                                     (assets/visibility: cells inside the cameras' field of view)
    log_name, timestamp_us           the frame in the py123d dataset
    cam_names     (N,)               cameras of the rig
    cam_models    (N,)               "pinhole" or "ftheta" (NCore)
    image_hw      (N, 2)             native image size
    intrinsics    (N, 3, 3)          camera matrix (pinhole cameras; the on-axis focal for f-theta)
    distortion    (N, 5)             OpenCV k1 k2 p1 p2 k3 of the frames as stored (zeros: none)
    cam_to_ego    (N, 4, 4)          camera (x right, y down, z forward) to the ego frame
    cam_valid     (N,) bool          False when the frame of a camera is missing

and, with ``--images``, ``images/<index>/<camera>.jpg`` at native resolution.

Grid: 200 x 200 cells of 0.5 m over [-50, 50] m in the ego frame. ``gt[i, j]`` is the cell of
x-bin ``i`` (forward) and y-bin ``j`` (left): its centre is at x = -49.75 + 0.5 i, y = -49.75 + 0.5 j.
Ego frame: the rear axle projected on the road, x forward, y left, z up, with the pitch and roll of
the vehicle (see ``lord.datasets.py123d_dataset.resolve_ego_pose``).

Predictions: ``<index>.npy`` in the same layout, either a boolean / 0-1 integer mask or floating
point probabilities (a cell is vehicle above 0.5). The IoU is computed over the valid cells of all
samples together (a ratio of sums, not a mean over samples), as in ``lord.models.segment``.
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np

DATASETS = ("nuscenes", "av2", "kitti360", "nuplan", "wod", "pandaset", "ncore")
IGNORE = 255


def build_dataset(name, data_root=None):
    """The validation dataset of the row configs for one evaluation overlay."""
    from hydra.utils import instantiate

    from lord.train import check_environment, load_config

    root = Path(__file__).resolve().parents[2]
    args = [str(root / "configs/seg/lord_s/finetune.yaml"), str(root / f"configs/seg/eval/{name}.yaml")]
    if data_root:
        args += [f"data.train_dataset_config.py123d_data_root={data_root}", f"data.val_dataset_config.py123d_data_root={data_root}"]
    cfg = load_config(args)
    check_environment(cfg)
    mask = cfg.data.val_dataset_config.get("visibility_mask")
    if mask and not Path(mask).is_absolute():
        cfg.data.val_dataset_config.visibility_mask = str(root / mask)
    datamodule = instantiate(cfg.data)
    datamodule.setup("validate")
    return datamodule.data_val


def export_sample(ds, index):
    from py123d.datatypes import CameraModel

    from lord.datasets.py123d_dataset import resolve_ego_pose, source_projection

    scene = ds.scenes[index]
    ego_state = scene.get_ego_state_se3_at_iteration(0)
    ego_pose, _ = resolve_ego_pose(ego_state)
    ego_from_global = np.linalg.inv(ego_pose.transformation_matrix)
    cams = list(ds._cameras_for(index))

    # The labels of the evaluation: the same call as BEVDataset.__getitem__ in the val phase.
    ds._item_ctx = {"ego_pose": ego_pose}
    labels = ds.get_bev_map_from_boxes(index, 0, cams, None)

    n = len(cams)
    out = dict(
        gt=(labels == 1).astype(np.uint8), valid=labels != IGNORE,
        log_name=str(scene.log_name), timestamp_us=int(ego_state.timestamp.time_us),
        cam_names=np.array([str(getattr(c, "name", c)).lower() for c in cams]),
        cam_models=np.array(["pinhole"] * n, dtype="<U8"), image_hw=np.zeros((n, 2), dtype=np.int64),
        intrinsics=np.tile(np.eye(3), (n, 1, 1)), distortion=np.zeros((n, 5)),
        cam_to_ego=np.tile(np.eye(4), (n, 1, 1)), cam_valid=np.zeros(n, dtype=bool),
    )
    images = {}
    for i, cam in enumerate(cams):
        camera = scene.get_camera_at_iteration(0, cam)
        if camera is None or camera.image is None:
            continue
        meta = camera.metadata
        out["cam_valid"][i] = True
        out["image_hw"][i] = camera.image.shape[:2]
        out["cam_to_ego"][i] = ego_from_global @ camera.camera_to_global_se3.transformation_matrix
        if meta.camera_model == CameraModel.FTHETA:
            out["cam_models"][i] = "ftheta"
            out["intrinsics"][i] = source_projection(meta)[0]
        else:
            out["intrinsics"][i] = np.asarray(meta.intrinsics.camera_matrix, dtype=np.float64)
            dist = getattr(meta, "distortion", None)
            if dist is not None and not getattr(meta, "is_undistorted", False):
                dist = np.asarray(dist.array if hasattr(dist, "array") else dist, dtype=np.float64).ravel()
                out["distortion"][i, : min(5, dist.size)] = dist[:5]
        images[out["cam_names"][i]] = camera.image
    return out, images


def export(args):
    import cv2

    ds = build_dataset(args.dataset, args.data_root)
    out = Path(args.out)
    (out / "samples").mkdir(parents=True, exist_ok=True)
    shard, num = map(int, args.shard.split("/"))
    indices = list(range(shard, len(ds), num))[: args.limit]
    (out / "meta.json").write_text(json.dumps(dict(
        dataset=args.dataset, num_samples=len(ds), grid=[200, 200], cell_m=0.5, bounds_m=[[-50, 50], [-50, 50]],
        layout="gt[i, j]: ego x-bin i (forward), y-bin j (left)", labels=["vehicle", "two_wheeler"],
        ego_frame="rear axle on the road, x forward, y left, z up",
    ), indent=2))
    todo = [i for i in indices if not (out / "samples" / f"{i:06d}.npz").exists()]
    print(f"{args.dataset}: {len(ds)} samples, shard {args.shard}: {len(indices)}, to write {len(todo)}")
    for k, index in enumerate(todo):
        sample, images = export_sample(ds, index)
        if args.images:
            folder = out / "images" / f"{index:06d}"
            folder.mkdir(parents=True, exist_ok=True)
            for cam, image in images.items():
                cv2.imwrite(str(folder / f"{cam}.jpg"), image[..., ::-1], [cv2.IMWRITE_JPEG_QUALITY, 95])
        tmp = out / "samples" / f"{index:06d}.tmp.npz"
        np.savez_compressed(tmp, **sample)
        tmp.rename(out / "samples" / f"{index:06d}.npz")
        if k % 200 == 0:
            print(f"  {k}/{len(todo)}", flush=True)


def score(args):
    export_dir, pred_dir = Path(args.export), Path(args.predictions)
    meta = json.loads((export_dir / "meta.json").read_text())
    samples = sorted((export_dir / "samples").glob("[0-9]*.npz"))
    if len(samples) != meta["num_samples"] and not args.partial:
        sys.exit(f"the export holds {len(samples)} of the {meta['num_samples']} samples of {meta['dataset']}")
    missing = [s.stem for s in samples if not (pred_dir / f"{s.stem}.npy").exists()]
    if missing:
        sys.exit(f"{len(missing)} samples have no prediction in {pred_dir}, e.g. {missing[:5]}")
    hist = np.zeros((2, 2), dtype=np.int64)  # rows: ground truth, columns: prediction
    for s in samples:
        with np.load(s) as z:
            gt, valid = z["gt"].astype(bool), z["valid"]
        pred = np.load(pred_dir / f"{s.stem}.npy")
        if pred.shape != gt.shape:
            sys.exit(f"{s.stem}: prediction of shape {pred.shape}, expected {gt.shape}")
        pred = pred > 0.5 if np.issubdtype(pred.dtype, np.floating) else pred.astype(bool)
        hist += np.bincount(2 * gt[valid].astype(np.int64) + pred[valid], minlength=4).reshape(2, 2)
    iou = hist[1, 1] / (hist[1, 1] + hist[0, 1] + hist[1, 0])
    print(f"{meta['dataset']}: {len(samples)} samples, vehicle IoU {100 * iou:.2f}")
    return float(iou)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    sub = parser.add_subparsers(dest="command", required=True)
    p = sub.add_parser("export", help="write the samples of one evaluation dataset")
    p.add_argument("dataset", choices=DATASETS)
    p.add_argument("out")
    p.add_argument("--images", action="store_true", help="also write every camera frame as a JPEG")
    p.add_argument("--data-root", default=None, help="py123d root (default: $PY123D_DATA_ROOT)")
    p.add_argument("--shard", default="0/1", help="i/n: every n-th sample from i, to export in parallel")
    p.add_argument("--limit", type=int, default=None, help="only the first samples of the shard (for a test)")
    p = sub.add_parser("score", help="vehicle IoU of a folder of predicted masks")
    p.add_argument("export")
    p.add_argument("predictions")
    p.add_argument("--partial", action="store_true", help="accept an export that does not hold every sample (not the benchmark)")
    args = parser.parse_args(argv)
    return export(args) if args.command == "export" else score(args)


if __name__ == "__main__":
    main()
