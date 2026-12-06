"""PCCR detection evaluation (mAP / NDS), following the protocol of the PCCR benchmark.

Same protocol as the benchmark's BEVDet baselines, without the mm* dependencies: custom
class names and eval ranges, subset filtering by the split's sample tokens, velocity
discarded from the metrics, and NDS recomputed without vel_err. Runs on nuscenes-devkit
against each rig's ``v1.0-*`` tables.

The devkit patching below is what makes the numbers comparable to the published
baselines; do not simplify it.
"""

import json
import os
import pickle
from contextlib import contextmanager
from os import path as osp

import numpy as np
import pyquaternion
from nuscenes.utils.data_classes import Box as NuScenesBox

from lord.datasets.pccr_dataset import PCCR_CLASSES

CLASSES = PCCR_CLASSES

DEFAULT_ATTRIBUTE = {
    "car": "vehicle.parked",
    "truck": "vehicle.parked",
    "bus": "vehicle.moving",
    "bicycle": "cycle.without_rider",
    "motorcycle": "cycle.without_rider",
    "adult": "pedestrian.moving",
    "child": "pedestrian.moving",
    "traffic_sign": "",
    "traffic_light": "",
}

ERR_NAME_MAPPING = {
    "trans_err": "mATE",
    "scale_err": "mASE",
    "orient_err": "mAOE",
    "vel_err": "mAVE",
    "attr_err": "mAAE",
}

DEFAULT_CLASS_RANGE = {
    "car": 50,
    "truck": 50,
    "bus": 50,
    "bicycle": 40,
    "motorcycle": 40,
    "adult": 40,
    "child": 40,
    "traffic_sign": 30,
    "traffic_light": 30,
}

ATTRIBUTE_NAME_MAPPING = {
    "adult_moving": "pedestrian.moving",
    "adult_standing": "pedestrian.standing",
    "moving": "vehicle.moving",
    "parked": "vehicle.parked",
    "stopped": "vehicle.stopped",
    "with_rider": "cycle.with_rider",
    "without_rider": "cycle.without_rider",
}

EVAL_SET_MAP = {
    "v1.0-mini": "mini_val",
    "v1.0-trainval": "val",
    "v1.0-test": "test",
}

# Loading the nuScenes tables dominates the cost of a per-epoch validation eval,
# and the tables are immutable for a given (version, root) — cache the object.
_NUSC_CACHE = {}


def get_nuscenes(version, data_root):
    from nuscenes import NuScenes

    key = (version, os.path.abspath(data_root))
    if key not in _NUSC_CACHE:
        _NUSC_CACHE[key] = NuScenes(version=version, dataroot=data_root, verbose=False)
    return _NUSC_CACHE[key]


def load_infos(ann_file):
    with open(ann_file, "rb") as f:
        data = pickle.load(f)
    infos = sorted(data["infos"], key=lambda info: info["timestamp"])
    return infos, data["metadata"]["version"]


def build_eval_detection_config(classes=CLASSES, class_range=None):
    from nuscenes.eval.detection.config import config_factory

    ranges = dict(DEFAULT_CLASS_RANGE)
    if class_range:
        ranges.update(class_range)
    cfg = config_factory("detection_cvpr_2019")
    # Attribute assignment bypasses DetectionConfig's DETECTION_NAMES assert.
    cfg.class_names = list(classes)
    cfg.class_range = {name: ranges[name] for name in classes}
    return cfg


def format_results_to_nusc_json(results, infos, jsonfile_prefix,
                                classes=CLASSES, box_frame="ego"):
    """Convert per-sample detections into a nuScenes submission json.

    Args:
        results: list of dicts with 'boxes' (M, 7) [x, y, z_center, l, w, h, yaw],
            'scores' (M,), 'labels' (M,) and 'token' (the sample token).
        infos: info list of the split (order irrelevant; keyed by token).
        box_frame: frame the boxes are expressed in: 'ego' (the detector's frame) or
            'lidar'.

    Results are keyed by sample token, so the duplicate samples a DDP
    ``DistributedSampler`` pads the last batch with simply overwrite each other.
    """
    info_by_token = {info["token"]: info for info in infos}
    nusc_annos = {}
    for det in results:
        sample_token = det["token"]
        info = info_by_token[sample_token]

        l2e_rot = pyquaternion.Quaternion(info["lidar2ego_rotation"])
        l2e_t = np.array(info["lidar2ego_translation"])
        e2g_rot = pyquaternion.Quaternion(info["ego2global_rotation"])
        e2g_t = np.array(info["ego2global_translation"])

        annos = []
        for box, score, label in zip(det["boxes"], det["scores"], det["labels"]):
            name = classes[int(label)]
            center = box[:3]
            wlh = box[[4, 3, 5]]
            quat = pyquaternion.Quaternion(axis=[0, 0, 1], radians=box[6])
            nusc_box = NuScenesBox(center, wlh, quat, velocity=(0.0, 0.0, 0.0))
            if box_frame == "lidar":
                nusc_box.rotate(l2e_rot)
                nusc_box.translate(l2e_t)
            nusc_box.rotate(e2g_rot)
            nusc_box.translate(e2g_t)
            annos.append(
                dict(
                    sample_token=sample_token,
                    translation=nusc_box.center.tolist(),
                    size=nusc_box.wlh.tolist(),
                    rotation=nusc_box.orientation.elements.tolist(),
                    velocity=[0.0, 0.0],
                    detection_name=name,
                    detection_score=float(score),
                    attribute_name=DEFAULT_ATTRIBUTE[name],
                ))
        nusc_annos[sample_token] = annos

    # Samples without predictions must still appear in the submission.
    for info in infos:
        nusc_annos.setdefault(info["token"], [])

    nusc_submissions = {
        "meta": dict(use_camera=True, use_lidar=False, use_radar=False,
                     use_map=False, use_external=False),
        "results": nusc_annos,
    }
    os.makedirs(jsonfile_prefix, exist_ok=True)
    res_path = osp.join(jsonfile_prefix, "results_nusc.json")
    with open(res_path, "w") as f:
        json.dump(nusc_submissions, f)
    return res_path


def _get_eval_splits(nusc, infos):
    dataset_scene_names = []
    seen_scene_tokens = set()
    for info in infos:
        scene_token = info.get("scene_token")
        if scene_token in seen_scene_tokens:
            continue
        seen_scene_tokens.add(scene_token)
        dataset_scene_names.append(nusc.get("scene", scene_token)["name"])

    return dict(
        train=list(dataset_scene_names),
        val=list(dataset_scene_names),
        test=list(dataset_scene_names),
        mini_train=list(dataset_scene_names),
        mini_val=list(dataset_scene_names))


def _map_category_to_detection_name(category_name, classes, name_mapping):
    if category_name in classes:
        return category_name
    return name_mapping.get(category_name)


@contextmanager
def patched_nuscenes_eval(nusc, infos, classes=CLASSES):
    """Patch nuscenes-devkit for PCCR classes and subset filtering.

    Mirrors the patching of the benchmark's BEVDet baseline.
    """
    from nuscenes.eval.common.data_classes import EvalBoxes
    from nuscenes.eval.common import loaders as eval_loaders
    from nuscenes.eval.detection import constants as detection_constants
    from nuscenes.eval.detection import data_classes as detection_data_classes
    from nuscenes.eval.detection import evaluate as detection_evaluate
    from nuscenes.eval.detection import utils as detection_utils

    original_split_factory = eval_loaders.create_splits_scenes
    original_load_prediction = eval_loaders.load_prediction
    original_load_gt = eval_loaders.load_gt
    original_category_mapper = eval_loaders.category_to_detection_name
    original_detection_category_mapper = \
        detection_utils.category_to_detection_name
    original_detection_names = detection_constants.DETECTION_NAMES
    original_data_class_detection_names = \
        detection_data_classes.DETECTION_NAMES
    original_attribute_names = detection_constants.ATTRIBUTE_NAMES
    original_data_class_attribute_names = \
        detection_data_classes.ATTRIBUTE_NAMES
    original_evaluate_load_prediction = detection_evaluate.load_prediction
    original_evaluate_load_gt = detection_evaluate.load_gt
    original_nusc_attributes = [attr["name"] for attr in nusc.attribute]

    dataset_sample_tokens = [info["token"] for info in infos]
    category_mapper = lambda name: _map_category_to_detection_name(
        name, classes, {})

    def subset_eval_boxes(eval_boxes, include_empty=False):
        filtered_eval_boxes = EvalBoxes()
        for sample_token in dataset_sample_tokens:
            if sample_token in eval_boxes.sample_tokens:
                filtered_eval_boxes.add_boxes(
                    sample_token, eval_boxes[sample_token])
            elif include_empty:
                filtered_eval_boxes.add_boxes(sample_token, [])
        return filtered_eval_boxes

    def load_prediction_subset(*args, **kwargs):
        pred_boxes, meta = original_load_prediction(*args, **kwargs)
        return subset_eval_boxes(pred_boxes, include_empty=True), meta

    def load_gt_subset(*args, **kwargs):
        gt_boxes = original_load_gt(*args, **kwargs)
        return subset_eval_boxes(gt_boxes, include_empty=True)

    eval_loaders.create_splits_scenes = lambda: _get_eval_splits(nusc, infos)
    eval_loaders.load_prediction = load_prediction_subset
    eval_loaders.load_gt = load_gt_subset
    eval_loaders.category_to_detection_name = category_mapper
    detection_evaluate.load_prediction = load_prediction_subset
    detection_evaluate.load_gt = load_gt_subset
    detection_utils.category_to_detection_name = category_mapper
    detection_constants.DETECTION_NAMES = list(classes)
    detection_data_classes.DETECTION_NAMES = detection_constants.DETECTION_NAMES
    detection_constants.ATTRIBUTE_NAMES = sorted(
        set(original_attribute_names) |
        set(ATTRIBUTE_NAME_MAPPING.keys()) |
        set(ATTRIBUTE_NAME_MAPPING.values()))
    detection_data_classes.ATTRIBUTE_NAMES = \
        detection_constants.ATTRIBUTE_NAMES
    for attr in nusc.attribute:
        attr["name"] = ATTRIBUTE_NAME_MAPPING.get(attr["name"], attr["name"])
    try:
        yield
    finally:
        eval_loaders.create_splits_scenes = original_split_factory
        eval_loaders.load_prediction = original_load_prediction
        eval_loaders.load_gt = original_load_gt
        eval_loaders.category_to_detection_name = original_category_mapper
        detection_evaluate.load_prediction = original_evaluate_load_prediction
        detection_evaluate.load_gt = original_evaluate_load_gt
        detection_utils.category_to_detection_name = \
            original_detection_category_mapper
        detection_constants.DETECTION_NAMES = original_detection_names
        detection_data_classes.DETECTION_NAMES = \
            original_data_class_detection_names
        detection_constants.ATTRIBUTE_NAMES = original_attribute_names
        detection_data_classes.ATTRIBUTE_NAMES = \
            original_data_class_attribute_names
        for attr, original_name in zip(nusc.attribute, original_nusc_attributes):
            attr["name"] = original_name


def compute_nds(metrics, eval_config, discard_velocity_eval=True):
    """NDS recomputed without the velocity term (PCCR discards velocity)."""
    if not discard_velocity_eval:
        return metrics["nd_score"]

    tp_scores = []
    for metric_name, metric_value in metrics["tp_errors"].items():
        if metric_name == "vel_err":
            continue
        if metric_value is None or not np.isfinite(metric_value):
            continue
        tp_scores.append(max(0.0, 1.0 - metric_value))

    numerator = (
        eval_config.mean_ap_weight * metrics["mean_ap"] + sum(tp_scores))
    denominator = eval_config.mean_ap_weight + len(tp_scores)
    if denominator == 0:
        return 0.0
    return numerator / denominator


def evaluate_single(result_path,
                    data_root,
                    ann_file,
                    classes=CLASSES,
                    class_range=None,
                    discard_velocity_eval=True,
                    result_name="pts_bbox"):
    """Run the patched nuScenes eval; returns the BEVDet-compatible detail dict."""
    from nuscenes.eval.detection.evaluate import NuScenesEval

    infos, version = load_infos(ann_file)
    eval_config = build_eval_detection_config(classes, class_range)

    output_dir = osp.join(*osp.split(result_path)[:-1])
    nusc = get_nuscenes(version, data_root)
    with patched_nuscenes_eval(nusc, infos, classes):
        nusc_eval = NuScenesEval(
            nusc,
            config=eval_config,
            result_path=result_path,
            eval_set=EVAL_SET_MAP[version],
            output_dir=output_dir,
            verbose=False)
        nusc_eval.main(render_curves=False)

    with open(osp.join(output_dir, "metrics_summary.json")) as f:
        metrics = json.load(f)
    detail = {}
    metric_prefix = f"{result_name}_NuScenes"
    for name in classes:
        for key, value in metrics["label_aps"].get(name, {}).items():
            detail[f"{metric_prefix}/{name}_AP_dist_{key}"] = \
                float("{:.4f}".format(value))
        for key, value in metrics["label_tp_errors"].get(name, {}).items():
            if discard_velocity_eval and key == "vel_err":
                continue
            detail[f"{metric_prefix}/{name}_{key}"] = \
                float("{:.4f}".format(value))

    for key, value in metrics["tp_errors"].items():
        if discard_velocity_eval and key == "vel_err":
            continue
        detail[f"{metric_prefix}/{ERR_NAME_MAPPING[key]}"] = \
            float("{:.4f}".format(value))

    detail[f"{metric_prefix}/NDS"] = compute_nds(
        metrics, eval_config, discard_velocity_eval)
    detail[f"{metric_prefix}/mAP"] = metrics["mean_ap"]
    # Per-class AP (mean over the 4 distance thresholds).
    for name in classes:
        aps = list(metrics["label_aps"].get(name, {}).values())
        if aps:
            detail[f"{metric_prefix}/{name}_AP"] = float(np.mean(aps))
    return detail

