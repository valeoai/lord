"""mAP and NDS of a detection results file on one PCCR rig, with the protocol of Table 2.

    python -m lord.tools.score_det results_nusc.json R3            # test split of rig R3, $PCCR_ROOT

The results file is a nuScenes detection submission: ``{"meta": {...}, "results": {sample_token:
[box, ...]}}`` with the sample tokens of the rig's split, boxes in the global frame and
``detection_name`` among ``lord.datasets.pccr_dataset.PCCR_CLASSES``. A sample without
detections must be present with an empty list. From per-sample boxes in the ego frame
(x, y, z of the centre, length, width, height, yaw), write it with
``lord.datasets.pccr_eval.format_results_to_nusc_json(results, infos, folder)``, where ``infos``
is the ``"infos"`` list of ``<rig>/<rig>_infos_<split>.pkl``.

The protocol is the one of the PCCR benchmark (see ``lord.datasets.pccr_eval``): its class names
and ranges, velocity left out of the metrics. ``metrics_summary.json`` is written next to the
results file.
"""
import argparse
import os

from lord.datasets.pccr_eval import CLASSES, evaluate_single

RIGS = ("R1", "R1-f", "R1-r", "R1-t", "R1-c6", "R1-c10", "R2", "R3", "R4", "R5", "R6", "R7", "R8", "R9")


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("results", help="nuScenes detection submission json")
    parser.add_argument("rig", choices=RIGS)
    parser.add_argument("--split", default="test", help="split of the rig (Table 2: test)")
    parser.add_argument("--pccr-root", default=os.environ.get("PCCR_ROOT"), help="PCCR data folder (default: $PCCR_ROOT)")
    args = parser.parse_args(argv)
    if not args.pccr_root:
        parser.error("PCCR_ROOT is not set: source env.sh (see env.example.sh) or pass --pccr-root")
    root = os.path.join(args.pccr_root, args.rig)
    detail = evaluate_single(os.path.abspath(args.results), root, os.path.join(root, f"{args.rig}_infos_{args.split}.pkl"))
    prefix = "pts_bbox_NuScenes/"
    print(f"{args.rig} {args.split}: mAP {100 * detail[prefix + 'mAP']:.2f}  NDS {100 * detail[prefix + 'NDS']:.2f}")
    print("  AP per class: " + "  ".join(f"{name} {100 * detail[prefix + name + '_AP']:.1f}" for name in CLASSES if prefix + name + "_AP" in detail))
    return detail


if __name__ == "__main__":
    main()
