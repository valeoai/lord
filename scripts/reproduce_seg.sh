#!/usr/bin/env bash
# Reproduce one segmentation result of the paper (Table 1 or one of its ablations), from scratch:
#
#     1. pretrain the tokenizer      2. finetune on nuScenes      3. evaluate on the 7 datasets
#
# Usage:     bash scripts/reproduce_seg.sh <result folder>
# Examples:  bash scripts/reproduce_seg.sh seg/lord_s
#            bash scripts/reproduce_seg.sh seg/ablations/no_novel_view
#            DATASETS="wod av2" bash scripts/reproduce_seg.sh seg/lord_s        (evaluate on these datasets only)
#
# The result folders are the ones listed in the README. The script can be stopped and launched again: finished
# steps are skipped and an interrupted training resumes. The scores are printed at the end.
set -euo pipefail

# Work from the repository, with its Python environment and the paths of env.sh (README, "Install").
cd "$(dirname "${BASH_SOURCE[0]}")/.."
if [ -z "${VIRTUAL_ENV:-}" ] && [ -f .venv/bin/activate ]; then source .venv/bin/activate; fi
if [ -f env.sh ]; then source env.sh; fi

RESULT=${1:?give the folder of a result, for example: seg/lord_s}
CONFIGS=configs/$RESULT
[ -d "$CONFIGS" ] || { echo "there is no folder $CONFIGS" >&2; exit 1; }
DATASETS=${DATASETS:-nuscenes av2 kitti360 nuplan wod pandaset ncore}
# Folder of the finetuned model: <runs>/<name written in finetune.yaml>
OUT=${LORD_RUNS:-runs}/$(grep '^name:' "$CONFIGS/finetune.yaml" | cut -d' ' -f2)

echo "=== 1/3 pretraining"
if [ -f "$CONFIGS/pretrain.yaml" ]; then
    python -m lord.train "$CONFIGS/pretrain.yaml"
else
    # "without pretraining" ablation: an untrained tokenizer of the same architecture replaces this step
    python -m lord.tools.random_tokenizer configs/seg/lord_s/pretrain.yaml
fi

echo "=== 2/3 finetuning"
python -m lord.train "$CONFIGS/finetune.yaml"

echo "=== 3/3 evaluation"
# The two results that read whole images instead of virtual cameras need one more config file here.
EXTRA=""
case $RESULT in *no_virtual_cameras|*focal_aug) EXTRA=configs/seg/eval/untiled.yaml ;; esac
for DATASET in $DATASETS; do
    python -m lord.train "$CONFIGS/finetune.yaml" "configs/seg/eval/$DATASET.yaml" $EXTRA | tee "$OUT/eval_$DATASET.txt"
done

echo "=== vehicle IoU of $RESULT (full outputs in $OUT/eval_<dataset>.txt)"
for DATASET in $DATASETS; do
    grep '^val/iou_vehicle:' "$OUT/eval_$DATASET.txt" | tail -1 | awk -v d="$DATASET" '{printf "%-10s %.1f\n", d, 100 * $2}'
done
