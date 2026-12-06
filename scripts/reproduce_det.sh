#!/usr/bin/env bash
# Reproduce one detection result of the paper (Table 2), from scratch:
#
#     1. pretrain the tokenizer on PCCR Rig 1      2. finetune on Rig 1      3. evaluate on the 14 rigs
#
# Usage:     bash scripts/reproduce_det.sh <result folder>
# Examples:  bash scripts/reproduce_det.sh det/lord_s
#            RIGS="R1 R5" bash scripts/reproduce_det.sh det/lord_s              (evaluate on these rigs only)
#
# The result folders are the ones listed in the README. The script can be stopped and launched again: finished
# steps are skipped and an interrupted training resumes. The scores are printed at the end.
set -euo pipefail

# Work from the repository, with its Python environment and the paths of env.sh (README, "Install").
cd "$(dirname "${BASH_SOURCE[0]}")/.."
if [ -z "${VIRTUAL_ENV:-}" ] && [ -f .venv/bin/activate ]; then source .venv/bin/activate; fi
if [ -f env.sh ]; then source env.sh; fi

RESULT=${1:?give the folder of a result, for example: det/lord_s}
CONFIGS=configs/$RESULT
[ -d "$CONFIGS" ] || { echo "there is no folder $CONFIGS" >&2; exit 1; }
RIGS=${RIGS:-R1 R1-f R1-r R1-t R1-c6 R1-c10 R2 R3 R4 R5 R6 R7 R8 R9}
# Folder of the finetuned model: <runs>/<name written in finetune.yaml>
OUT=${LORD_RUNS:-runs}/$(grep '^name:' "$CONFIGS/finetune.yaml" | cut -d' ' -f2)

echo "=== 1/3 pretraining"
python -m lord.train "$CONFIGS/pretrain.yaml"

echo "=== 2/3 finetuning"
python -m lord.train "$CONFIGS/finetune.yaml"

echo "=== 3/3 evaluation"
for RIG in $RIGS; do
    python -m lord.train "$CONFIGS/finetune.yaml" configs/det/eval.yaml "data.val_dataset_config.rigs=$RIG" | tee "$OUT/eval_$RIG.txt"
done

echo "=== mAP of $RESULT (full outputs in $OUT/eval_<rig>.txt)"
for RIG in $RIGS; do
    grep '^val/mAP:' "$OUT/eval_$RIG.txt" | tail -1 | awk -v r="$RIG" '{printf "%-7s %.1f\n", r, 100 * $2}'
done
