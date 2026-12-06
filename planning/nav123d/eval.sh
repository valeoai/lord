#!/usr/bin/env bash
# Table 3, zero-shot open-loop EPDMS on WOD / Argoverse 2 / nuScenes with nav123d.
#
#   bash planning/nav123d/eval.sh drivor_lord_s <checkpoint>     # 82.4 / 79.6 / 87.6
#   bash planning/nav123d/eval.sh gtrs_lord_b   <checkpoint>     # 78.4 / 78.8 / 86.5
#
# Another planner: any nav123d agent config, of nav123d or copied to config/agent/, on the same scenes (BENCHMARKS.md):
#   bash planning/nav123d/eval.sh <agent> <checkpoint or -> [hydra overrides]
#
# <checkpoint> of planning/navsim/rows/<row>.sh. Run in nav123d's Python environment, with
#   NAV123D_DEVKIT_ROOT   a nav123d checkout (nothing is copied into it)
#   PY123D_DATA_ROOT      py123d datasets: wod-perception_val, av2-sensor_val, nuscenes_val
#   NAV123D_METRIC_CACHE  PDM metric cache of the three scene lists (planning/nav123d/cache_metrics.sh)
# One process per dataset; give each its own GPU (CUDA_VISIBLE_DEVICES) on a multi-GPU node.
set -euo pipefail
HERE=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
[ -f "$HERE/../../env.sh" ] && source "$HERE/../../env.sh"   # the weight caches
ROW=${1:?drivor_lord_s, gtrs_lord_b or another agent}; CKPT=${2:?checkpoint, or - for an agent without one}; shift 2
CKPT_ARG=(); [ "$CKPT" != - ] && CKPT_ARG=(agent.checkpoint_path="$(realpath "$CKPT")")
# the planner (lord_agents) and the LoRD code it imports
export PYTHONPATH=$HERE:$(cd "$HERE/../.." && pwd):$NAV123D_DEVKIT_ROOT/src${PYTHONPATH:+:$PYTHONPATH}
cd "$NAV123D_DEVKIT_ROOT"
for DS in ${DATASETS:-wod-perception_val av2-sensor_val nuscenes_val}; do
    OUT=${NAV123D_EXP_ROOT:-$PWD/exp}/lord/$ROW/$DS; mkdir -p "$OUT"
    # --config-dir adds config/agent and config/test_scene_filter to nav123d's own config groups
    python src/nav123d/script/run_evaluation_gpu_ray.py --config-dir "$HERE/config" \
        agent=$ROW "${CKPT_ARG[@]}" test_scene_filter=lord_$DS \
        metrics.pdm_metric.metric_cache_path="$NAV123D_METRIC_CACHE" \
        experiment_name=${ROW}_on_$DS output_dir="$OUT" \
        execution=process_pool_executor execution.max_workers=10 \
        +use_amp=false +batch_size=1 +num_dataloader_workers=6 "$@"
    echo "$DS: $OUT/results.csv"
done
