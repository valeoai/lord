#!/usr/bin/env bash
# Closed-loop evaluation of a LoRD planner on one camera rig: AlpaSim's nuPlan track, the 1485 navtest
# scenes, one rollout per scene, on every GPU of this machine.
#
#   bash planning/alpasim/run_rig.sh drivor_lord_s <checkpoint> <rig> <run dir>
#   bash planning/alpasim/run_rig.sh gtrs_lord_b   <checkpoint> <rig> <run dir>
#   bash planning/alpasim/run_rig.sh /path/to/my_driver.sh <argument> <rig> <run dir>     # another planner
#
# <checkpoint>  of planning/navsim/rows/<row>.sh
# Another planner: a script that starts its driver (AlpaSim's EgodriverService on
#               localhost:$ALPASIM_DRIVER_PORT, on $CUDA_VISIBLE_DEVICES) and gets <argument> as $1. See BENCHMARKS.md.
# <rig>         a file of rigs/rig/ (without .yaml), or `nuplan` for the rig of the track itself
# The scenes are split into SHARDS_PER_GPU (default 2) shards per GPU, each with its own driver, renderer and
# runtime. Run the same command again to finish the shards that did not; the scores are in <run dir>/metrics.txt.
set -uo pipefail
HERE=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
source "$HERE/env.sh" || exit 1
ROW=${1:?drivor_lord_s, gtrs_lord_b or a driver script}; CKPT=${2:?checkpoint}; RIG=${3:?rig}; RUN_DIR=$(realpath -m "${4:?run dir}")
[ -f "$ROW" ] && ROW=$(realpath "$ROW")
[ -e "$CKPT" ] && CKPT=$(realpath "$CKPT")
GPUS=${GPUS:-$(nvidia-smi -L | wc -l)}
NUM=$((GPUS * ${SHARDS_PER_GPU:-2}))
mkdir -p "$RUN_DIR"
if [ -f "$RUN_DIR/.num_shards" ] && [ "$(cat "$RUN_DIR/.num_shards")" != "$NUM" ]; then
    echo "ERROR: $RUN_DIR was started with $(cat "$RUN_DIR/.num_shards") shards, not $NUM" >&2; exit 1
fi
echo "$NUM" > "$RUN_DIR/.num_shards"
export OMP_NUM_THREADS=8 OPENBLAS_NUM_THREADS=8 MKL_NUM_THREADS=8 OPENCV_FOR_THREADS_NUM=8   # the shards share the node

pids=()
for shard in $(seq 0 $((NUM - 1))); do
    name=$(printf "shard_%03d" "$shard")
    bash "$HERE/run_shard.sh" "$ROW" "$CKPT" "$RIG" "$RUN_DIR" "$shard" "$NUM" $((shard % GPUS)) > "$RUN_DIR/$name.out" 2>&1 &
    pids+=($!)
    if [ "$shard" = 0 ]; then
        # The renderer compiles gsplat on first use, and concurrent builds break each other: the first shard
        # goes alone until its renderer answers.
        until [ -e "$RUN_DIR/$name/.servers_up" ] || ! kill -0 "${pids[0]}" 2>/dev/null; do sleep 5; done
    fi
done
rc=0
for pid in "${pids[@]}"; do wait "$pid" || rc=1; done
python "$HERE/summarize_run.py" "$RUN_DIR" "$ALPASIM_REPO/src/wizard/configs/nuplan_scenes/navtest_full.yaml"
exit $rc
