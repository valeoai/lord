#!/usr/bin/env bash
# One shard of run_rig.sh on one GPU: the scenes SHARD, SHARD + NUM, ... of the navtest list.
#   bash run_shard.sh PLANNER CHECKPOINT RIG RUN_DIR SHARD NUM GPU
# A shard that already has results is skipped.
set -euo pipefail
HERE=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
LORD_ROOT=$(cd "$HERE/../.." && pwd)
source "$HERE/env.sh"
ROW=$1; CKPT=$2; RIG=$3; RUN_DIR=$4; SHARD=$5; NUM=$6; GPU=$7
LOG_DIR=$RUN_DIR/$(printf "shard_%03d" "$SHARD")
[ -f "$LOG_DIR/aggregate/results-summary.json" ] && { echo ">> shard $SHARD done"; exit 0; }
rm -rf "$LOG_DIR"; mkdir -p "$LOG_DIR"
# ports: AlpaSim's services from BASEPORT, 100 apart; the drivers above all of them
BASEPORT=$((6000 + 100 * SHARD))
export ALPASIM_DRIVER_HOST=localhost ALPASIM_DRIVER_PORT=$((9000 + SHARD))

# The driver: the planner as AlpaSim's policy service, listening on $ALPASIM_DRIVER_PORT.
if [ -f "$ROW" ]; then   # another planner: its own driver script, called with the checkpoint argument
    CUDA_VISIBLE_DEVICES=$GPU bash "$ROW" "$CKPT" > "$LOG_DIR/driver.log" 2>&1 &
else                     # a LoRD row
    CUDA_VISIBLE_DEVICES=$GPU PYTHONPATH=$HERE:$LORD_ROOT/planning/nav123d:$LORD_ROOT${PYTHONPATH:+:$PYTHONPATH} \
        LORD_AGENT_CONFIG=$LORD_ROOT/planning/nav123d/config/agent/$ROW.yaml LORD_CHECKPOINT=$CKPT \
        python -m rig_driver.driver > "$LOG_DIR/driver.log" 2>&1 &
fi
DRIVER_PID=$!
trap 'kill $DRIVER_PID 2>/dev/null || true' EXIT

# AlpaSim's wizard writes the configuration of the run and the commands of its services.
SCENES=$(python - "$ALPASIM_REPO/src/wizard/configs/nuplan_scenes/navtest_full.yaml" "$SHARD" "$NUM" <<'PY'
import sys, yaml
ids = sorted(yaml.safe_load(open(sys.argv[1]))["scenes"]["scene_ids"])[int(sys.argv[2])::int(sys.argv[3])]
print("[" + ",".join(f"'{s}'" for s in ids) + "]")
PY
)
OVERRIDES=("scenes.scene_ids=$SCENES" runtime.simulation_config.n_rollouts=1)
if [ "$RIG" != nuplan ]; then
    [ -f "$HERE/rigs/rig/$RIG.yaml" ] || { echo "ERROR: no rig $HERE/rigs/rig/$RIG.yaml" >&2; exit 1; }
    OVERRIDES+=("hydra.searchpath=[file://$HERE/rigs]" "+rig=$RIG")
fi
echo ">> shard $SHARD/$NUM on GPU $GPU, rig $RIG"
# from LOG_DIR: the wizard's config validation writes outputs/ in the working directory
(cd "$LOG_DIR" && GIT_PYTHON_REFRESH=quiet alpasim_wizard +e2e_challenge_nuplan=full wizard.run_method=NONE \
    wizard.log_dir="$LOG_DIR" wizard.baseport="$BASEPORT" "services.renderer.gpus=[$GPU]" "hydra.run.dir=$LOG_DIR/hydra" \
    "${OVERRIDES[@]}") > "$LOG_DIR/wizard.log" 2>&1 || { echo "wizard failed:"; tail -5 "$LOG_DIR/wizard.log"; exit 1; }
if [ "$RIG" != nuplan ]; then
    # AlpaSim's renderer draws the cameras recorded with a scene; ours draws the rig the runtime asks for.
    grep -q "uv run alpasim-mtgs-server" "$LOG_DIR/docker-compose.yaml" \
        || { echo "ERROR: no alpasim-mtgs-server in $LOG_DIR/docker-compose.yaml" >&2; exit 1; }
    sed -i "s#uv run alpasim-mtgs-server#python $HERE/mtgs_rig_server.py#" "$LOG_DIR/docker-compose.yaml"
    grep -q "extra_cameras" "$LOG_DIR/generated-user-config-0.yaml" \
        || { echo "ERROR: the rig did not reach the runtime config" >&2; exit 1; }
fi

python "$HERE/wait_for_driver.py" "localhost:$ALPASIM_DRIVER_PORT" "$DRIVER_PID" \
    || { echo "driver failed:"; tail -5 "$LOG_DIR/driver.log"; exit 1; }
python "$HERE/run_local.py" "$LOG_DIR"
