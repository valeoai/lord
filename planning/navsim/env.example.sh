# Paths the planning rows read. Copy to env.sh and edit; rows/*.sh source planning/navsim/env.sh.
export LORD_ROOT=$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)
[ -f "$LORD_ROOT/env.sh" ] && source "$LORD_ROOT/env.sh"   # LORD_RUNS and the weight caches
export NAVSIM_DEVKIT_ROOT=$LORD_ROOT/external/DrivoR
export OPENSCENE_DATA_ROOT=/path/to/openscene-v1.1          # NAVSIM logs + sensor blobs (all 8 cameras for the GTRS row)
export NUPLAN_MAPS_ROOT=/path/to/maps
export NUPLAN_MAP_VERSION=nuplan-maps-v1.0
export NAVSIM_METRIC_CACHE_ROOT=/path/to/navsim_metric_cache  # navsim's run_metric_caching.py for navtrain and navtest
export NAVSIM_EXP_ROOT=${LORD_RUNS:-$LORD_ROOT/runs}/planning
export SUBSCORE_PATH=$NAVSIM_EXP_ROOT NUPLAN_EXP_ROOT=$NAVSIM_EXP_ROOT NUPLAN_DATA_ROOT=$(dirname "$OPENSCENE_DATA_ROOT")
# GTRS row only: GTRS's released trajectory vocabulary and PDM scores of navtrain (github.com/NVlabs/GTRS)
export GTRS_DATA_ROOT=/path/to/gtrs    # models/gtrs_vocab_16384.npy, score_store/navtrain_16384 (convert_gtrs_scores.py)
