#!/usr/bin/env bash
# PDM metric cache of the three evaluation scene lists (once, CPU only): what eval.sh reads as NAV123D_METRIC_CACHE.
#
#   bash planning/nav123d/cache_metrics.sh /path/to/metric_cache
#
# Run in nav123d's Python environment with NAV123D_DEVKIT_ROOT and PY123D_DATA_ROOT set. Scenes that already have an
# entry are skipped, so an interrupted run can be relaunched.
set -euo pipefail
HERE=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
OUT=$(realpath -m "${1:?folder of the metric cache}"); shift
export PYTHONPATH=$NAV123D_DEVKIT_ROOT/src${PYTHONPATH:+:$PYTHONPATH}
export NAV123D_EXP_ROOT=${NAV123D_EXP_ROOT:-$NAV123D_DEVKIT_ROOT/exp}
cd "$NAV123D_DEVKIT_ROOT"
python src/nav123d/script/run_metric_caching.py --config-dir "$HERE/config" \
    "test_scene_filter=[lord_wod-perception_val,lord_av2-sensor_val,lord_nuscenes_val]" \
    metric_cache_path="$OUT" "$@"
