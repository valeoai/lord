#!/usr/bin/env bash
# Build the NAVSIM v1 training / evaluation tree used by the planning rows:
# upstream DrivoR (https://github.com/valeoai/DrivoR, commit 62ec73d, itself a NAVSIM v1 fork)
#   + lord.patch   our changes to upstream files (LoRD as an image branch of the DrivoR agent, DDP fixes)
#   + overlay/     new files (LoRD encoder, GTRS-Dense + LoRD agent, vendored GTRS-Dense model files)
# Result: external/DrivoR, installed in the current Python environment in editable mode.
set -euo pipefail
ROOT=$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)
DST=${1:-$ROOT/external/DrivoR}
COMMIT=62ec73d
if [[ ! -d $DST/.git ]]; then
    git clone https://github.com/valeoai/DrivoR.git "$DST"
fi
git -C "$DST" checkout -q "$COMMIT"
git -C "$DST" apply --check "$ROOT/planning/navsim/lord.patch"   # fails if the tree is not pristine
git -C "$DST" apply "$ROOT/planning/navsim/lord.patch"
cp -r "$ROOT/planning/navsim/overlay/." "$DST/"
pip install -e "$DST" -e "$DST/nuplan-devkit" tensorboard   # tensorboard: the training script logs to it
pip install -e "$ROOT"            # `lord`: the planner imports lord.models / lord.geometry
echo "NAVSIM tree ready: $DST"
