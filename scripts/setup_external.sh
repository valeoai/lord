#!/usr/bin/env bash
# Third-party code that is not a pip dependency, pinned by commit, cloned under external/.
#   OVIE   novel view synthesis used for the vertical camera move: github.com/kyutai-labs/ovie @ 20f8ce2
#   py123d unified dataset API and converters: github.com/kesai-labs/py123d @ a63e5a2 (v0.5.1)
#          + patches/py123d_a63e5a2.patch (KITTI-360 box ids, NCore and nuPlan converters, faster mp4 reads)
# Run this BEFORE `uv sync` / `pip install -e .`: pyproject.toml installs py123d from external/py123d.
# The planning stack (NAVSIM / DrivoR) has its own script: planning/navsim/setup.sh.
set -euo pipefail
ROOT=$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)
mkdir -p "$ROOT/external"
if [[ ! -d $ROOT/external/ovie/.git ]]; then
    git clone https://github.com/kyutai-labs/ovie.git "$ROOT/external/ovie"
fi
git -C "$ROOT/external/ovie" checkout -q 20f8ce2
if [[ ! -d $ROOT/external/py123d/.git ]]; then
    git clone https://github.com/kesai-labs/py123d.git "$ROOT/external/py123d"
    git -C "$ROOT/external/py123d" checkout -q a63e5a2
    git -C "$ROOT/external/py123d" apply "$ROOT/patches/py123d_a63e5a2.patch"
fi
echo "py123d ready: $ROOT/external/py123d"
echo "OVIE ready: $ROOT/external/ovie  (weights kyutai/ovie-512 are fetched from the Hugging Face hub on first use)"
