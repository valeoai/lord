# Site settings of planning/alpasim: copy to env.sh and edit. Before run_rig.sh, activate AlpaSim's Python
# environment (`alpasim_wizard` on PATH) with a CUDA toolchain the renderer can compile gsplat with.
# The driver runs in the same environment: it also needs torch, torchvision, lightning, einops, omegaconf and
# OpenCV, and the DINOv2 weights in torch's hub cache (TORCH_HOME) when the compute nodes are offline.
_root=$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd); [ -f "$_root/env.sh" ] && source "$_root/env.sh"   # the weight caches
export ALPASIM_REPO=/path/to/alpasim                        # NVlabs/alpasim, branch e2e_challenge (we used 2023534)
export ALPASIM_NUPLAN_ROOT=/path/to/alpasim-nuplan-track    # the data of the nuPlan track
# GPUs that the renderer's gsplat build list (8.9;9.0+PTX) does not cover, e.g. A100: build for the host instead.
# export ALPASIM_KEEP_HOST_ARCH=1 TORCH_CUDA_ARCH_LIST=8.0
