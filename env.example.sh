# Where things are on your machine.
#
#   1. copy this file:        cp env.example.sh env.sh
#   2. edit the three paths below in env.sh
#   3. load it in each new terminal:   source env.sh
#
# The scripts in scripts/ and planning/ load env.sh by themselves.

LORD_ROOT=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)   # this repository

# Folder of the py123d datasets (it contains logs/ and maps/). Used by segmentation and by the planning pretraining.
export PY123D_DATA_ROOT=/path/to/py123d_datasets

# The data/ folder of PCCR (it contains R1/, R2/, ...). Used by detection only: leave it if you do not run detection.
export PCCR_ROOT=/path/to/pccr/data

# Where checkpoints, logs and scores are written. One sub-folder per run.
export LORD_RUNS=$LORD_ROOT/runs

# Only if your compute nodes have no internet. The first run downloads the DINOv2 weights (torch.hub) and the OVIE
# weights (Hugging Face). Download them once from a node with internet, by running any command of the README there
# with these two folders set, then uncomment the line so that every job reads them from disk.
# export TORCH_HOME=/path/to/cache/torch HF_HOME=/path/to/cache/hf HF_HUB_OFFLINE=1
