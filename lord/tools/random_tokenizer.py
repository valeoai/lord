"""Write a randomly initialised tokenizer checkpoint: the start of the "w/o pretraining" ablation.

    python -m lord.tools.random_tokenizer configs/seg/lord_s/pretrain.yaml

The checkpoint has the layout of a pretraining checkpoint, so the finetune loads it the same
way. The DINOv2 student keeps its released weights; the tokenizer and BEV decoder are random.
Output: ${runs_dir}/<row>_random_init.ckpt, e.g. runs/seg_lord_s_random_init.ckpt.
"""
import sys
from pathlib import Path

import lightning
import torch
from hydra.utils import instantiate

from lord.train import load_config


def main() -> None:
    cfg = load_config(sys.argv[1:])
    out = Path(cfg.runs_dir) / (cfg.name.removesuffix("_pretrain") + "_random_init.ckpt")
    if out.exists():
        print(f"already there: {out}")
        return
    lightning.seed_everything(cfg.seed, workers=True)
    model = instantiate(cfg.model)
    out.parent.mkdir(parents=True, exist_ok=True)
    torch.save({"state_dict": model.state_dict(), "hyper_parameters": dict(model.hparams),
                "pytorch-lightning_version": lightning.__version__, "epoch": 0, "global_step": 0}, out)
    print(f"wrote {out}")


if __name__ == "__main__":
    main()
