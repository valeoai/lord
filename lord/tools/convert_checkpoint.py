"""Import a checkpoint trained before this release (the paper's runs) as the output of a row.

    python -m lord.tools.convert_checkpoint configs/seg/lord_s/pretrain.yaml /old/pretrain/last.ckpt
    python -m lord.tools.convert_checkpoint configs/seg/lord_s/finetune.yaml /old/finetune/last.ckpt

Pre-release checkpoints carry hyper-parameters of options that no longer exist, pickled with
the old module paths, so they cannot be opened directly. Their weights are unchanged: this
builds the row's model from its config, loads the old `state_dict` into it (every key and
shape must match) and writes `${output_dir}/checkpoints/last.ckpt` plus the `DONE` marker, as
if the row had been trained here. Convert the pretraining of a row before its finetune.
"""
import pickle
import sys
from pathlib import Path

import lightning
import torch
from hydra.utils import instantiate

from lord.train import load_config


class _Placeholder:
    """Stands in for any class of the old code base found in the pickle (only tensors are kept)."""

    def __init__(self, *args, **kwargs):
        pass

    def __call__(self, *args, **kwargs):
        return self

    def __setstate__(self, state):
        pass


class _Unpickler(pickle.Unpickler):
    def find_class(self, module, name):
        if module.split(".")[0] == "src":
            return _Placeholder
        return super().find_class(module, name)


class _Pickle:
    """`pickle_module` for torch.load that tolerates the old `src.*` import paths."""

    __name__ = "pickle"
    Unpickler = _Unpickler
    load = staticmethod(lambda f, **kw: _Unpickler(f, **kw).load())


def main() -> None:
    cfg = load_config(sys.argv[1:-1])
    old = torch.load(sys.argv[-1], map_location="cpu", weights_only=False, pickle_module=_Pickle)
    state = old["state_dict"]

    lightning.seed_everything(cfg.seed, workers=True)
    model = instantiate(cfg.model)
    own = model.state_dict()
    # The frozen teacher is not stored in checkpoints (SceneTokenizer.on_save_checkpoint).
    missing = [k for k in own if k not in state and ".teacher." not in k]
    unexpected = [k for k in state if k not in own]
    shapes = [k for k in state if k in own and state[k].shape != own[k].shape]
    if missing or unexpected or shapes:
        raise SystemExit(f"{sys.argv[-1]} does not fit {cfg.name}:\n  missing {missing[:5]}\n"
                         f"  unexpected {unexpected[:5]}\n  shape mismatch {shapes[:5]}")
    model.load_state_dict(state, strict=False)

    out = Path(cfg.output_dir)
    (out / "checkpoints").mkdir(parents=True, exist_ok=True)
    checkpoint = {"state_dict": model.state_dict(), "hyper_parameters": dict(model.hparams),
                  "pytorch-lightning_version": lightning.__version__,
                  "epoch": old.get("epoch", 0), "global_step": old.get("global_step", 0)}
    model.on_save_checkpoint(checkpoint)
    torch.save(checkpoint, out / "checkpoints" / "last.ckpt")
    (out / "DONE").write_text(f"imported from {sys.argv[-1]} (epoch {old.get('epoch')})\n")
    print(f"{len(state)} tensors -> {out / 'checkpoints' / 'last.ckpt'}")


if __name__ == "__main__":
    main()
