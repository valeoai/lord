"""Train or evaluate one row of the paper from one flat YAML file.

    python -m lord.train configs/seg/lord_s/pretrain.yaml
    python -m lord.train configs/seg/lord_s/finetune.yaml
    python -m lord.train configs/seg/lord_s/finetune.yaml configs/seg/eval/wod.yaml
    python -m lord.train configs/seg/lord_s/pretrain.yaml configs/debug.yaml data.num_workers=4

Arguments are merged left to right: YAML files first, then `key=value` overrides. There is
no other composition: what a row runs with is what its file says. Each file has

    name        run name; outputs go to ${runs_dir}/${name}
    mode        train | validate
    data        the LightningDataModule   (built with hydra.utils.instantiate, `_target_`)
    model       the LightningModule
    trainer     lightning.Trainer arguments
    checkpoint  lightning ModelCheckpoint arguments

A training run that was interrupted resumes from its `checkpoints/last.ckpt`; a finished one
(marked by a `DONE` file) is skipped, so a job can simply be resubmitted.
"""
import os
import re
import sys
from pathlib import Path

import lightning as L
import torch
from hydra.utils import instantiate
from lightning.pytorch.callbacks import ModelCheckpoint
from lightning.pytorch.loggers import CSVLogger, WandbLogger
from omegaconf import DictConfig, OmegaConf

from lord.utils import RankedLogger

log = RankedLogger(__name__, rank_zero_only=True)


def load_config(argv: list[str]) -> DictConfig:
    files = [a for a in argv if a.endswith((".yaml", ".yml"))]
    dotlist = [a for a in argv if a not in files]
    if not files:
        raise SystemExit(__doc__)
    return OmegaConf.merge(*[OmegaConf.load(f) for f in files], OmegaConf.from_dotlist(dotlist))


def check_environment(cfg: DictConfig) -> None:
    """Stop with a readable message when a data root the config reads from the environment is missing."""
    problems = []
    for name in sorted(set(re.findall(r"\$\{oc\.env:([A-Za-z0-9_]+)\}", OmegaConf.to_yaml(cfg)))):
        value = os.environ.get(name)
        if value is None:
            problems.append(f"{name} is not set")
        elif not os.path.isdir(value):
            problems.append(f"{name}={value} is not a directory")
    if problems:
        raise SystemExit("; ".join(problems) + ".\nCopy env.example.sh to env.sh, edit the paths, then `source env.sh`.")


def load_trained_weights(model: L.LightningModule, path: str) -> None:
    """Restore a finetuned model for `mode: validate`.

    Non-strict on purpose: the tokenizer is first rebuilt from `model.checkpoint_path`, then
    every tensor of the finetuned checkpoint is laid over it. The task head must be there.
    """
    state_dict = torch.load(path, map_location="cpu", weights_only=False)["state_dict"]
    prefix = type(model).TRAINED_WEIGHTS_PREFIX
    if not any(k.startswith(prefix) for k in state_dict):
        raise ValueError(f"{path} has no '{prefix}*' weights: not a finetuned checkpoint of this task")
    _, unexpected = model.load_state_dict(state_dict, strict=False)
    if unexpected:
        log.warning(f"{len(unexpected)} unexpected keys ignored, e.g. {unexpected[:3]}")


def main(argv: list[str] | None = None) -> dict:
    cfg = load_config(sys.argv[1:] if argv is None else argv)
    check_environment(cfg)
    out = Path(cfg.output_dir)
    if cfg.mode == "train" and (out / "DONE").exists():
        log.info(f"{cfg.name}: already finished ({out}), nothing to do")
        return {}

    L.seed_everything(cfg.seed, workers=True)
    if cfg.get("float32_matmul_precision"):
        torch.set_float32_matmul_precision(cfg.float32_matmul_precision)

    datamodule = instantiate(cfg.data)
    model = instantiate(cfg.model)

    out.mkdir(parents=True, exist_ok=True)
    OmegaConf.save(cfg, out / f"config_{cfg.mode}.yaml", resolve=True)
    loggers = [CSVLogger(save_dir=out, name="csv", version=cfg.get("eval_name") or cfg.mode)]
    if cfg.get("wandb_project"):
        loggers.append(WandbLogger(project=cfg.wandb_project, name=cfg.name, save_dir=out,
                                   config=OmegaConf.to_container(cfg, resolve=True)))
    callbacks = [ModelCheckpoint(dirpath=out / "checkpoints", **cfg.checkpoint)]
    callbacks += [instantiate(c) for c in cfg.get("callbacks", {}).values()]
    trainer = L.Trainer(default_root_dir=out, callbacks=callbacks, logger=loggers, **cfg.trainer)

    if cfg.mode == "train":
        last = out / "checkpoints" / "last.ckpt"
        resume = cfg.get("ckpt_path") or (str(last) if last.exists() else None)
        if resume:
            log.info(f"Resuming from {resume}")
        # weights_only=False: our checkpoints store functools.partial hyperparameters.
        trainer.fit(model, datamodule=datamodule, ckpt_path=resume, weights_only=False)
        if trainer.is_global_zero and not trainer.interrupted:
            (out / "DONE").write_text(f"epoch {trainer.current_epoch}\n")
    elif cfg.mode == "validate":
        load_trained_weights(model, cfg.ckpt_path)
        trainer.validate(model, datamodule=datamodule)
    else:
        raise ValueError(f"mode must be train or validate, got {cfg.mode}")
    return {k: float(v) for k, v in trainer.callback_metrics.items()}


if __name__ == "__main__":
    for key, value in main().items():
        print(f"{key}: {value:.4f}")
