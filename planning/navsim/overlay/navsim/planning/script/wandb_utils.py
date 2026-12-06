"""wandb logging for navsim planning runs, on the main repo's `run` contract.

The tokenizer stages log through configs/logger/wandb.yaml, where project, group,
job_type, name and tags are all derived from the `run` block rather than typed per
experiment. Planning runs go through navsim's own Hydra tree and its own Trainer, so they
would otherwise land in TensorBoard only -- invisible to the same filters and tables.
This module gives them the identical derivation: one project, `group = run.study`,
`job_type = run.stage`, `key=value` tags, and the whole resolved config (agent recipe
included) in the wandb config, so a sweep is read back by pivoting on `run.*`.
"""
import logging
import os
from pathlib import Path
from typing import Any, Dict, Optional

from omegaconf import DictConfig, OmegaConf

logger = logging.getLogger(__name__)

# Fields that become `key=value` tags. Deliberately a short list: tags are for filtering
# by hand in the UI, while automated tables read config.run.
_TAG_FIELDS = (
    "dataset", "split", "stage", "task", "model", "study", "variant", "role",
    "tokenizer_mode", "pretrain_dataset", "pretrain_variant",
)


def _slug(*parts: Any) -> str:
    return "_".join(str(p).replace("/", "-") for p in parts if p not in (None, "", "null", []))


def run_name(run: DictConfig) -> str:
    """`<variant>_<stage>_<task>_<dataset>[_pt-<pretrain_dataset>]` -- the repo's shape."""
    name = _slug(
        run.get("variant"), run.get("stage"), run.get("task"), run.get("dataset")
    )
    pt = run.get("pretrain_dataset")
    return f"{name}_pt-{pt}" if pt not in (None, "", "none") else name


def discover_pretrain_lineage(cfg: DictConfig) -> None:
    """Fill run.pretrain_* from the tokenizer checkpoint's Hydra sidecar, in place.

    A checkpoint always sits at <run dir>/checkpoints/<file>.ckpt next to <run dir>/.hydra,
    so the run that produced it describes itself and the lineage is never retyped (the
    same discovery scripts/lib/ckpt.sh and the `parent:` resolver do for the other stages).
    Silently leaves the fields alone when there is no checkpoint or no sidecar: a scratch
    or img_encoder arm genuinely has no pretraining, and that is what null means.
    """
    ckpt = OmegaConf.select(cfg, "agent.config.tokenizer_checkpoint", default=None)
    if not ckpt:
        return
    sidecar = Path(ckpt).resolve().parent.parent / ".hydra" / "config.yaml"
    if not sidecar.is_file():
        logger.warning("no .hydra sidecar next to %s; run.pretrain_* stay null", ckpt)
        return
    try:
        parent = OmegaConf.load(sidecar)
    except Exception as exc:  # a malformed sidecar must not take the run down
        logger.warning("could not read %s (%r)", sidecar, exc)
        return
    for field, path in (
        ("pretrain_dataset", "run.dataset_key"),
        ("pretrain_variant", "run.variant"),
        ("pretrain_study", "run.study"),
    ):
        value = OmegaConf.select(parent, path, default=None)
        if value is None and field == "pretrain_dataset":
            # Runs predating the `run` block (logs/train/runs/*) carry no run.dataset_key;
            # the py123d scene filter is where they name their dataset.
            value = OmegaConf.select(
                parent, "data.train_dataset_config.scene_filter.datasets", default=None
            )
        if value is None and field == "pretrain_variant":
            # Same vintage: the old run_name is the only variant label they have.
            value = OmegaConf.select(parent, "run_name", default=None)
        if OmegaConf.is_config(value):
            value = OmegaConf.to_container(value, resolve=False)
        if isinstance(value, (list, tuple)):
            value = "+".join(sorted(str(v) for v in value))
        if value is not None:
            OmegaConf.update(cfg, f"run.{field}", value, force_add=True)


def _previous_run_id(ckpt_path: Optional[str]) -> Optional[str]:
    """The wandb run id of the job that wrote `ckpt_path`, or None.

    Checkpoints sit at <run dir>/lightning_logs/version_*/checkpoints/<file>; that job's wandb
    files are in <run dir>/wandb, where `latest-run` links to run-<stamp>-<id>.
    """
    if not ckpt_path:
        return None
    try:
        latest = Path(ckpt_path).resolve().parents[3] / "wandb" / "latest-run"
        target = os.readlink(latest) if latest.is_symlink() else None
    except (OSError, IndexError):
        return None
    return target.rsplit("-", 1)[-1] if target else None


def build_wandb_logger(cfg: DictConfig, save_dir: str) -> Optional[Any]:
    """A WandbLogger configured from cfg.run, or None when wandb is unavailable/off.

    Never raises: a planning run that cannot reach wandb should still train (and say so),
    exactly as it did before this module existed.
    """
    run = cfg.get("run")
    if run is None or not run.get("enabled", True):
        return None
    try:
        from pytorch_lightning.loggers import WandbLogger
    except ImportError:
        logger.warning("pytorch_lightning WandbLogger unavailable; not logging to wandb")
        return None

    tags = [f"{f}={run[f]}" for f in _TAG_FIELDS if run.get(f) not in (None, "", [])]
    name = run_name(run)
    # A resumed training job (run_training_full.py picks up the newest checkpoint of the same
    # experiment) continues the wandb run that checkpoint came from, instead of opening a
    # second run with the same name: otherwise one arm is two rows, each holding half the
    # curve, and the summary max of neither is the arm's best.
    resume_id = _previous_run_id(cfg.get("train_ckpt_path"))
    try:
        wandb_logger = WandbLogger(
            name=name,
            save_dir=save_dir,
            project=run.get("project", "lord"),
            group=run.get("study"),
            job_type=run.get("stage"),
            tags=tags,
            notes=run.get("notes"),
            **({"id": resume_id, "resume": "allow"} if resume_id else {}),
        )
        if resume_id:
            logger.info("wandb: resuming run %s (from %s)", resume_id, cfg.get("train_ckpt_path"))
    except Exception as exc:
        logger.warning("could not start wandb (%r); continuing without it", exc)
        return None
    logger.info("wandb: project=%s group=%s name=%s", run.get("project"), run.get("study"), name)
    return wandb_logger


# What `run.summary[metric]` should hold, mirroring src/callbacks/wandb_summary.py. Without
# this the summary keeps the LAST value, so tables/extract.py -- which reads the summary --
# would rank arms by their final epoch rather than their best one, and a late-training
# wobble in one arm would read as that arm being worse.
SUMMARY_METRICS = {
    "val/score_epoch": "max",
    "val/score*": "max",
    "val/loss": "min",
    "train/loss": "min",
}


def define_summary_metrics(wandb_logger: Any) -> None:
    """Pin the summary reduction for the metrics a table is built from.

    Called after the run exists (accessing .experiment is what creates it), and tolerant of
    failure: a missing summary definition degrades tables, it should not end a 16 h run.
    """
    if wandb_logger is None:
        return
    try:
        for pattern, mode in SUMMARY_METRICS.items():
            wandb_logger.experiment.define_metric(pattern, summary=mode)
        logger.info("wandb summaries: %s", ", ".join(f"{k}={v}" for k, v in SUMMARY_METRICS.items()))
    except Exception as exc:
        logger.warning("could not define wandb summary metrics (%r)", exc)


def log_hyperparameters(wandb_logger: Any, cfg: DictConfig) -> None:
    """Put the resolved config into the wandb config, `run` block first.

    resolve=True matters: run.tokenizer_mode and friends interpolate into the agent
    config, and an unresolved `${...}` string in the wandb config is not filterable.
    """
    if wandb_logger is None:
        return
    try:
        resolved: Dict[str, Any] = OmegaConf.to_container(cfg, resolve=True)
    except Exception as exc:
        logger.warning("could not resolve config for logging (%r); logging it raw", exc)
        resolved = OmegaConf.to_container(cfg, resolve=False)
    hparams = {
        "run": resolved.get("run"),
        "run_name": run_name(cfg.run),
        "agent": resolved.get("agent"),
        "trainer": resolved.get("trainer"),
        "dataloader": resolved.get("dataloader"),
        "experiment_name": resolved.get("experiment_name"),
        "seed": resolved.get("seed"),
        "output_dir": resolved.get("output_dir"),
        "slurm_job_id": os.environ.get("SLURM_JOB_ID"),
    }
    wandb_logger.log_hyperparams(hparams)
