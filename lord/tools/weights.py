"""Released weights: download them where the commands of the README expect them, or prepare a checkpoint for release.

    python -m lord.tools.weights download seg/lord_s
    python -m lord.tools.weights download det/lord_s
    python -m lord.tools.weights download planning/drivor_lord_s

``download`` fetches the weights of one result of the paper from the Hugging Face Hub and writes them as the outputs of
that result's trainings, ``$LORD_RUNS/<name>/checkpoints/last.ckpt``, marked as finished. The evaluation commands and
the ``reproduce`` scripts then work as if the model had been trained here: the trainings are skipped. A result needs two
files, its pretrained tokenizer and its finetuned model.

For the planners (``planning/drivor_lord_s``, ``planning/gtrs_lord_b``) the planner is written where
``planning/navsim/rows/<row>.sh eval`` looks for it; pass the printed path to the nav123d and AlpaSim scripts.

    python -m lord.tools.weights export runs/seg_lord_s_finetune/checkpoints/last.ckpt release/seg_lord_s_finetune.ckpt

``export`` keeps the weights and the settings needed to rebuild the model, and drops the optimizer and the training
state: the file is about a third of the training checkpoint. Name the output after the run (``<name>.ckpt``, or
``<row>.ckpt`` for a planner): that is the name ``download`` asks the Hub for.
"""
import argparse
import os
import shutil
import sys
from pathlib import Path

HUB_REPO = "nsereyjol/lord"
ROOT = Path(__file__).resolve().parents[2]
PLANNERS = {"drivor_lord_s": "planning/lord_s", "gtrs_lord_b": "planning/lord_b"}  # planner -> its pretrained tokenizer
# Everything a model needs to be rebuilt and loaded; the rest of a Lightning checkpoint is training state.
KEEP = ("state_dict", "hyper_parameters", "pytorch-lightning_version", "epoch", "global_step", "hparams_name")


def export(source, target):
    import torch

    checkpoint = torch.load(source, map_location="cpu", weights_only=False)
    slim = {k: checkpoint[k] for k in KEEP if k in checkpoint}
    Path(target).parent.mkdir(parents=True, exist_ok=True)
    torch.save(slim, target)
    size = lambda p: os.path.getsize(p) / 1e6  # noqa: E731
    print(f"{source} ({size(source):.0f} MB) -> {target} ({size(target):.0f} MB), {len(slim['state_dict'])} tensors")


def run_name(config):
    """The ``name`` field of a row config: the folder of its run under $LORD_RUNS."""
    from omegaconf import OmegaConf

    return OmegaConf.load(config).name


def files_of(result):
    """``[(file on the Hub, where to write it, whether it is the output of a training of lord.train)]`` for one result."""
    runs = Path(os.environ.get("LORD_RUNS", ROOT / "runs"))
    in_runs = lambda name: runs / name / "checkpoints" / "last.ckpt"  # noqa: E731
    name = result.rstrip("/").split("/")[-1]
    if result.startswith("planning/") and name in PLANNERS:
        tokenizer = run_name(ROOT / "configs" / PLANNERS[name] / "pretrain.yaml")
        planner = runs / "planning" / "ke" / name / "released" / "lightning_logs" / "version_0" / "checkpoints" / "last.ckpt"
        return [(f"{tokenizer}.ckpt", in_runs(tokenizer), True), (f"{name}.ckpt", planner, False)]
    folder = ROOT / "configs" / result
    if not folder.is_dir():
        sys.exit(f"there is no result {result}: give a folder of configs/ (seg/lord_s, det/lord_b, ...) or planning/<{' | '.join(PLANNERS)}>")
    files = []
    if (folder / "finetune.yaml").exists():
        from omegaconf import OmegaConf

        finetune = OmegaConf.load(folder / "finetune.yaml")
        # The tokenizer the finetune starts from: ${runs_dir}/<pretraining name>/checkpoints/last.ckpt, or a single
        # file ${runs_dir}/<file>.ckpt for the result without pretraining.
        start = Path(OmegaConf.to_container(finetune, resolve=False)["model"]["checkpoint_path"].split("}/", 1)[1])
        if start.name == "last.ckpt":
            files.append((f"{start.parts[0]}.ckpt", in_runs(start.parts[0]), True))
        else:
            files.append((start.name, runs / start, False))
        files.append((f"{finetune.name}.ckpt", in_runs(finetune.name), True))
    elif (folder / "pretrain.yaml").exists():
        pretraining = run_name(folder / "pretrain.yaml")
        files.append((f"{pretraining}.ckpt", in_runs(pretraining), True))
    return files


def download(result, repo, source_dir=None):
    for filename, target, is_run in files_of(result):
        if target.exists():
            print(f"already there: {target}")
            continue
        if source_dir:  # weights already on disk, for example exported here
            source = Path(source_dir) / filename
            if not source.exists():
                sys.exit(f"{source} does not exist")
        else:
            from huggingface_hub import hf_hub_download
            from huggingface_hub.utils import EntryNotFoundError, RepositoryNotFoundError

            try:
                source = hf_hub_download(repo, filename)
            except EntryNotFoundError:
                sys.exit(f"{filename} is not in https://huggingface.co/{repo}: the weights of {result} are not released")
            except RepositoryNotFoundError:
                sys.exit(f"https://huggingface.co/{repo} cannot be read: check the name and, if it is private, run `hf auth login`")
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(source, target)
        if is_run:  # mark the run as finished: its training is skipped
            (target.parents[1] / "DONE").write_text("released weights\n")
        print(f"{filename} -> {target}")


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    sub = parser.add_subparsers(dest="command", required=True)
    p = sub.add_parser("download", help="fetch the released weights of one result")
    p.add_argument("result", help="seg/lord_s, seg/lord_b, seg/lord_l, planning/drivor_lord_s, ...")
    p.add_argument("--repo", default=HUB_REPO, help="Hugging Face repository of the weights")
    p.add_argument("--from", dest="source_dir", default=None, help="take the files from this folder instead of the Hub")
    p = sub.add_parser("export", help="reduce a training checkpoint to the weights, for release")
    p.add_argument("checkpoint")
    p.add_argument("output")
    args = parser.parse_args(argv)
    if args.command == "export":
        export(args.checkpoint, args.output)
    else:
        download(args.result, args.repo, args.source_dir)


if __name__ == "__main__":
    main()
