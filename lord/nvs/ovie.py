"""OVIE (kyutai-labs/ovie) monocular novel-view synthesis, used for the vertical camera move.

OVIE is a feed-forward U-Net with a ViT bottleneck: one square RGB image plus a 7-d pose token
``[t(3), quat(4)]`` in, the image seen from that pose out, in one forward pass (no
diffusion steps). The quaternion is OVIE's own ``mat_to_quat`` (xyzw, scalar last). Things
that matter when feeding it driving cameras:

- **Square input only** (512 for ``kyutai/ovie-512``).
- **No intrinsics in the token.** The target is always rendered with the *source* focal
  length: only a change of pose can be expressed.
- **Pose convention.** The token is the *target camera's pose in the source camera frame*
  (``T_src<-tgt``), OpenCV axes (x right, y down, z forward).
- **Scale.** OVIE was trained on approximately metric point maps, so translations are
  nominally in metres.
- **Motion range.** OVIE's training caps rotation at 25 degrees and translation at the scene
  spread; anything well beyond that is extrapolation.

The repo is not a package (``from models.models import ...``), so it is imported from
``external/ovie`` (override with ``$OVIE_ROOT``). Its ``models/rmsnorm.py`` imports
fairscale at module level for a block OVIE never instantiates; a stub keeps fairscale out
of our environment.
"""

from __future__ import annotations

import importlib.abc
import importlib.machinery
import importlib.util
import os
import sys
import types

import torch

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
OVIE_ROOT = os.environ.get("OVIE_ROOT", os.path.join(PROJECT_ROOT, "external", "ovie"))

# Pinned Hub revisions: a release tag where there is one, else the commit the paper's runs used.
OVIE_REVISIONS = {"kyutai/ovie": "v1.0", "kyutai/ovie-512": "d4a20a7c2bc6ab53fbd3175a1478e19c83ba359c"}


_OVIE_IMPORTS = None
_OVIE_TOP_LEVEL = ("models", "utils")


def _import_ovie():
    """``(OVIEModel, mat_to_quat)``, imported once.

    OVIE imports itself as the top-level packages ``models`` and ``utils``, names another
    installed package may also resolve. So the import runs behind a finder that sends those
    names to the checkout, with any module already imported under them moved aside and put
    back afterwards (see the ``finally`` below for when OVIE's stay registered).
    """
    global _OVIE_IMPORTS
    if _OVIE_IMPORTS is None:
        _OVIE_IMPORTS = _import_ovie_isolated()
    return _OVIE_IMPORTS


def _import_ovie_isolated():
    if not os.path.isdir(os.path.join(OVIE_ROOT, "models")):
        raise FileNotFoundError(
            f"no OVIE checkout at {OVIE_ROOT}; "
            "git clone https://github.com/kyutai-labs/ovie external/ovie (or set $OVIE_ROOT)"
        )
    if "fairscale" not in sys.modules and importlib.util.find_spec("fairscale") is None:
        stub = types.ModuleType("fairscale")
        for name in ("fairscale.nn", "fairscale.nn.model_parallel"):
            sys.modules[name] = types.ModuleType(name)
        init = types.ModuleType("fairscale.nn.model_parallel.initialize")
        init.get_model_parallel_world_size = lambda: 1
        layers = types.ModuleType("fairscale.nn.model_parallel.layers")
        for cls in ("ColumnParallelLinear", "RowParallelLinear", "ParallelEmbedding"):
            setattr(layers, cls, None)
        sys.modules.update({
            "fairscale": stub,
            "fairscale.nn.model_parallel.initialize": init,
            "fairscale.nn.model_parallel.layers": layers,
        })

    ours = lambda name: name.split(".")[0] in _OVIE_TOP_LEVEL

    class OvieFinder(importlib.abc.MetaPathFinder):
        """Resolves OVIE's top-level names inside the checkout, ahead of every other finder:
        sys.path order is not enough against the meta-path finder of an editable install."""

        def find_spec(self, name, path, target=None):
            if not ours(name):
                return None
            return importlib.machinery.PathFinder.find_spec(name, path or [OVIE_ROOT])

    shadowed = {k: sys.modules.pop(k) for k in [k for k in sys.modules if ours(k)]}
    finder = OvieFinder()
    sys.meta_path.insert(0, finder)
    try:
        from models.models import OVIEModel
        from utils.rotation import mat_to_quat
    finally:
        sys.meta_path.remove(finder)
        # Leave OVIE's modules registered when they displaced nothing: torch.compile (Dynamo)
        # re-imports a traced function's module by name, and fails on an unregistered one.
        # Only if the process already held other ``models`` / ``utils`` modules are those put
        # back (and compiling OVIE is then unavailable).
        if shadowed:
            for k in [k for k in sys.modules if ours(k)]:
                del sys.modules[k]
            sys.modules.update(shadowed)
    return OVIEModel, mat_to_quat


def load_ovie(repo_id: str = "kyutai/ovie", revision: str | None = None, device="cuda"):
    """Loads the revision pinned in ``OVIE_REVISIONS``. Only ``kyutai/ovie`` carries a release tag (asking another
    repository for ``v1.0`` fails as a confusing missing-``image_size`` error, not a 404), so the others are pinned by commit."""
    OVIEModel, _ = _import_ovie()
    revision = revision or OVIE_REVISIONS.get(repo_id, "main")
    model = OVIEModel.from_pretrained(repo_id, revision=revision).to(device)
    return model.eval()


def pose_token(T_src_tgt: torch.Tensor) -> torch.Tensor:
    """(B, 4, 4) target-camera pose in the source camera frame -> (B, 7) OVIE token."""
    _, mat_to_quat = _import_ovie()
    T = T_src_tgt.float()
    return torch.cat([T[:, :3, 3], mat_to_quat(T[:, :3, :3])], dim=-1)


@torch.no_grad()
def synthesize(model, src: torch.Tensor, T_src_tgt: torch.Tensor):
    """(B, 3, S, S) in [0, 1] -> (B, 3, S, S) in [0, 1] seen from ``T_src_tgt``."""
    return model(x=src, cam_params=pose_token(T_src_tgt)).clamp(0, 1)
