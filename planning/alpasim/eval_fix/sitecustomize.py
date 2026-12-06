"""Score with AlpaSim's lateral-corridor-exit fix on a checkout that predates it.

run_local.py puts this directory first on the runtime's PYTHONPATH. Python imports sitecustomize at start-up in
every runtime process (also the spawned rollout and evaluation workers), and the finder below serves
``eval.scorers.ground_truth`` from ground_truth_1b024f0.py: upstream's file at NVlabs/alpasim e2e_challenge
1b024f0 ("Bugfix: Lateral Corridor Exit", #215), verbatim. That commit changes only this module (the end
direction of the recorded path needs >= 1 m of motion, so a recording that stops at its end no longer reads as a
lateral exit). On a checkout at or after 1b024f0 the module served is identical to the checkout's own.
"""

import importlib.abc
import importlib.util
import os
import sys

_MODULE = "eval.scorers.ground_truth"
_FIXED = os.path.join(os.path.dirname(os.path.abspath(__file__)), "ground_truth_1b024f0.py")


class _FixedGroundTruth(importlib.abc.MetaPathFinder):
    def find_spec(self, fullname, path=None, target=None):
        if fullname != _MODULE:
            return None
        return importlib.util.spec_from_file_location(fullname, _FIXED)


if not any(isinstance(f, _FixedGroundTruth) for f in sys.meta_path):
    sys.meta_path.insert(0, _FixedGroundTruth())
