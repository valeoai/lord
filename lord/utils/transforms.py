# Copyright 2024 - Valeo Comfort and Driving Assistance - valeo.ai
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#      http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""Point cloud transformations. A cloud is an (N, C) array whose first columns are x, y, z."""

import torch
import numpy as np


class LimitNumPoints:
    """Keep the ``max_point`` points nearest to a centre: a random point of the cloud
    (``random``, training) or the origin (deterministic, evaluation)."""

    def __init__(self, dims=(0, 1, 2), max_point=30000, random=False):
        self.dims = dims
        self.max_points = max_point
        self.random = random
        assert max_point > 0

    def __call__(self, pc):
        """Returns the kept points and their indices in the input."""
        if pc.shape[0] > self.max_points:
            if self.random:
                center = torch.randint(pc.shape[0], (1,))[0]
                center = pc[center : center + 1, self.dims]
            else:
                center = np.zeros((1, len(self.dims)))
            idx = np.argsort(np.square(pc[:, self.dims] - center).sum(axis=1))[
                : self.max_points
            ]
            pc = pc[idx]
        else:
            idx = np.arange(pc.shape[0])
        return pc, idx


class Crop:
    """Keep the points strictly inside the box ``fov`` = (min corner, max corner)."""

    def __init__(self, dims=(0, 1, 2), fov=((-5, -5, -5), (5, 5, 5)), eps=1e-4):
        self.dims = dims
        self.fov = fov
        self.eps = eps
        assert len(fov[0]) == len(fov[1]), "Min and Max FOV must have the same length."
        for i, (min, max) in enumerate(zip(*fov)):
            assert (
                min < max
            ), f"Field of view: min ({min}) < max ({max}) is expected on dimension {i}."

    def __call__(self, pc):
        """Returns the kept points and the (N,) bool mask over the input."""
        where = None
        for i, d in enumerate(self.dims):
            temp = (pc[:, i] > self.fov[0][i] + self.eps) & (
                pc[:, i] < self.fov[1][i] - self.eps
            )
            where = temp if where is None else where & temp
        return pc[where], where


class Voxelize:
    """Keep one point per voxel of side ``voxel_size``: a random one of the voxel (``random``,
    training) or the first in input order."""

    def __init__(self, dims=(0, 1, 2), voxel_size=0.1, random=False):
        self.dims = dims
        self.voxel_size = voxel_size
        self.random = random
        assert voxel_size >= 0

    def __call__(self, pc):
        if self.voxel_size <= 0:
            return pc

        if self.random:
            permute = torch.randperm(pc.shape[0])
            pc = pc[permute]

        # Shift to positive coordinates
        pc_shift = pc[:, self.dims] - pc[:, self.dims].min(0, keepdims=True)

        # Quantize to voxel grid
        voxel_coords = (pc_shift / self.voxel_size).astype(np.int64)

        # Flatten the voxel coordinates to one integer key, so np.unique sorts a single column.
        # The radix is the cloud's own extent: a fixed one would make distant voxels collide,
        # and colliding voxels are dropped as duplicates.
        extent = voxel_coords.max(axis=0) + 1
        assert np.prod(extent, dtype=float) < 2 ** 62, (
            f"voxel grid {tuple(extent)} at voxel_size={self.voxel_size} overflows an int64 "
            "key; raise voxel_size or crop the cloud first")
        voxel_hash = voxel_coords[:, 0]
        for d in range(1, voxel_coords.shape[1]):
            voxel_hash = voxel_hash * extent[d] + voxel_coords[:, d]

        # First occurrence of each voxel
        _, ind = np.unique(voxel_hash, return_index=True)

        return pc[ind, :]
