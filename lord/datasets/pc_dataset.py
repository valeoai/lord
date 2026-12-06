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

import numpy as np
import lord.utils.transforms as tr
from torch.utils.data import Dataset


class PCDataset(Dataset):
    """Base of the datasets: the split, and the 3D box ``fov_xyz`` the scene is cropped to.

    Args:
        phase: "train", "val" or "test"; random transformations are drawn at "train" only.
        voxel_size: side (metres) of the voxels the point cloud is subsampled to.
        fov_xyz: ((x_min, y_min, z_min), (x_max, y_max, z_max)) in metres, ego frame.
    """

    def __init__(
        self,
        phase="train",
        voxel_size=0.1,
        fov_xyz=(
            (-1.0, -1.0, -1.0),
            (1.0, 1.0, 1.0),
        ),
    ):
        super().__init__()

        # Dataset split
        self.phase = phase
        assert self.phase in ["train", "val", "test"]

        # Downsample input point cloud by small voxelization
        self.downsample = tr.Voxelize(
            dims=(0, 1, 2),
            voxel_size=voxel_size,
            random=(self.phase == "train"),
        )

        # Field of view (Crop validates it)
        self.fov_xyz = np.concatenate([np.array(f)[None] for f in fov_xyz], axis=0)
        self.crop_to_fov = tr.Crop(dims=(0, 1, 2), fov=fov_xyz)
