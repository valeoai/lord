# Copyright (C) 2020 NVIDIA Corporation. All rights reserved.
# Licensed under the NVIDIA Source Code License for Lift, Splat, Shoot: see licenses/NVIDIA-LSS.txt.
# Non-commercial use only (research or evaluation), Section 3.3 of that licence.
#
# Up and BevEncode are taken from src/models.py of https://github.com/nv-tlabs/lift-splat-shoot (commit 830230a,
# authors Jonah Philion and Sanja Fidler), as carried by valeoai/LaRa. Changes: argument and variable names.
# This is the only file of lord/ that is not under the Apache-2.0 licence of the repository.
"""BEV encoder of Lift, Splat, Shoot, used as the segmentation head (lord.models.segment)."""
import torch
import torch.nn as nn
from torchvision.models.resnet import resnet18


class Up(nn.Module):
    """Bilinear upsampling of ``x1``, concatenation with the skip ``x2``, two 3x3 conv blocks."""
    def __init__(self, in_channels, out_channels, scale_factor=2):
        super().__init__()

        self.up = nn.Upsample(
            scale_factor=scale_factor,
            mode='bilinear',
            align_corners=True
        )

        self.conv = nn.Sequential(
            nn.Conv2d(in_channels, out_channels, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True),
            nn.Conv2d(out_channels, out_channels, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True),
        )

    def forward(self, x1, x2):
        x1 = self.up(x1)
        x1 = torch.cat([x2, x1], dim=1)
        return self.conv(x1)


class BevEncode(nn.Module):
    """ResNet-18 trunk with one skip connection over BEV features: the segmentation head."""
    def __init__(self, num_in_channels, num_out_channels):
        super().__init__()

        trunk = resnet18(pretrained=False, zero_init_residual=True)
        self.conv1 = nn.Conv2d(num_in_channels, 64, kernel_size=7, stride=2, padding=3,
                               bias=False)
        self.bn1 = trunk.bn1
        self.relu = trunk.relu

        self.layer1 = trunk.layer1
        self.layer2 = trunk.layer2
        self.layer3 = trunk.layer3

        self.up1 = Up(64 + 256, 256, scale_factor=4)
        self.up2 = nn.Sequential(
            nn.Upsample(scale_factor=2, mode='bilinear', align_corners=True),
            nn.Conv2d(256, 128, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(128),
            nn.ReLU(inplace=True),
            nn.Conv2d(128, num_out_channels, kernel_size=1, padding=0),
        )

    def forward(self, x):
        x = self.conv1(x)
        x = self.bn1(x)
        x = self.relu(x)

        xdown1 = self.layer1(x)
        xdown2 = self.layer2(xdown1)
        xdown3 = self.layer3(xdown2)

        xup1 = self.up1(xdown3, xdown1)
        return self.up2(xup1)
