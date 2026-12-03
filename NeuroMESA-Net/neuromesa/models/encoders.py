
from __future__ import annotations

from pathlib import Path

import torch
import torch.nn as nn


class BasicBlock3D(nn.Module):
    expansion = 1

    def __init__(self, in_ch: int, out_ch: int, stride: int = 1):
        super().__init__()
        self.conv1 = nn.Conv3d(in_ch, out_ch, 3, stride, 1, bias=False)
        self.bn1 = nn.BatchNorm3d(out_ch)
        self.conv2 = nn.Conv3d(out_ch, out_ch, 3, 1, 1, bias=False)
        self.bn2 = nn.BatchNorm3d(out_ch)
        self.relu = nn.ReLU(inplace=True)
        self.downsample = None
        if stride != 1 or in_ch != out_ch:
            self.downsample = nn.Sequential(nn.Conv3d(in_ch, out_ch, 1, stride, bias=False), nn.BatchNorm3d(out_ch))

    def forward(self, x):
        idt = x if self.downsample is None else self.downsample(x)
        out = self.relu(self.bn1(self.conv1(x)))
        out = self.bn2(self.conv2(out))
        return self.relu(out + idt)


class ResNet18Encoder3D(nn.Module):
    """3D ResNet-18 (four residual stages, 64-128-256-512 channels).

    Returns the last convolutional feature map F in R^{C x D' x H' x W'}; with a
    128^3 input the map is 512 x 4 x 4 x 4. Optionally initialised from MedicalNet.
    """
    out_channels = 512

    def __init__(self, in_channels: int = 1, pretrained_path: str | None = None):
        super().__init__()
        self.stem = nn.Sequential(
            nn.Conv3d(in_channels, 64, 7, 2, 3, bias=False), nn.BatchNorm3d(64), nn.ReLU(inplace=True),
            nn.MaxPool3d(3, 2, 1))
        cfg = [(64, 1), (128, 2), (256, 2), (512, 2)]
        layers, ch = [], 64
        for out_ch, stride in cfg:
            layers.append(nn.Sequential(BasicBlock3D(ch, out_ch, stride), BasicBlock3D(out_ch, out_ch)))
            ch = out_ch
        self.layer1, self.layer2, self.layer3, self.layer4 = layers
        if pretrained_path:
            self.load_medicalnet(pretrained_path)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.stem(x)
        return self.layer4(self.layer3(self.layer2(self.layer1(x))))

    def load_medicalnet(self, path: str) -> None:
        """Load MedicalNet resnet_18 weights (keys conv1/bn1/layerN...) where shapes match."""
        if not Path(path).exists():
            raise FileNotFoundError(path)
        state = torch.load(path, map_location="cpu")
        state = state.get("state_dict", state)
        rename = {"conv1.": "stem.0.", "bn1.": "stem.1."}
        own = self.state_dict()
        loaded = 0
        for k, v in state.items():
            k = k.replace("module.", "")
            for a, b in rename.items():
                if k.startswith(a):
                    k = b + k[len(a):]
            k = k.replace(".downsample.0.", ".downsample.0.").replace(".downsample.1.", ".downsample.1.")
            if k in own and own[k].shape == v.shape:
                own[k] = v
                loaded += 1
        self.load_state_dict(own)
        self.loaded_pretrained_tensors = loaded


class TabularEncoder(nn.Module):
    """Two-layer MLP (hidden 256, output 512) with GELU and dropout."""

    def __init__(self, in_features: int, hidden=(256, 512), dropout: float = 0.3):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(max(in_features, 1), hidden[0]), nn.GELU(), nn.Dropout(dropout),
            nn.Linear(hidden[0], hidden[1]), nn.GELU(), nn.Dropout(dropout))
        self.out_features = hidden[1]

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)
