"""
backbone.py

Frozen ImageNet-pretrained CNN feature extractor (WideResNet-50-2 by default,
ResNet-18 as a lighter alternative). Returns intermediate feature maps from
the requested ResNet stages; no weights are ever trained in this project.
"""

from __future__ import annotations

from typing import Sequence

import torch
from torch import nn
from torchvision import models

_STAGES = ("layer1", "layer2", "layer3", "layer4")

_BACKBONES = {
    "wide_resnet50_2": (models.wide_resnet50_2, "Wide_ResNet50_2_Weights"),
    "resnet18": (models.resnet18, "ResNet18_Weights"),
    "resnet50": (models.resnet50, "ResNet50_Weights"),
}

# Channels per stage, used to size downstream modules without a dry run.
STAGE_CHANNELS = {
    "wide_resnet50_2": {"layer1": 256, "layer2": 512, "layer3": 1024, "layer4": 2048},
    "resnet50": {"layer1": 256, "layer2": 512, "layer3": 1024, "layer4": 2048},
    "resnet18": {"layer1": 64, "layer2": 128, "layer3": 256, "layer4": 512},
}


class FeatureExtractor(nn.Module):
    """Runs a ResNet up to the deepest requested stage and returns those stages' maps."""

    def __init__(
        self,
        backbone: str = "wide_resnet50_2",
        layers: Sequence[str] = ("layer2", "layer3"),
        pretrained: bool = True,
    ):
        super().__init__()
        if backbone not in _BACKBONES:
            raise ValueError(f"Unknown backbone {backbone!r}; choose from {sorted(_BACKBONES)}")
        bad = [layer for layer in layers if layer not in _STAGES]
        if bad:
            raise ValueError(f"Unknown layers {bad}; choose from {_STAGES}")
        ctor, weights_name = _BACKBONES[backbone]
        weights = getattr(models, weights_name).IMAGENET1K_V1 if pretrained else None
        net = ctor(weights=weights)

        self.backbone_name = backbone
        self.layers = list(layers)
        last = max(_STAGES.index(layer) for layer in layers)
        self.stem = nn.Sequential(net.conv1, net.bn1, net.relu, net.maxpool)
        self.stages = nn.ModuleDict({s: getattr(net, s) for s in _STAGES[: last + 1]})
        self.eval()
        for p in self.parameters():
            p.requires_grad_(False)

    @property
    def channels(self) -> list[int]:
        return [STAGE_CHANNELS[self.backbone_name][layer] for layer in self.layers]

    def train(self, mode: bool = True) -> "FeatureExtractor":
        # Always stay in eval mode: BatchNorm statistics must remain the ImageNet ones.
        return super().train(False)

    @torch.no_grad()
    def forward(self, x: torch.Tensor) -> dict[str, torch.Tensor]:
        out = {}
        x = self.stem(x)
        for name, stage in self.stages.items():
            x = stage(x)
            if name in self.layers:
                out[name] = x
        return out
