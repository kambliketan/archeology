"""Model factory for a simple ResNet classifier."""
from __future__ import annotations

from typing import Optional

import torch.nn as nn
from torchvision import models


def build_resnet_classifier(
    num_classes: int,
    pretrained: bool = False,
    freeze_backbone: bool = False,
) -> nn.Module:
    if num_classes <= 0:
        raise ValueError("num_classes must be positive.")

    weights = models.ResNet18_Weights.DEFAULT if pretrained else None
    model = models.resnet18(weights=weights)

    if freeze_backbone:
        for param in model.parameters():
            param.requires_grad = False

    in_features = model.fc.in_features
    model.fc = nn.Linear(in_features, num_classes)

    if not pretrained:
        nn.init.normal_(model.fc.weight, mean=0.0, std=0.01)
        if model.fc.bias is not None:
            nn.init.zeros_(model.fc.bias)

    return model
