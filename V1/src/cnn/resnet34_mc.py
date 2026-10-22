"""ImageNet ResNet-34 with dropout before the classifier (MC-dropout ready)."""

from __future__ import annotations

import torch
import torch.nn as nn
import torchvision
from torchvision.models import ResNet34_Weights

from src.rewards import CLASS_NAMES


class ResNet34MC(nn.Module):
    """ResNet-34 backbone + Dropout + Linear(7)."""

    def __init__(self, dropout: float = 0.2, n_classes: int = len(CLASS_NAMES)):
        super().__init__()
        backbone = torchvision.models.resnet34(weights=ResNet34_Weights.IMAGENET1K_V1)
        in_features = backbone.fc.in_features
        backbone.fc = nn.Identity()
        self.backbone = backbone
        self.dropout = nn.Dropout(p=dropout)
        self.fc = nn.Linear(in_features, n_classes)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        feats = self.backbone(x)
        return self.fc(self.dropout(feats))


def enable_mc_dropout(model: nn.Module) -> None:
    """Eval mode everywhere except Dropout modules (stochastic at inference)."""
    model.eval()
    for m in model.modules():
        if isinstance(m, nn.Dropout):
            m.train()
