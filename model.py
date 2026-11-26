"""EfficientNet-B0 classifier."""

import torch.nn as nn
from torchvision.models import EfficientNet_B0_Weights, efficientnet_b0

from config import DROPOUT, PRETRAINED


def build_model(
    num_classes: int,
    pretrained: bool = PRETRAINED,
    dropout: float = DROPOUT,
) -> nn.Module:
    """Create EfficientNet-B0 with a project-specific classification head."""
    weights = EfficientNet_B0_Weights.DEFAULT if pretrained else None
    model = efficientnet_b0(weights=weights)
    in_features = model.classifier[1].in_features
    model.classifier = nn.Sequential(
        nn.Dropout(p=dropout),
        nn.Linear(in_features, num_classes),
    )
    return model
