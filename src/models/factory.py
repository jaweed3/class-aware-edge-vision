from __future__ import annotations

from pathlib import Path

import timm
import torch
import torch.nn as nn
from torchvision import models


def build_model(
    arch: str,
    num_classes: int = 4,
    pretrained: bool = True,
    checkpoint: str | Path | None = None,
) -> nn.Module:
    """Build CNN or Hybrid ViT model and optionally load checkpoint."""
    if arch == "mobilenetv2":
        weights = models.MobileNet_V2_Weights.IMAGENET1K_V1 if pretrained else None
        model = models.mobilenet_v2(weights=weights)
        model.classifier[1] = nn.Linear(model.last_channel, num_classes)
    elif arch == "efficientnet_b0":
        weights = models.EfficientNet_B0_Weights.IMAGENET1K_V1 if pretrained else None
        model = models.efficientnet_b0(weights=weights)
        model.classifier[1] = nn.Linear(model.classifier[1].in_features, num_classes)
    elif arch in ("mobilevit_s", "repvit_m0_9"):
        model = timm.create_model(arch, pretrained=pretrained, num_classes=num_classes)
    else:
        raise ValueError(f"Unsupported architecture: {arch}")

    if checkpoint is not None:
        ckpt_path = Path(checkpoint)
        state = torch.load(ckpt_path, map_location="cpu", weights_only=False)
        if isinstance(state, dict) and "state_dict" in state:
            state = state["state_dict"]
        model.load_state_dict(state, strict=True)

    return model
