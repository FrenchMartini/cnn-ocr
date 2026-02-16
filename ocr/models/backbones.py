from typing import List, Tuple

import torch
from torch import nn
from torchvision.models import resnet18


class ResNetBackbone(nn.Module):
    """
    Lightweight ResNet18 backbone that exposes multi-scale feature maps.

    The backbone is trimmed to output feature maps from three stages, which can
    be fused in detection heads (e.g. EAST-style text detector) or used as a
    generic feature extractor.
    """

    def __init__(self, pretrained: bool = False, freeze_bn: bool = False):
        super().__init__()
        base = resnet18(weights=None if not pretrained else None)

        # Initial stem
        self.conv1 = base.conv1
        self.bn1 = base.bn1
        self.relu = base.relu
        self.maxpool = base.maxpool

        # ResNet stages
        self.layer1 = base.layer1  # stride 4
        self.layer2 = base.layer2  # stride 8
        self.layer3 = base.layer3  # stride 16
        self.layer4 = base.layer4  # stride 32

        if freeze_bn:
            self._freeze_batch_norm()

    def _freeze_batch_norm(self) -> None:
        for m in self.modules():
            if isinstance(m, nn.BatchNorm2d):
                m.eval()
                for param in m.parameters():
                    param.requires_grad = False

    def forward(
        self, x: torch.Tensor
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """
        Returns a tuple of feature maps from multiple stages:
        - C1: stride 4
        - C2: stride 8
        - C3: stride 16
        - C4: stride 32
        """
        x = self.conv1(x)
        x = self.bn1(x)
        x = self.relu(x)
        x = self.maxpool(x)

        c1 = self.layer1(x)
        c2 = self.layer2(c1)
        c3 = self.layer3(c2)
        c4 = self.layer4(c3)

        return c1, c2, c3, c4


__all__: List[str] = ["ResNetBackbone"]

