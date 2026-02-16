from typing import List, Tuple

import torch
from torch import nn
import torch.nn.functional as F

from .backbones import ResNetBackbone


class FeatureFusionBlock(nn.Module):
    """
    Simple top-down feature fusion block used in EAST-like architectures.
    """

    def __init__(self, in_channels: int, skip_channels: int, out_channels: int):
        super().__init__()
        self.conv1 = nn.Conv2d(in_channels + skip_channels, out_channels, 1, bias=False)
        self.bn1 = nn.BatchNorm2d(out_channels)
        self.relu = nn.ReLU(inplace=True)
        self.conv2 = nn.Conv2d(out_channels, out_channels, 3, padding=1, bias=False)
        self.bn2 = nn.BatchNorm2d(out_channels)

    def forward(self, x: torch.Tensor, skip: torch.Tensor) -> torch.Tensor:
        x = F.interpolate(x, size=skip.shape[-2:], mode="bilinear", align_corners=False)
        x = torch.cat([x, skip], dim=1)
        x = self.conv1(x)
        x = self.bn1(x)
        x = self.relu(x)
        x = self.conv2(x)
        x = self.bn2(x)
        x = self.relu(x)
        return x


class EASTTextDetector(nn.Module):
    """
    CNN-based text detector inspired by EAST.

    Produces:
    - score_map: text / non-text probability per pixel
    - geo_map: 4-channel geometric distances to box edges (or 5 with angle)

    The post-processing (thresholding, NMS, polygon to bbox conversion) is
    implemented in the `ocr.detection` module.
    """

    def __init__(
        self,
        backbone: nn.Module | None = None,
        with_angle: bool = True,
    ):
        super().__init__()
        self.backbone = backbone or ResNetBackbone(pretrained=False)

        # Backbone output channels for ResNet18 stages
        c1_ch, c2_ch, c3_ch, c4_ch = 64, 128, 256, 512

        # Top-down fusion: C4 -> C3 -> C2 -> C1
        self.fuse43 = FeatureFusionBlock(c4_ch, c3_ch, 256)
        self.fuse32 = FeatureFusionBlock(256, c2_ch, 128)
        self.fuse21 = FeatureFusionBlock(128, c1_ch, 64)

        # Final prediction head
        num_geo_channels = 5 if with_angle else 4
        self.score_head = nn.Conv2d(64, 1, 1)
        self.geo_head = nn.Conv2d(64, num_geo_channels, 1)

        self.with_angle = with_angle

    def forward(self, x: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Args:
            x: input image tensor of shape (N, 3, H, W)

        Returns:
            score_map: (N, 1, H/4, W/4) text probability map
            geo_map: (N, 4 or 5, H/4, W/4) geometry map
        """
        c1, c2, c3, c4 = self.backbone(x)

        f3 = self.fuse43(c4, c3)
        f2 = self.fuse32(f3, c2)
        f1 = self.fuse21(f2, c1)

        score_map = torch.sigmoid(self.score_head(f1))
        geo_raw = self.geo_head(f1)
        geo_map = geo_raw  # typically followed by scaling / activation in loss

        return score_map, geo_map


__all__: List[str] = ["EASTTextDetector"]

