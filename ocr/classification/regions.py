from __future__ import annotations

from dataclasses import dataclass
from typing import List, Tuple

import torch
from torch import nn
import torch.nn.functional as F


REGION_LABELS = ["logo", "signature", "stamp", "other"]


@dataclass
class ClassifiedRegion:
    label: str
    confidence: float
    bbox: Tuple[int, int, int, int]


class RegionClassifier(nn.Module):
    """
    Lightweight CNN classifier for image regions (logos, signatures, stamps).

    This network is intentionally small for fast inference. It should be trained
    on cropped regions off-line using the training pipeline.
    """

    def __init__(self, num_classes: int = len(REGION_LABELS)):
        super().__init__()
        self.features = nn.Sequential(
            nn.Conv2d(3, 32, 3, padding=1),
            nn.BatchNorm2d(32),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2),

            nn.Conv2d(32, 64, 3, padding=1),
            nn.BatchNorm2d(64),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2),

            nn.Conv2d(64, 128, 3, padding=1),
            nn.BatchNorm2d(128),
            nn.ReLU(inplace=True),
            nn.AdaptiveAvgPool2d((1, 1)),
        )
        self.fc = nn.Linear(128, num_classes)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.features(x)
        x = x.view(x.size(0), -1)
        logits = self.fc(x)
        return logits


class RegionClassificationModel(nn.Module):
    """
    Inference wrapper around `RegionClassifier`.
    """

    def __init__(self, device: str | None = None, labels: List[str] | None = None):
        super().__init__()
        self.labels = labels or REGION_LABELS
        self.classifier = RegionClassifier(num_classes=len(self.labels))
        self.device = torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu"))
        self.to(self.device)

    def forward(self, patches: torch.Tensor, bboxes: List[Tuple[int, int, int, int]]) -> List[ClassifiedRegion]:
        """
        Args:
            patches: (N, 3, H, W) tensor of cropped regions
            bboxes: list of corresponding bboxes in original image coordinates
        """
        self.eval()
        if patches.numel() == 0:
            return []

        with torch.no_grad():
            patches = patches.to(self.device)
            logits = self.classifier(patches)
            probs = F.softmax(logits, dim=-1)
            conf, idx = probs.max(dim=-1)

        results: List[ClassifiedRegion] = []
        for i in range(len(bboxes)):
            label = self.labels[int(idx[i].item())]
            confidence = float(conf[i].item())
            results.append(ClassifiedRegion(label=label, confidence=confidence, bbox=bboxes[i]))
        return results


__all__ = ["REGION_LABELS", "ClassifiedRegion", "RegionClassifier", "RegionClassificationModel"]

