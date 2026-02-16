from typing import List, Tuple

import torch
from torch import nn
import torch.nn.functional as F


class CRNNFeatureExtractor(nn.Module):
    """
    CNN feature extractor for sequence-based text recognition.

    The network reduces the height dimension to 1 while keeping a reasonably
    long width dimension, which is then treated as the time axis for a BiLSTM.
    """

    def __init__(self, in_channels: int = 3):
        super().__init__()
        self.conv_layers = nn.Sequential(
            nn.Conv2d(in_channels, 64, 3, padding=1),
            nn.BatchNorm2d(64),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2, 2),  # 1/2

            nn.Conv2d(64, 128, 3, padding=1),
            nn.BatchNorm2d(128),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2, 2),  # 1/4

            nn.Conv2d(128, 256, 3, padding=1),
            nn.BatchNorm2d(256),
            nn.ReLU(inplace=True),

            nn.Conv2d(256, 256, 3, padding=1),
            nn.BatchNorm2d(256),
            nn.ReLU(inplace=True),
            nn.MaxPool2d((2, 2), (2, 1), padding=(0, 1)),  # 1/8 height, keep width

            nn.Conv2d(256, 512, 3, padding=1),
            nn.BatchNorm2d(512),
            nn.ReLU(inplace=True),

            nn.Conv2d(512, 512, 3, padding=1),
            nn.BatchNorm2d(512),
            nn.ReLU(inplace=True),
            nn.MaxPool2d((2, 2), (2, 1), padding=(0, 1)),  # 1/16 height

            nn.Conv2d(512, 512, 2),  # height -> 1
            nn.BatchNorm2d(512),
            nn.ReLU(inplace=True),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: (N, C, H, W)
        features = self.conv_layers(x)  # (N, 512, 1, W')
        features = features.squeeze(2)  # (N, 512, W')
        features = features.permute(2, 0, 1)  # (T=W', N, 512)
        return features


class CRNNTextRecognizer(nn.Module):
    """
    CNN + BiLSTM + linear projection for CTC-based text recognition.

    This module does not perform CTC decoding itself; it outputs logits suitable
    for `torch.nn.CTCLoss` and beam search/greedy decoding in the inference
    pipeline.
    """

    def __init__(
        self,
        num_classes: int,
        hidden_size: int = 256,
        num_layers: int = 2,
    ):
        super().__init__()
        self.feature_extractor = CRNNFeatureExtractor(in_channels=3)
        self.lstm = nn.LSTM(
            input_size=512,
            hidden_size=hidden_size,
            num_layers=num_layers,
            bidirectional=True,
        )
        self.fc = nn.Linear(hidden_size * 2, num_classes)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Args:
            x: input image tensor of shape (N, 3, H, W)

        Returns:
            logits: (T, N, C) where T is the time dimension (sequence length),
                    N is batch size, and C is number of classes.
        """
        seq = self.feature_extractor(x)  # (T, N, 512)
        self.lstm.flatten_parameters()
        lstm_out, _ = self.lstm(seq)  # (T, N, 2*hidden)
        logits = self.fc(lstm_out)  # (T, N, num_classes)
        return logits


__all__: List[str] = ["CRNNFeatureExtractor", "CRNNTextRecognizer"]

