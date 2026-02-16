from __future__ import annotations

"""
Example training loop for the CRNN text recognizer using synthetic data.

This script is intentionally minimal and serves as a starting point.
"""

from typing import List

import torch
from torch import nn, optim

from ocr.models import CRNNTextRecognizer
from ocr.recognition.inference import Charset
from ocr.training.synthetic import SyntheticDocumentGenerator, ENGLISH_CHARS, HINDI_CHARS


def collate_word_crops(samples, target_charset: Charset):
    """
    Extract word crops and text labels from SyntheticSample objects.
    For simplicity, this just returns dummy tensors; in a full implementation
    you would crop from images and build CTC targets.
    """
    # Placeholder: real implementation would create (images, targets, target_lengths)
    raise NotImplementedError("Implement word cropping + CTC target creation here.")


def train_recognition(
    num_steps: int = 1000,
    batch_size: int = 8,
    device: str | None = None,
) -> None:
    device_t = torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu"))
    charset = Charset(ENGLISH_CHARS + HINDI_CHARS)
    model = CRNNTextRecognizer(num_classes=charset.num_classes).to(device_t)
    criterion = nn.CTCLoss(blank=0, zero_infinity=True)
    optimizer = optim.Adam(model.parameters(), lr=1e-3)

    synth = SyntheticDocumentGenerator()

    model.train()
    for step in range(num_steps):
        # Generate synthetic batch
        samples = [synth.generate() for _ in range(batch_size)]
        # Here you would call collate_word_crops(samples, charset) to get
        # (images, targets, target_lengths, input_lengths)
        # and run a proper training step.
        #
        # This function is provided as a scaffold because full CTC dataset
        # plumbing is lengthy and highly task-specific.
        raise NotImplementedError("Fill in CRNN training loop using synthetic data.")


if __name__ == "__main__":
    train_recognition()

