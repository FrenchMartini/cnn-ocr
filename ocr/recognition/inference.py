from __future__ import annotations

from dataclasses import dataclass
from typing import List, Sequence

import torch
from torch import nn
import torch.nn.functional as F

from ocr.models import CRNNTextRecognizer


@dataclass
class RecognizedWord:
    text: str
    confidence: float


class Charset:
    """
    Simple character set for multilingual OCR.

    For now this is a placeholder; in later phases we'll populate with:
    - English letters, digits, punctuation
    - One Indic language (e.g. Tamil or Hindi)
    """

    def __init__(self, characters: str):
        self.characters = characters
        self.blank_idx = 0
        self.idx_to_char = ["<blank>"] + list(characters)
        self.char_to_idx = {c: i + 1 for i, c in enumerate(characters)}

    @property
    def num_classes(self) -> int:
        return len(self.idx_to_char)

    def decode_greedy(self, logits: torch.Tensor) -> List[RecognizedWord]:
        """
        Greedy CTC decoding.

        Args:
            logits: (T, N, C) tensor
        """
        probs = F.log_softmax(logits, dim=-1).exp()  # (T, N, C)
        labels = probs.argmax(dim=-1)  # (T, N)

        results: List[RecognizedWord] = []
        T, N = labels.shape
        for n in range(N):
            seq = labels[:, n].tolist()
            prev = self.blank_idx
            text_chars: List[str] = []
            conf_vals: List[float] = []
            for t, idx in enumerate(seq):
                if idx != self.blank_idx and idx != prev:
                    text_chars.append(self.idx_to_char[idx])
                    conf_vals.append(float(probs[t, n, idx].item()))
                prev = idx
            text = "".join(text_chars)
            confidence = float(sum(conf_vals) / len(conf_vals)) if conf_vals else 0.0
            results.append(RecognizedWord(text=text, confidence=confidence))
        return results


class TextRecognitionModel(nn.Module):
    """
    Wrapper around `CRNNTextRecognizer` plus simple CTC decoding.
    """

    def __init__(self, charset: Charset | None = None, device: str | None = None):
        super().__init__()
        # Default charset: digits + English + a Hindi (Devanagari) subset for multilingual support.
        default_chars = "0123456789abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ" + (
            "अआइईउऊएऐओऔकखगघङचछजझञटठडढणतथदधनपफबभमयरलवशषसह"
        )
        self.charset = charset or Charset(default_chars)
        self.recognizer = CRNNTextRecognizer(num_classes=self.charset.num_classes)
        self.device = torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu"))
        self.to(self.device)

    def forward(self, images: torch.Tensor) -> List[RecognizedWord]:
        """
        Args:
            images: (N, 3, H, W) tensors cropped around word/line regions.
        """
        self.eval()
        with torch.no_grad():
            images = images.to(self.device)
            logits = self.recognizer(images)  # (T, N, C)
        return self.charset.decode_greedy(logits)

