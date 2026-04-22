"""Signal contract. Every signal returns a SignalTrack aligned to cfg.hop_seconds."""
from __future__ import annotations
from dataclasses import dataclass, field
from pathlib import Path
from typing import Protocol, Any
import numpy as np


@dataclass
class SignalTrack:
    name: str
    hop_seconds: float
    # Shape (N,) float32 in [0, 1]. N = ceil(duration / hop).
    confidence: np.ndarray
    # Optional discrete events for debugging / visualization.
    events: list[dict[str, Any]] = field(default_factory=list)
    meta: dict[str, Any] = field(default_factory=dict)

    def duration_seconds(self) -> float:
        return len(self.confidence) * self.hop_seconds


class Signal(Protocol):
    name: str
    def extract(self, video_path: Path, cfg) -> SignalTrack: ...
