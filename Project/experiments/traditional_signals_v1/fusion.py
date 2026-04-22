"""Weighted-sum fusion → binarize → segment."""
from __future__ import annotations
from dataclasses import dataclass, asdict
import numpy as np
from .signals.base import SignalTrack


@dataclass
class AdSegment:
    start_s: float
    end_s: float
    score: float
    contributions: dict

    def to_dict(self):
        return asdict(self)


def _runs(mask: np.ndarray) -> list[tuple[int, int]]:
    runs, i, n = [], 0, len(mask)
    while i < n:
        if mask[i]:
            j = i
            while j < n and mask[j]:
                j += 1
            runs.append((i, j))
            i = j
        else:
            i += 1
    return runs


def fuse(tracks: dict[str, SignalTrack], cfg) -> tuple[np.ndarray, list[AdSegment]]:
    if not tracks:
        return np.zeros(0, dtype=np.float32), []

    L = min(len(t.confidence) for t in tracks.values())
    weights = {k: cfg.weights.get(k, 0.0) for k in tracks}
    wsum = sum(weights.values()) or 1.0

    fused = np.zeros(L, dtype=np.float32)
    per_sig = {}
    for name, tr in tracks.items():
        c = tr.confidence[:L].astype(np.float32)
        per_sig[name] = c
        fused += weights[name] * c
    fused /= wsum

    mask = fused >= cfg.fuse_threshold
    runs = _runs(mask)

    # Merge short gaps.
    merge_bins = max(1, int(cfg.merge_gap_s / cfg.hop_seconds))
    merged = []
    for a, b in runs:
        if merged and a - merged[-1][1] <= merge_bins:
            merged[-1] = (merged[-1][0], b)
        else:
            merged.append((a, b))

    # Drop tiny.
    min_bins = max(1, int(cfg.min_segment_s / cfg.hop_seconds))
    segments = []
    for a, b in merged:
        if b - a < min_bins:
            continue
        seg_score = float(fused[a:b].mean())
        contrib = {n: float(per_sig[n][a:b].mean()) for n in per_sig}
        segments.append(AdSegment(
            start_s=a * cfg.hop_seconds,
            end_s=b * cfg.hop_seconds,
            score=seg_score,
            contributions=contrib,
        ))
    return fused, segments
