"""Weighted-sum fusion → binarize → segment → (optional) frame_match refine."""
from __future__ import annotations
from dataclasses import dataclass, asdict
import numpy as np
from .base import SignalTrack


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


def _iou(a_s, a_e, b_s, b_e) -> float:
    inter = max(0.0, min(a_e, b_e) - max(a_s, b_s))
    union = max(a_e, b_e) - min(a_s, b_s)
    return inter / union if union > 0 else 0.0


def _refine_with_frame_match(segments: list[AdSegment], fm_events: list[dict],
                              min_iou: float,
                              min_dur_ratio: float) -> list[AdSegment]:
    """Layer 1.5 — tighten each segment's boundaries to the frame_match
    candidate with max IoU against it.

    The IoU criterion exploits that fused segments are positioned roughly
    at the right place — so the "right" FM candidate is the one whose
    (t_start, t_end) overlaps the segment the most. Refine only TIGHTENS
    (never extends beyond the fused span — the other 7 signals chose that
    span for a reason).

    Fallbacks:
      - max-IoU FM event has IoU < min_iou   → keep original
      - refined duration < min_dur_ratio·orig → keep original
    """
    fm = [(e["start"], e["end"], e.get("contrast", 0.0)) for e in fm_events]
    refined: list[AdSegment] = []
    for seg in segments:
        orig_dur = seg.end_s - seg.start_s
        best = None   # (iou, fs, fe, contrast)
        for fs, fe, c in fm:
            io = _iou(seg.start_s, seg.end_s, fs, fe)
            if io <= 0:
                continue
            if best is None or io > best[0] or (io == best[0] and c > best[3]):
                best = (io, fs, fe, c)
        if best is None or best[0] < min_iou:
            refined.append(seg)
            continue
        _, fs, fe, _ = best
        new_s = max(seg.start_s, fs)
        new_e = min(seg.end_s, fe)
        new_dur = new_e - new_s
        if new_dur <= 0 or new_dur < min_dur_ratio * orig_dur:
            refined.append(seg)
            continue
        refined.append(AdSegment(
            start_s=new_s, end_s=new_e,
            score=seg.score, contributions=seg.contributions,
        ))
    return refined


def fuse(tracks: dict[str, SignalTrack], cfg) -> tuple[np.ndarray, list[AdSegment]]:
    if not tracks:
        return np.zeros(0, dtype=np.float32), []

    L = min(len(t.confidence) for t in tracks.values())

    # frame_match stays OUT of the weighted mean — including it would dilute
    # the other signals at bins where FM is silent. It's used in "boost" or
    # "refine" mode below, not as a voting signal.
    fm_mode = getattr(cfg, "frame_match_mode", "off")
    fm_boost = getattr(cfg, "frame_match_boost", 0.0)
    base_tracks = {k: v for k, v in tracks.items() if k != "frame_match"}

    weights = {k: cfg.weights.get(k, 0.0) for k in base_tracks}
    wsum = sum(weights.values()) or 1.0

    fused = np.zeros(L, dtype=np.float32)
    per_sig = {}
    for name, tr in base_tracks.items():
        c = tr.confidence[:L].astype(np.float32)
        per_sig[name] = c
        fused += weights[name] * c
    fused /= wsum

    if fm_mode == "boost" and "frame_match" in tracks and fm_boost > 0:
        fm = tracks["frame_match"].confidence[:L].astype(np.float32)
        per_sig["frame_match"] = fm
        fused = np.clip(fused + fm_boost * fm, 0.0, 1.0)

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

    # Layer 1.5 — boundary refine using frame_match events
    if fm_mode == "refine" and "frame_match" in tracks:
        segments = _refine_with_frame_match(
            segments,
            tracks["frame_match"].events,
            min_iou=getattr(cfg, "frame_match_min_iou", 0.50),
            min_dur_ratio=getattr(cfg, "frame_match_min_dur_ratio", 0.40),
        )

    return fused, segments
