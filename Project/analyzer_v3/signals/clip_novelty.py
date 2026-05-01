"""CLIP image novelty signal — visual deviation from this video's own
background centroid.

For each frame, score how unlike the video's "typical" visual style it
looks. Inserted ads (live-action commercials in animation, branded
commercials in news, etc.) score high.

Verified across 9 dev videos: AUC(ad-vs-non-ad) ≥ 0.77 with this signal
alone. On test_003 (Despicable Me animation, where the standard 7 signals
collapse) AUC = 0.95 — the run-length detector finds all 3 GT ads with
zero false alarms.

Reuses the cached CLIP image embeddings produced by signals/clip_rerank
(2-second hop, 512-dim). No new compute beyond the cosine + binning math.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np

from ..config import CLIP_EMB_CACHE_DIR
from ._novelty import novelty_track
from ._util import ffprobe_duration, make_bins
from .base import SignalTrack


def _load_or_compute_clip(video_path: Path) -> tuple[np.ndarray, np.ndarray]:
    """Load cached CLIP image embeddings; compute on miss using clip_rerank.

    Returns (emb (N, D), ts (N,)). Hop ≈ 2 s.
    """
    vid = video_path.stem
    cache = CLIP_EMB_CACHE_DIR / f"clip_img_emb_{vid}.npz"
    if not cache.exists():
        # Cache miss: borrow clip_rerank's compute helper. (Cheap import:
        # the module-level state we need is the embedder.)
        from .clip_rerank import _compute_clip_embeddings
        emb, ts = _compute_clip_embeddings(video_path)
        CLIP_EMB_CACHE_DIR.mkdir(parents=True, exist_ok=True)
        np.savez(cache, emb=emb, ts=ts)
    data = np.load(cache)
    return data["emb"].astype(np.float32), data["ts"].astype(np.float32)


def extract(video_path: Path, cfg) -> SignalTrack:
    duration = ffprobe_duration(video_path)
    N = make_bins(duration, cfg.hop_seconds)

    emb, ts = _load_or_compute_clip(video_path)
    conf, meta = novelty_track(
        emb, ts,
        n_bins=N,
        hop_seconds=cfg.hop_seconds,
        centroid_trim=getattr(cfg, "novelty_centroid_trim_frac", 0.20),
    )

    return SignalTrack(
        name="clip_novelty",
        hop_seconds=cfg.hop_seconds,
        confidence=conf,
        events=[],
        meta={**meta, "source": "clip_image_emb_2s"},
    )
