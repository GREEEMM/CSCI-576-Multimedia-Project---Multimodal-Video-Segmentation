"""CLAP audio novelty signal — audio deviation from this video's own
background centroid.

Mirrors clip_novelty but operates on cached CLAP audio embeddings (10 s
window, 2 s hop). Together the two novelty signals form a video-adaptive
"foreign content" detector, especially powerful on stylistically
homogeneous programs (e.g. animation, lectures) where ads stand out as
prompt-free outliers.

Verified across 9 dev videos: AUC(ad-vs-non-ad) ≥ 0.90.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np

from ..config import CLAP_EMB_CACHE_DIR
from ._novelty import novelty_track
from ._util import ffprobe_duration, make_bins
from .base import SignalTrack


def _load_or_compute_clap(video_path: Path) -> tuple[np.ndarray, np.ndarray]:
    """Load cached CLAP audio embeddings; compute on miss using clap_audio.

    Returns (emb (W, D), centers (W,))  with center = window_start + window/2.
    """
    vid = video_path.stem
    cache = CLAP_EMB_CACHE_DIR / f"clap_emb_{vid}.npz"
    if not cache.exists():
        from .clap_audio import _compute_audio_embeddings, WINDOW_S, WIN_HOP_S
        emb, starts_s = _compute_audio_embeddings(video_path)
        CLAP_EMB_CACHE_DIR.mkdir(parents=True, exist_ok=True)
        np.savez(cache, emb=emb, starts_s=starts_s,
                 window_s=np.float32(WINDOW_S), hop_s=np.float32(WIN_HOP_S))
    data = np.load(cache)
    starts = data["starts_s"].astype(np.float32)
    centers = starts + float(data["window_s"]) / 2.0
    return data["emb"].astype(np.float32), centers


def extract(video_path: Path, cfg) -> SignalTrack:
    duration = ffprobe_duration(video_path)
    N = make_bins(duration, cfg.hop_seconds)

    emb, centers = _load_or_compute_clap(video_path)
    conf, meta = novelty_track(
        emb, centers,
        n_bins=N,
        hop_seconds=cfg.hop_seconds,
        centroid_trim=getattr(cfg, "novelty_centroid_trim_frac", 0.20),
    )

    return SignalTrack(
        name="clap_novelty",
        hop_seconds=cfg.hop_seconds,
        confidence=conf,
        events=[],
        meta={**meta, "source": "clap_audio_emb_10s"},
    )
