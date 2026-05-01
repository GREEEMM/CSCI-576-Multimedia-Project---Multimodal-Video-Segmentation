"""Self-centroid novelty helper, shared by clip_novelty and clap_novelty.

For each video, build a "background centroid" from the embeddings the video
itself produces (CLIP image or CLAP audio), then score every timestamp by
its cosine distance to that centroid.

Inserted-ad windows have foreign style (different visuals / different
audio mix) and stick out as novelty peaks. The trick is **prompt-free and
video-adaptive** — it asks "does this segment look like the rest of THIS
video?" rather than "does it match an `ad` text prompt?"

Cross-video sanity (verified by subagent investigation 2026-04-30):
    AUC(ad-vs-non-ad) ≥ 0.77 on test_001/002/003/004/007/009 with CLIP image
    AUC ≥ 0.90 with CLAP audio
"""
from __future__ import annotations

import numpy as np


def robust_centroid(emb: np.ndarray, *,
                     trim_lowest_frac: float = 0.20) -> np.ndarray:
    """Build a robust unit-norm centroid by trimming the most-novel tail.

    1. Take the geometric median (mean of L2-normed embeddings)
    2. Score each row by cos to that mean
    3. Drop the bottom `trim_lowest_frac` of rows (= most-novel-looking,
       likely ads)
    4. Re-mean the remaining rows → final centroid
    The two-pass trim makes the centroid robust to videos where ads occupy
    a noticeable fraction of total time. Pure median doesn't help if the
    ad windows form a tight cluster (median picks them up).
    """
    if len(emb) == 0:
        return np.zeros(emb.shape[1] if emb.ndim == 2 else 0, dtype=np.float32)
    # Pass 1: ordinary mean (already-normalised inputs assumed)
    c1 = emb.mean(axis=0)
    n1 = np.linalg.norm(c1) + 1e-9
    c1 = c1 / n1
    # Pass 2: drop low-similarity tail, re-mean
    sims = emb @ c1
    keep_n = max(1, int(len(emb) * (1.0 - trim_lowest_frac)))
    keep_idx = np.argpartition(sims, -keep_n)[-keep_n:]
    c2 = emb[keep_idx].mean(axis=0)
    n2 = np.linalg.norm(c2) + 1e-9
    return (c2 / n2).astype(np.float32)


def novelty_track(emb: np.ndarray, ts: np.ndarray, *,
                    n_bins: int, hop_seconds: float,
                    centroid_trim: float = 0.20) -> tuple[np.ndarray, dict]:
    """Compute per-bin novelty score in [0, 1].

    Steps:
      - L2-normalise input embeddings (defensive; many caches already store
        normalised vectors, this is a no-op then).
      - Build robust centroid via 2-pass trimmed mean.
      - novelty(t) = 1 − cos(emb_at_t, centroid)  (in [0, 2])
      - Scatter sample-rate novelty onto cfg.hop_seconds bins (mean within
        each bin). Bins without a sample stay at 0 — downstream consumers
        smooth-pool over a small window if they need a continuous signal.
      - Anchor at per-video median → 95th percentile so non-ad baseline
        maps to 0 and ad-like tail maps to 1. (Same scheme as clap_audio.py
        for fusion-friendliness.)

    Returns (conf in [0,1], meta-dict with min/max/median raw novelty).
    """
    if emb.ndim != 2 or len(emb) == 0:
        return np.zeros(n_bins, dtype=np.float32), {"empty": True}

    # Defensive normalise
    norms = np.linalg.norm(emb, axis=1, keepdims=True)
    norms = np.maximum(norms, 1e-9)
    emb_n = (emb / norms).astype(np.float32)

    centroid = robust_centroid(emb_n, trim_lowest_frac=centroid_trim)
    sims = emb_n @ centroid                # (N,)
    novelty = np.clip(1.0 - sims, 0.0, 2.0)  # higher = more anomalous

    # Scatter onto bins by sample timestamp; bins between samples stay 0
    # (callers that need continuous coverage apply max-pool / smoothing).
    track = np.zeros(n_bins, dtype=np.float32)
    counts = np.zeros(n_bins, dtype=np.int32)
    for t, v in zip(ts, novelty):
        idx = int(t / hop_seconds)
        if 0 <= idx < n_bins:
            track[idx] += float(v)
            counts[idx] += 1
    track = np.where(counts > 0, track / np.maximum(counts, 1), 0.0)

    # Anchor median → p95 to [0, 1]; raw novelty distribution is heavy on
    # the low end (most of the video is the program), so this isolates the
    # ad-tail.
    p50 = float(np.median(track[counts > 0])) if (counts > 0).any() else 0.0
    p95 = float(np.percentile(track[counts > 0], 95)) if (counts > 0).any() else 1.0
    denom = max(p95 - p50, 1e-6)
    conf = np.clip((track - p50) / denom, 0.0, 1.0).astype(np.float32)

    return conf, {
        "raw_min": float(novelty.min()),
        "raw_max": float(novelty.max()),
        "raw_median": float(np.median(novelty)),
        "centroid_trim_frac": centroid_trim,
        "n_input_emb": int(len(emb)),
    }
