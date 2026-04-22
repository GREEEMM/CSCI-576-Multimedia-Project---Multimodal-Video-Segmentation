"""Evaluate visual-outlier (CLIP image) alone as an ad detector.

Reuses cached CLIP embeddings from probe_visual_outlier. Scatters raw
cosine-distance onto 1s bins, smooths, thresholds, applies the same
merge/min-segment rules as fusion, then runs the eval.
"""
from __future__ import annotations
import json
from pathlib import Path
import numpy as np

from .config import VIDEOS_DIR, GT_DIR
from .fusion import AdSegment, _runs
from .evaluate import evaluate

CACHE_DIR = Path(__file__).parent / "output"
HOP_S = 1.0
SAMPLE_HOP_S = 2.0
SMOOTH_S = 10.0
MERGE_GAP_S = 5.0
MIN_SEGMENT_S = 5.0
TRIM_FRAC = 0.20
TRIM_ITERS = 3


def robust_centroid(emb):
    c = emb.mean(axis=0)
    c /= np.linalg.norm(c) + 1e-9
    for _ in range(TRIM_ITERS):
        sims = emb @ c
        keep_k = max(1, int(len(emb) * (1 - TRIM_FRAC)))
        keep = np.argsort(-sims)[:keep_k]
        c = emb[keep].mean(axis=0)
        c /= np.linalg.norm(c) + 1e-9
    return c


def build_track(emb, ts, duration):
    centroid = robust_centroid(emb)
    outlier = 1.0 - (emb @ centroid)
    N = int(np.ceil(duration / HOP_S))
    track = np.zeros(N, dtype=np.float32)
    counts = np.zeros(N, dtype=np.int32)
    for t, s in zip(ts, outlier):
        a = max(0, int(t / HOP_S))
        b = min(N, int(np.ceil((t + SAMPLE_HOP_S) / HOP_S)))
        track[a:b] += s
        counts[a:b] += 1
    track = track / np.maximum(counts, 1)
    w = max(1, int(round(SMOOTH_S / HOP_S)))
    if w > 1:
        track = np.convolve(track, np.ones(w, dtype=np.float32) / w, mode="same")
    return track


def segment(track, thresh):
    mask = track >= thresh
    runs = _runs(mask)
    merge_bins = max(1, int(MERGE_GAP_S / HOP_S))
    merged = []
    for a, b in runs:
        if merged and a - merged[-1][1] <= merge_bins:
            merged[-1] = (merged[-1][0], b)
        else:
            merged.append((a, b))
    min_bins = max(1, int(MIN_SEGMENT_S / HOP_S))
    segs = []
    for a, b in merged:
        if b - a < min_bins:
            continue
        segs.append(AdSegment(
            start_s=a * HOP_S, end_s=b * HOP_S,
            score=float(track[a:b].mean()), contributions={},
        ))
    return segs


def main():
    print(f"{'thresh':>7s}  {'vid':10s}  {'P':>5s} {'R':>5s} {'F1':>5s} "
          f"{'mIoU':>5s}  pred/gt")
    rows = {}
    for thresh in [0.18, 0.20, 0.22, 0.24, 0.26]:
        rows[thresh] = []
        for video in sorted(VIDEOS_DIR.glob("test_*.mp4")):
            vid = video.stem
            cache = CACHE_DIR / f"clip_img_emb_{vid}.npz"
            if not cache.exists():
                print(f"  missing cache: {cache}"); continue
            data = np.load(cache)
            emb, ts = data["emb"], data["ts"]
            duration = float(ts[-1] + SAMPLE_HOP_S) if ts.size else 1.0
            track = build_track(emb, ts, duration)
            segs = segment(track, thresh)
            rep = evaluate(segs, GT_DIR / f"{vid}.json")
            rows[thresh].append(rep)
            print(f"{thresh:>7.2f}  {vid:10s}  "
                  f"{rep.precision:>5.2f} {rep.recall:>5.2f} {rep.f1:>5.2f} "
                  f"{rep.mean_iou:>5.2f}  {len(segs)}/{len(rep.per_ad)}")
        f1s = [r.f1 for r in rows[thresh]]
        ps = [r.precision for r in rows[thresh]]
        rs = [r.recall for r in rows[thresh]]
        print(f"{thresh:>7.2f}  {'MEAN':10s}  "
              f"{np.mean(ps):>5.2f} {np.mean(rs):>5.2f} {np.mean(f1s):>5.2f}")
        print()


if __name__ == "__main__":
    main()
