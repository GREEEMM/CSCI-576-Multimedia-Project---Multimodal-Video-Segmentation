"""Frame-level self-match signal.

Looks for pairs of near-identical program frames across ad-length gaps.
Each pair (i, j) in the video's pairwise dHash matrix that satisfies
`H[i,j] ≤ dhash_max`, a duration constraint, and a contrast pattern
(inside frames unlike either endpoint) corresponds to a potential ad
splice.

Output confidence is laid down as a per-1s-bin track: for every bin that
falls inside a retained candidate `[t_start, t_end]`, the bin confidence
is the candidate's normalized contrast score, taking max over overlapping
candidates.

This signal is recall-first by design — precision is delegated to fusion
with the other 7 signals.

Self-contained within traditional_signals_v2: no imports from the
frame_match_probe experiment. Frame hashes cached to
`output/frame_match_hash_<vid>_step<...>.npz`.
"""
from __future__ import annotations

import time
from pathlib import Path

import cv2
import numpy as np
from PIL import Image

from .base import SignalTrack
from ._util import ffprobe_duration, make_bins
from ..config import FRAME_MATCH_CACHE_DIR as OUTPUT_DIR


# --- frame-match knobs ---
FM_STEP_S = 0.2           # sampling hop for dHash
FM_HASH_SIZE = 16         # 16×16 = 256-bit dHash
FM_MIN_DUR = 5.0
FM_MAX_DUR = 300.0
FM_DHASH_MAX = 96         # loose (recall-first); leave precision to fusion
FM_CONTRAST_MIN = 40.0    # loose
FM_TOP_K = 5              # per-start-frame partners considered
FM_IOU_DEDUP = 0.3


def _sample_hashes(video_path: Path, step_s: float, hash_size: int
                   ) -> tuple[np.ndarray, np.ndarray]:
    """Return (bits [N, hash_size^2] int8 ∈ {0,1}, ts [N] float32).

    Sequential OpenCV read, no seeks.
    """
    cache = OUTPUT_DIR / (f"frame_match_hash_{video_path.stem}_"
                          f"step{step_s:.2f}_h{hash_size}.npz")
    if cache.exists():
        d = np.load(cache)
        return d["bits"].astype(np.int8), d["ts"].astype(np.float32)

    cap = cv2.VideoCapture(str(video_path))
    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    stride = max(1, int(round(fps * step_s)))
    bits, ts = [], []
    i = 0
    t0 = time.time()
    while True:
        ok, frame = cap.read()
        if not ok:
            break
        if i % stride == 0:
            g = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
            g = cv2.resize(g, (hash_size + 1, hash_size),
                           interpolation=cv2.INTER_AREA)
            dh = (g[:, 1:] > g[:, :-1]).astype(np.int8).flatten()
            bits.append(dh)
            ts.append(i / fps)
        i += 1
    cap.release()
    bits = (np.stack(bits, axis=0) if bits
            else np.zeros((0, hash_size * hash_size), dtype=np.int8))
    ts = np.array(ts, dtype=np.float32)
    np.savez(cache, bits=bits, ts=ts)
    print(f"    [frame_match] hashed {len(ts)} frames in {time.time()-t0:.1f}s")
    return bits, ts


def _pairwise_hamming(bits: np.ndarray) -> np.ndarray:
    """H[i,j] = popcount(bits[i] XOR bits[j]).  For {0,1}:
       popcount(XOR) = sum(a) + sum(b) - 2*(a·b)"""
    b32 = bits.astype(np.int32)
    ones = b32.sum(axis=1)
    dot = b32 @ b32.T
    return ones[:, None] + ones[None, :] - 2 * dot


def _iou(a, b):
    inter = max(0.0, min(a[1], b[1]) - max(a[0], b[0]))
    union = max(a[1], b[1]) - min(a[0], b[0])
    return inter / union if union > 0 else 0.0


def _detect(H: np.ndarray, ts: np.ndarray,
            dhash_max: int, contrast_min: float, top_k: int):
    """Return list of (t_start, t_end, contrast_score) for kept candidates."""
    N = H.shape[0]
    gap = ts[None, :] - ts[:, None]
    INF = np.iinfo(np.int32).max
    H_masked = np.where((gap >= FM_MIN_DUR) & (gap <= FM_MAX_DUR)
                        & (H <= dhash_max),
                        H.astype(np.int32), INF)

    raw = []
    for i in range(N):
        row = H_masked[i]
        if row.min() == INF:
            continue
        K = min(top_k, N - 1)
        order = np.argpartition(row, K)[:K]
        for j in order:
            if row[j] == INF or j <= i + 1:
                continue
            inner_to_i = H[i, i + 1: j]
            inner_to_j = H[i + 1: j, j]
            if inner_to_i.size == 0:
                continue
            inside = 0.5 * (float(inner_to_i.mean()) + float(inner_to_j.mean()))
            contrast = inside - float(row[j])   # larger contrast = more step-like
            if contrast < contrast_min:
                continue
            raw.append((float(ts[i]), float(ts[j]), contrast, int(row[j])))

    # Greedy NMS by contrast desc.
    raw.sort(key=lambda x: -x[2])
    kept: list[tuple[float, float, float, int]] = []
    for c in raw:
        if all(_iou((c[0], c[1]), (k[0], k[1])) <= FM_IOU_DEDUP for k in kept):
            kept.append(c)
    kept.sort(key=lambda x: x[0])
    return kept


def extract(video_path: Path, cfg) -> SignalTrack:
    duration = ffprobe_duration(video_path)
    N_bins = make_bins(duration, cfg.hop_seconds)
    conf = np.zeros(N_bins, dtype=np.float32)
    events: list[dict] = []

    bits, ts = _sample_hashes(video_path, FM_STEP_S, FM_HASH_SIZE)
    if len(ts) < 3:
        return SignalTrack(name="frame_match", hop_seconds=cfg.hop_seconds,
                           confidence=conf, events=events, meta={"n_cands": 0})

    H = _pairwise_hamming(bits)
    cands = _detect(H, ts, FM_DHASH_MAX, FM_CONTRAST_MIN, FM_TOP_K)

    # Normalize contrast to [0, 1]. dHash range is 0–256; real TP contrasts
    # span ~20–130. Scale by 128 as a soft upper bound, clip.
    for t_start, t_end, contrast, dhash in cands:
        score = float(np.clip(contrast / 128.0, 0.0, 1.0))
        i0 = max(0, int(t_start / cfg.hop_seconds))
        i1 = min(N_bins, int(np.ceil(t_end / cfg.hop_seconds)))
        conf[i0:i1] = np.maximum(conf[i0:i1], score)
        events.append({
            "start": t_start, "end": t_end, "type": "frame_match",
            "contrast": contrast, "dhash": dhash, "score": score,
        })

    return SignalTrack(
        name="frame_match", hop_seconds=cfg.hop_seconds,
        confidence=conf, events=events,
        meta={
            "n_cands": len(cands),
            "step_s": FM_STEP_S, "hash_size": FM_HASH_SIZE,
            "dhash_max": FM_DHASH_MAX, "contrast_min": FM_CONTRAST_MIN,
        },
    )
