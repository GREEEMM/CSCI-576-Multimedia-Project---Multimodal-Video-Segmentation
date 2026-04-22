"""Near-duplicate keyframe clusters via dHash self-similarity."""
from pathlib import Path
import subprocess
import numpy as np
import cv2
from .base import SignalTrack
from ._util import ffprobe_duration, make_bins


def _dhash(img: np.ndarray, size: int) -> np.ndarray:
    small = cv2.resize(img, (size + 1, size), interpolation=cv2.INTER_AREA)
    gray = cv2.cvtColor(small, cv2.COLOR_BGR2GRAY) if small.ndim == 3 else small
    diff = gray[:, 1:] > gray[:, :-1]
    return diff.flatten().astype(np.uint8)


def _sample_frames(video: Path, hop_s: float):
    cap = cv2.VideoCapture(str(video))
    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    step = max(1, int(round(fps * hop_s)))
    frames, timestamps = [], []
    i = 0
    while True:
        ok, frame = cap.read()
        if not ok:
            break
        if i % step == 0:
            frames.append(frame)
            timestamps.append(i / fps)
        i += 1
    cap.release()
    return frames, timestamps


def extract(video_path: Path, cfg) -> SignalTrack:
    duration = ffprobe_duration(video_path)
    N = make_bins(duration, cfg.hop_seconds)

    frames, ts = _sample_frames(video_path, cfg.repetition_keyframe_hop_s)
    if not frames:
        return SignalTrack(
            name="repetition", hop_seconds=cfg.hop_seconds,
            confidence=np.zeros(N, dtype=np.float32), events=[], meta={},
        )

    size = cfg.repetition_phash_size
    hashes = np.stack([_dhash(f, size) for f in frames])  # (K, size*size)
    K, B = hashes.shape

    # Hamming distance matrix via XOR sum.
    # For memory: K ~ duration/2s, for 24 min that's ~720 → 720x720 fine.
    xor = hashes[:, None, :] ^ hashes[None, :, :]
    ham = xor.sum(axis=2).astype(np.float32)

    # "Near-duplicate elsewhere": for each frame, count peers with ham <= thresh
    # and |t_i - t_j| > 30s (exclude local neighbourhood).
    thresh = B * 0.12  # ~12% bits differ
    t_arr = np.array(ts)
    tdiff = np.abs(t_arr[:, None] - t_arr[None, :])
    near = (ham <= thresh) & (tdiff > 30.0)
    peer_count = near.sum(axis=1)

    # Map per-frame counts → per-bin confidence.
    conf_raw = np.zeros(N, dtype=np.float32)
    hits = np.zeros(N, dtype=np.int32)
    for t, c in zip(ts, peer_count):
        idx = min(int(t / cfg.hop_seconds), N - 1)
        conf_raw[idx] += c
        hits[idx] += 1
    with np.errstate(invalid="ignore"):
        conf_raw = np.where(hits > 0, conf_raw / np.maximum(hits, 1), 0)

    # Normalize: most-repeated frames → 1.0.
    m = conf_raw.max()
    conf = (conf_raw / m) if m > 0 else conf_raw

    # Fill gaps (bins without sample) by nearest-left value.
    last = 0.0
    for i in range(N):
        if hits[i] == 0:
            conf[i] = last
        else:
            last = conf[i]

    return SignalTrack(
        name="repetition", hop_seconds=cfg.hop_seconds,
        confidence=conf.astype(np.float32), events=[],
        meta={"num_samples": K, "threshold_bits": float(thresh)},
    )
