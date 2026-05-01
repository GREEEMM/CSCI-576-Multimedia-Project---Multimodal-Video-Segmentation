"""RMS loudness + silence gaps."""
from pathlib import Path
import numpy as np
from .base import SignalTrack
from ._util import extract_audio, make_bins, minmax_norm


def extract(video_path: Path, cfg) -> SignalTrack:
    pcm, sr = extract_audio(video_path, sr=16000)
    duration = len(pcm) / sr
    N = make_bins(duration, cfg.hop_seconds)

    # RMS per hop bin.
    hop_samples = int(cfg.hop_seconds * sr)
    rms = np.zeros(N, dtype=np.float32)
    silence_flag = np.zeros(N, dtype=np.float32)
    silence_thresh = 0.01  # amplitude
    for i in range(N):
        a, b = i * hop_samples, min((i + 1) * hop_samples, len(pcm))
        if b <= a:
            continue
        chunk = pcm[a:b]
        r = float(np.sqrt(np.mean(chunk ** 2) + 1e-12))
        rms[i] = r
        if r < silence_thresh:
            silence_flag[i] = 1.0

    # Short-term smoothed loudness (convert to dB-ish).
    db = 20 * np.log10(rms + 1e-6)
    win = max(1, int(cfg.loudness_window_s / cfg.hop_seconds))
    smooth = np.convolve(db, np.ones(win) / win, mode="same")
    loud_conf = minmax_norm(smooth)

    # Boost near silence transitions (boundary marker).
    silence_boost = np.zeros(N, dtype=np.float32)
    for i in range(1, N):
        if silence_flag[i] != silence_flag[i - 1]:
            lo = max(0, i - 2); hi = min(N, i + 3)
            silence_boost[lo:hi] = np.maximum(silence_boost[lo:hi], 0.6)

    conf = np.clip(0.7 * loud_conf + 0.3 * silence_boost, 0, 1).astype(np.float32)
    return SignalTrack(
        name="audio_loudness", hop_seconds=cfg.hop_seconds,
        confidence=conf, events=[],
        meta={"silent_bins": int(silence_flag.sum())},
    )
