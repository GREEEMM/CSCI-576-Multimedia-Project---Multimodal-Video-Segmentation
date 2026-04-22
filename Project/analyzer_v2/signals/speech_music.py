"""Speech vs music via spectral flatness. Music → high flatness → high ad-likeness."""
from pathlib import Path
import numpy as np
import librosa
from .base import SignalTrack
from ._util import extract_audio, make_bins, minmax_norm


def extract(video_path: Path, cfg) -> SignalTrack:
    pcm, sr = extract_audio(video_path, sr=16000)
    duration = len(pcm) / sr
    N = make_bins(duration, cfg.hop_seconds)

    # Frame-level spectral flatness (dimensionless [0,1]), hop 1024 → ~64 ms at 16kHz.
    flat = librosa.feature.spectral_flatness(y=pcm, n_fft=2048, hop_length=1024)[0]
    frame_times = librosa.frames_to_time(np.arange(len(flat)), sr=sr, hop_length=1024)

    # Aggregate into our bins.
    conf = np.zeros(N, dtype=np.float32)
    counts = np.zeros(N, dtype=np.int32)
    for t, v in zip(frame_times, flat):
        i = min(int(t / cfg.hop_seconds), N - 1)
        conf[i] += v
        counts[i] += 1
    conf = np.where(counts > 0, conf / np.maximum(counts, 1), 0)

    # Smooth over ~3 bins to avoid spiky readings.
    win = 3
    conf = np.convolve(conf, np.ones(win) / win, mode="same")
    conf = minmax_norm(conf, lo_pct=10, hi_pct=90)

    return SignalTrack(
        name="speech_music", hop_seconds=cfg.hop_seconds,
        confidence=conf, events=[],
        meta={"feature": "spectral_flatness"},
    )
