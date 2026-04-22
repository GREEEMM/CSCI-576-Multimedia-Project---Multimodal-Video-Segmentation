"""Scene-cut density."""
from pathlib import Path
import numpy as np
from scenedetect import detect, ContentDetector
from .base import SignalTrack
from ._util import ffprobe_duration, make_bins, minmax_norm


def extract(video_path: Path, cfg) -> SignalTrack:
    duration = ffprobe_duration(video_path)
    N = make_bins(duration, cfg.hop_seconds)

    scenes = detect(str(video_path), ContentDetector(threshold=27.0))
    cut_times = [s[0].get_seconds() for s in scenes[1:]]  # skip the 0.0 opener

    # Per-hop cut count, then sliding-window smoothing.
    counts = np.zeros(N, dtype=np.float32)
    for t in cut_times:
        idx = min(int(t / cfg.hop_seconds), N - 1)
        counts[idx] += 1

    win = max(1, int(cfg.scene_cuts_window_s / cfg.hop_seconds))
    kernel = np.ones(win, dtype=np.float32)
    density = np.convolve(counts, kernel, mode="same")  # cuts per window

    conf = minmax_norm(density)
    events = [{"t": t, "type": "cut"} for t in cut_times]
    return SignalTrack(
        name="scene_cuts", hop_seconds=cfg.hop_seconds,
        confidence=conf, events=events,
        meta={"num_cuts": len(cut_times), "window_s": cfg.scene_cuts_window_s},
    )
