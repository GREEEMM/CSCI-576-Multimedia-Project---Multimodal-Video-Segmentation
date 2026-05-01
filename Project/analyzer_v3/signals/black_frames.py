"""Black-frame intervals via ffmpeg blackdetect."""
from pathlib import Path
import re
import subprocess
import numpy as np
from .base import SignalTrack
from ._util import ffprobe_duration, make_bins


BLACK_RE = re.compile(
    r"black_start:(?P<start>[\d.]+)\s+black_end:(?P<end>[\d.]+)\s+black_duration:(?P<dur>[\d.]+)"
)


def extract(video_path: Path, cfg) -> SignalTrack:
    duration = ffprobe_duration(video_path)
    N = make_bins(duration, cfg.hop_seconds)

    cmd = [
        "ffmpeg", "-nostats", "-i", str(video_path),
        "-vf", f"blackdetect=d={cfg.black_min_duration_s}:pix_th={cfg.black_pixel_thresh}",
        "-an", "-f", "null", "-",
    ]
    proc = subprocess.run(cmd, capture_output=True, text=True)
    intervals = []
    for m in BLACK_RE.finditer(proc.stderr):
        intervals.append((float(m["start"]), float(m["end"])))

    conf = np.zeros(N, dtype=np.float32)
    decay_bins = max(1, int(2.0 / cfg.hop_seconds))
    for s, e in intervals:
        i0 = max(0, int(s / cfg.hop_seconds))
        i1 = min(N, int(np.ceil(e / cfg.hop_seconds)))
        conf[i0:i1] = 1.0
        # Linear decay either side.
        for d in range(1, decay_bins + 1):
            w = 1.0 - d / (decay_bins + 1)
            if i0 - d >= 0:
                conf[i0 - d] = max(conf[i0 - d], w)
            if i1 + d - 1 < N:
                conf[i1 + d - 1] = max(conf[i1 + d - 1], w)

    events = [{"start": s, "end": e, "type": "black"} for s, e in intervals]
    return SignalTrack(
        name="black_frames", hop_seconds=cfg.hop_seconds,
        confidence=conf, events=events,
        meta={"num_intervals": len(intervals)},
    )
