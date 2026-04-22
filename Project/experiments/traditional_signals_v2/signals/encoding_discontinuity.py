"""Bitrate + keyframe-cadence anomalies from ffprobe packets.
Inserted ads are re-encoded separately → local shift in bitrate regime
and I-frame spacing vs the surrounding program."""
from __future__ import annotations
from pathlib import Path
import json
import subprocess
import numpy as np
from .base import SignalTrack
from ._util import ffprobe_duration, make_bins, minmax_norm


def extract(video_path: Path, cfg) -> SignalTrack:
    duration = ffprobe_duration(video_path)
    N = make_bins(duration, cfg.hop_seconds)

    out = subprocess.check_output([
        "ffprobe", "-v", "error",
        "-select_streams", "v:0",
        "-show_entries", "packet=pts_time,size,flags",
        "-of", "json", str(video_path),
    ])
    packets = json.loads(out).get("packets", [])

    bitrate = np.zeros(N, dtype=np.float64)    # bytes per bin
    key_rate = np.zeros(N, dtype=np.float32)   # keyframes per bin
    for p in packets:
        t = p.get("pts_time")
        if t is None:
            continue
        t = float(t)
        idx = min(int(t / cfg.hop_seconds), N - 1)
        bitrate[idx] += int(p.get("size", 0))
        if "K" in p.get("flags", ""):
            key_rate[idx] += 1

    # Rolling-median absolute deviation — local regime change detector.
    def rolling_abs_dev(x, win_bins):
        win = max(3, int(win_bins))
        pad = win // 2
        xpad = np.pad(x, pad, mode="edge")
        med = np.array([np.median(xpad[i:i + win]) for i in range(len(x))])
        return np.abs(x - med)

    win_bins = max(3, int(30.0 / cfg.hop_seconds))
    br_dev = rolling_abs_dev(bitrate, win_bins)
    kr_dev = rolling_abs_dev(key_rate, win_bins)

    conf = 0.6 * minmax_norm(br_dev) + 0.4 * minmax_norm(kr_dev)
    conf = np.clip(conf, 0, 1).astype(np.float32)

    return SignalTrack(
        name="encoding_discontinuity", hop_seconds=cfg.hop_seconds,
        confidence=conf, events=[],
        meta={"num_packets": len(packets),
              "mean_keyframes_per_bin": float(key_rate.mean())},
    )
