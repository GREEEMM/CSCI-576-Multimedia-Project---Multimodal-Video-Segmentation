"""Shared helpers: timeline building, ffprobe, audio extraction."""
from __future__ import annotations
import json
import subprocess
import tempfile
from pathlib import Path
import numpy as np


def ffprobe_duration(video: Path) -> float:
    out = subprocess.check_output([
        "ffprobe", "-v", "error", "-show_entries", "format=duration",
        "-of", "json", str(video)
    ])
    return float(json.loads(out)["format"]["duration"])


def make_bins(duration_s: float, hop_s: float) -> int:
    return int(np.ceil(duration_s / hop_s))


def extract_audio(video: Path, sr: int = 16000) -> tuple[np.ndarray, int]:
    """Decode full audio to mono float32 via ffmpeg piped to numpy."""
    cmd = [
        "ffmpeg", "-v", "error", "-i", str(video),
        "-ac", "1", "-ar", str(sr), "-f", "s16le", "-"
    ]
    raw = subprocess.check_output(cmd)
    pcm = np.frombuffer(raw, dtype=np.int16).astype(np.float32) / 32768.0
    return pcm, sr


def minmax_norm(x: np.ndarray, lo_pct: float = 5, hi_pct: float = 95) -> np.ndarray:
    lo = np.percentile(x, lo_pct)
    hi = np.percentile(x, hi_pct)
    if hi - lo < 1e-9:
        return np.zeros_like(x, dtype=np.float32)
    y = np.clip((x - lo) / (hi - lo), 0, 1)
    return y.astype(np.float32)
