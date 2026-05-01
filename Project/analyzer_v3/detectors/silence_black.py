"""silence_black detector — finds {black + silent} segments ≥ min_dur.

Strategy: ffmpeg blackdetect with STRICT pix_th + silencedetect with STRICT
noise floor, then intersect. Strict thresholds reject natural blackness or
ambient silence (e.g., test_002 rocket footage has both, in spades).

Returns: list of {start, end, type='silence_black', confidence}.
"""
from __future__ import annotations

import re
import subprocess
from dataclasses import dataclass
from pathlib import Path


@dataclass
class Range:
    start: float
    end: float

    @property
    def dur(self) -> float:
        return self.end - self.start


def _run_ffmpeg(args: list[str]) -> str:
    """Run ffmpeg, return combined stderr (where its diagnostic output goes)."""
    return subprocess.run(args, capture_output=True, text=True).stderr


def detect_black_ranges(video: Path, *,
                          pix_th: float = 0.02,
                          pic_th: float = 0.99,
                          min_dur: float = 1.0) -> list[Range]:
    """Find ranges where ≥ pic_th of pixels are below pix_th brightness.

    Strict defaults reject natural near-black scenes (which have compression
    noise > 0.02). Output frames from anullsrc + black-color generator are
    pure RGB=0 → pic_th=0.99 catches them but rejects naturally-dark footage.
    """
    out = _run_ffmpeg([
        "ffmpeg", "-i", str(video),
        "-vf", f"blackdetect=d={min_dur}:pix_th={pix_th}:pic_th={pic_th}",
        "-an", "-f", "null", "-",
    ])
    ranges = []
    for line in out.splitlines():
        m = re.search(r"black_start:(\d+\.?\d*)\s+black_end:(\d+\.?\d*)", line)
        if m:
            ranges.append(Range(float(m.group(1)), float(m.group(2))))
    return ranges


def detect_silent_ranges(video: Path, *,
                          noise_db: float = -80.0,
                          min_dur: float = 1.0) -> list[Range]:
    """Find ranges where audio is below noise_db for ≥ min_dur.

    -80dB is well below typical "quiet ambient" (~-50 to -40 dB) but above
    pure digital silence (-inf dB). Picks up anullsrc reliably.
    """
    out = _run_ffmpeg([
        "ffmpeg", "-i", str(video),
        "-af", f"silencedetect=n={noise_db}dB:d={min_dur}",
        "-vn", "-f", "null", "-",
    ])
    ranges = []
    cur_start = None
    for line in out.splitlines():
        m = re.search(r"silence_start:\s*(-?\d+\.?\d*)", line)
        if m:
            cur_start = float(m.group(1))
            continue
        m = re.search(r"silence_end:\s*(-?\d+\.?\d*)", line)
        if m and cur_start is not None:
            ranges.append(Range(max(0.0, cur_start), float(m.group(1))))
            cur_start = None
    return ranges


def intersect_ranges(a: list[Range], b: list[Range]) -> list[Range]:
    """O((|a|+|b|) log) interval intersection."""
    out = []
    i = j = 0
    while i < len(a) and j < len(b):
        s = max(a[i].start, b[j].start)
        e = min(a[i].end, b[j].end)
        if s < e:
            out.append(Range(s, e))
        if a[i].end < b[j].end:
            i += 1
        else:
            j += 1
    return out


def detect(video: Path, *,
            pix_th: float = 0.02,
            pic_th: float = 0.99,
            noise_db: float = -80.0,
            min_dur: float = 3.0) -> list[dict]:
    """Detect silence_black segments. min_dur applies to the INTERSECTION."""
    blacks = detect_black_ranges(video, pix_th=pix_th, pic_th=pic_th,
                                   min_dur=1.0)
    silents = detect_silent_ranges(video, noise_db=noise_db, min_dur=1.0)
    inter = intersect_ranges(blacks, silents)
    out = []
    for r in inter:
        if r.dur < min_dur:
            continue
        out.append({
            "start": round(r.start, 3),
            "end": round(r.end, 3),
            "type": "silence_black",
            "category": "non-content",
            "title": "silence + black",
            "confidence": 0.99,
        })
    return out


if __name__ == "__main__":
    import argparse, json
    ap = argparse.ArgumentParser()
    ap.add_argument("video", type=Path)
    args = ap.parse_args()
    segs = detect(args.video)
    print(json.dumps(segs, indent=2))
    print(f"\n{len(segs)} silence_black segment(s)")
