"""Shared v3 pipeline helpers: priority merge, chapter fill, ffprobe.

Used by run.py (and any future drivers). Kept tiny so the orchestration
in run.py stays readable.
"""
from __future__ import annotations

import json
import subprocess
from pathlib import Path


# Priority for overlap resolution (PLAN §4). Lower index = higher priority.
PRIORITY = {
    "sponsorship":   0,
    "intro":         1,
    "outro":         1,
    "silence_black": 2,
    "repetition":    3,
    "chapter":       9,   # always lowest (filler)
}


def ffprobe_duration(video: Path) -> float:
    out = subprocess.run(
        ["ffprobe", "-v", "error", "-show_entries", "format=duration",
         "-of", "json", str(video)],
        check=True, capture_output=True, text=True,
    ).stdout
    return float(json.loads(out)["format"]["duration"])


def merge_with_priority(segs: list[dict]) -> list[dict]:
    """Resolve overlaps: higher-priority segment fully wins. Returns
    non-overlapping non-content segments sorted by start.

    Algorithm: process by priority asc (best first). Each kept segment gets
    full dibs on its [start, end] range. Lower-priority segments that overlap
    a kept range get their overlap CLIPPED. If clipping reduces them below
    1 second, drop entirely.
    """
    by_prio = sorted(segs, key=lambda s: (PRIORITY.get(s["type"], 99),
                                            s["start"]))
    kept: list[dict] = []
    occupied: list[tuple[float, float]] = []

    def _subtract(s: float, e: float,
                   claimed: list[tuple[float, float]]) -> list[tuple[float, float]]:
        residuals = [(s, e)]
        for cs, ce in claimed:
            new_residuals = []
            for rs, re_ in residuals:
                if ce <= rs or cs >= re_:
                    new_residuals.append((rs, re_))
                    continue
                if cs > rs:
                    new_residuals.append((rs, cs))
                if ce < re_:
                    new_residuals.append((ce, re_))
            residuals = new_residuals
        return residuals

    for seg in by_prio:
        residuals = _subtract(seg["start"], seg["end"], occupied)
        for rs, re_ in residuals:
            if re_ - rs < 1.0:
                continue
            new_seg = dict(seg)
            new_seg["start"] = round(rs, 3)
            new_seg["end"] = round(re_, 3)
            kept.append(new_seg)
            occupied.append((rs, re_))
    kept.sort(key=lambda s: s["start"])
    return kept


def fill_with_chapters(non_content: list[dict], duration: float,
                         placeholder_title: str = "TBD") -> list[dict]:
    """Sort non_content by start, fill gaps + tail with chapter placeholders.
    The chapter step (run.py) replaces these placeholders with VLM titles."""
    nc = sorted(non_content, key=lambda s: s["start"])
    out: list[dict] = []
    cursor = 0.0
    for s in nc:
        if s["start"] - cursor > 0.05:
            out.append({
                "start": round(cursor, 3),
                "end": round(s["start"], 3),
                "category": "core-content",
                "type": "chapter",
                "title": placeholder_title,
                "confidence": 0.7,
            })
        keys = ("start", "end", "category", "type", "title", "confidence")
        out.append({k: s[k] for k in keys if k in s})
        cursor = s["end"]
    if duration - cursor > 0.05:
        out.append({
            "start": round(cursor, 3),
            "end": round(duration, 3),
            "category": "core-content",
            "type": "chapter",
            "title": placeholder_title,
            "confidence": 0.7,
        })
    return out
