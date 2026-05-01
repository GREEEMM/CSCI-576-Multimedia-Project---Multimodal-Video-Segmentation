"""analyzer_v3 transcript wrapper — reuses v2's mlx-whisper integration
and cache, so v2 and v3 share the heavy ASR cost.

Returns the v2 transcript schema:
  {
    "text": "...",
    "language": "en",
    "segments": [{"start": float, "end": float, "text": str,
                   "hallucination": bool (optional)}],
    "asr_gaps": [{"start": float, "end": float, "duration": float,
                   "reason": "no_speech|hallucination_only", ...}],
  }

NOTE on hallucinations: v2's ASR post-processing flags Whisper hallucinations
(decoder loops, isolated short islands during music/silence). Always filter
`segments` by `not s.get("hallucination")` when computing speech onset/offset.
"""
from __future__ import annotations
from pathlib import Path

import sys
REPO = Path(__file__).resolve().parents[1]   # …/Project
sys.path.insert(0, str(REPO))

from analyzer_v3.asr import get_transcript as _asr_get_transcript


def get_transcript(video_id: str, video_duration: float | None = None) -> dict:
    return _asr_get_transcript(video_id, video_duration=video_duration)


def real_segments(transcript: dict) -> list[dict]:
    """Return non-hallucination segments only."""
    return [s for s in transcript.get("segments", [])
            if not s.get("hallucination")]


def first_sustained_speech(transcript: dict, *,
                            min_dur_s: float = 5.0,
                            max_gap_s: float = 1.5) -> float | None:
    """Find the start time of the first sustained speech region.

    A "sustained region" is ≥ min_dur_s of speech with no internal gap
    ≥ max_gap_s. Returns the start time of that region, or None if no such
    region exists.
    """
    segs = real_segments(transcript)
    if not segs:
        return None
    cur_start = segs[0]["start"]
    cur_end = segs[0]["end"]
    for s in segs[1:]:
        gap = s["start"] - cur_end
        if gap >= max_gap_s:
            # check if the cur cluster is long enough
            if cur_end - cur_start >= min_dur_s:
                return cur_start
            cur_start = s["start"]
        cur_end = s["end"]
    if cur_end - cur_start >= min_dur_s:
        return cur_start
    return None


def last_sustained_speech(transcript: dict, *,
                            min_dur_s: float = 5.0,
                            max_gap_s: float = 1.5) -> float | None:
    """Symmetric: find the END time of the LAST sustained speech region."""
    segs = real_segments(transcript)
    if not segs:
        return None
    # Walk backwards
    cur_start = segs[-1]["start"]
    cur_end = segs[-1]["end"]
    for s in reversed(segs[:-1]):
        gap = cur_start - s["end"]
        if gap >= max_gap_s:
            if cur_end - cur_start >= min_dur_s:
                return cur_end
            cur_end = s["end"]
        cur_start = s["start"]
    if cur_end - cur_start >= min_dur_s:
        return cur_end
    return None
