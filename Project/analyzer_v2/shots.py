"""Shot boundary detection via PySceneDetect, cached under analyzer_v2/cache/shots/."""
from __future__ import annotations
import json
import logging
import time
from pathlib import Path

from .config import SHOTS_CACHE_DIR

logger = logging.getLogger(__name__)


def _own_cache_path(video_id: str) -> Path:
    return SHOTS_CACHE_DIR / f"{video_id}.shots.json"


def get_shot_boundaries(video_path: str | Path, video_id: str,
                          duration: float) -> list[float]:
    """Return sorted shot boundary timestamps including 0 and duration.

    Cached at `analyzer_v2/cache/shots/<id>.shots.json`; re-computed with
    PySceneDetect on cache miss.
    """
    own = _own_cache_path(video_id)
    if own.exists():
        return json.loads(own.read_text())
    return _recompute(video_path, video_id, duration)


def _recompute(video_path: str | Path, video_id: str,
               duration: float) -> list[float]:
    """Recompute via PySceneDetect; persist to our own cache."""
    from scenedetect import detect, ContentDetector
    t0 = time.time()
    logger.info(f"[shots] detecting on {video_path}")
    scenes_raw = detect(str(video_path), ContentDetector())
    bounds_set: set[float] = {0.0, round(duration, 3)}
    for s, e in scenes_raw:
        bounds_set.add(round(s.get_seconds(), 3))
        bounds_set.add(round(e.get_seconds(), 3))
    bounds = sorted(bounds_set)
    own = _own_cache_path(video_id)
    own.parent.mkdir(parents=True, exist_ok=True)
    own.write_text(json.dumps(bounds))
    logger.info(f"[shots] {len(bounds)} boundaries in {time.time() - t0:.1f}s")
    return bounds


def snap_to_shot(t: float, bounds: list[float], radius: float,
                  gate_fn=None) -> float:
    """Snap timestamp t to the nearest shot boundary within ±radius.

    `gate_fn`, if provided, takes a candidate boundary time and returns True
    if snapping there is allowed (e.g. CLIP margin still > T_enter on the
    correct side). Boundaries that fail the gate are skipped.
    """
    candidates = [b for b in bounds if abs(b - t) <= radius]
    if gate_fn is not None:
        candidates = [b for b in candidates if gate_fn(b)]
    if not candidates:
        return t
    return min(candidates, key=lambda b: abs(b - t))
