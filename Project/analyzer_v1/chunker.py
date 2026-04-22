"""Group consecutive scenes into ~3 min chunks for VLM analysis."""

import logging

logger = logging.getLogger(__name__)


def _intersects(a_start: float, a_end: float, b_start: float, b_end: float) -> bool:
    return a_end > b_start and a_start < b_end


def group_scenes_into_chunks(
    scenes: list[dict],
    target_duration: float = 180.0,
    min_duration: float = 60.0,
    protect_ranges: list[dict] | None = None,
) -> list[dict]:
    """Group scenes into chunks of ~target_duration seconds.

    If `protect_ranges` is provided, try to keep each protect range entirely
    inside one chunk (and ideally as its own chunk) so the VLM does not see
    a suspected ad spread across two chunks.
    """
    if not scenes:
        return []

    protect = sorted(
        [{"start": float(r["start"]), "end": float(r["end"])} for r in (protect_ranges or [])],
        key=lambda r: r["start"],
    )

    chunks: list[dict] = []
    current_start = scenes[0]["start"]
    current_scene_count = 0

    def _flush(end_time: float) -> None:
        nonlocal current_start, current_scene_count
        if current_scene_count == 0:
            return
        chunks.append({
            "start": round(current_start, 3),
            "end": round(end_time, 3),
            "scene_count": current_scene_count,
        })
        current_start = end_time
        current_scene_count = 0

    for scene in scenes:
        current_scene_count += 1
        scene_end = scene["end"]
        span = scene_end - current_start

        # If a protect range sits entirely inside [current_start, scene_end],
        # prefer to cut the chunk at the nearest scene boundary before the
        # protect range so it becomes its own chunk.
        in_protect = next(
            (r for r in protect if _intersects(current_start, scene_end, r["start"], r["end"])),
            None,
        )

        if in_protect is not None:
            # Case A: protect range starts AFTER current chunk start — cut just
            # before it so the protect range lands at the start of a new chunk.
            if in_protect["start"] > current_start + 1.0 and scene["start"] >= in_protect["start"] - 2.0:
                # scene["start"] is close to (or just past) protect start → close
                # the previous chunk at scene["start"], then start a new one here.
                _flush(scene["start"])
                current_scene_count = 1
                span = scene_end - current_start

            # Case B: protect range ends inside current span — cut at protect end
            if span >= (in_protect["end"] - current_start) + 5.0 and scene_end >= in_protect["end"]:
                cut_at = min(scene_end, max(in_protect["end"], scene["start"]))
                if cut_at - current_start >= 5.0:
                    _flush(cut_at)
                    current_scene_count = 0
                    continue

        if span >= target_duration and in_protect is None:
            _flush(scene_end)

    if current_scene_count > 0:
        last_end = scenes[-1]["end"]
        remaining = {"start": round(current_start, 3), "end": round(last_end, 3), "scene_count": current_scene_count}
        if chunks and (last_end - current_start) < min_duration:
            chunks[-1]["end"] = remaining["end"]
            chunks[-1]["scene_count"] += remaining["scene_count"]
        else:
            chunks.append(remaining)

    logger.info(
        f"Grouped {len(scenes)} scenes into {len(chunks)} chunks "
        f"(target={target_duration}s, min={min_duration}s, "
        f"{len(protect)} protected ranges)"
    )
    return chunks


def compute_scene_density_hotspots(
    scenes: list[dict],
    window_sec: float = 30.0,
    step_sec: float = 5.0,
    min_threshold_cuts: int = 8,
    baseline_multiplier: float = 2.5,
    tighten: bool = True,
) -> list[dict]:
    """Find time windows with abnormally high scene boundary density.

    Ads typically have rapid cuts (many scene boundaries per unit time),
    while normal lecture/talk content has long takes.

    The threshold is adaptive: a hotspot must exceed BOTH an absolute
    minimum (`min_threshold_cuts`) and `baseline_multiplier` × the video's
    own median windowed-cut density.  This prevents animation / action
    content (where rapid cuts are the baseline) from producing giant
    spurious hotspots.

    When `tighten` is True, each hotspot is shrunk to the first/last cut in
    the dense region so the reported range matches the actual ad duration
    instead of the 30s scan window.
    """
    if len(scenes) < 2:
        return []

    cut_times = sorted(s["start"] for s in scenes)
    video_end = max(s["end"] for s in scenes)

    windowed_counts: list[int] = []
    t = 0.0
    while t + window_sec <= video_end:
        c = sum(1 for ct in cut_times if t <= ct < t + window_sec)
        windowed_counts.append(c)
        t += step_sec

    if not windowed_counts:
        return []

    sorted_counts = sorted(windowed_counts)
    mid = len(sorted_counts) // 2
    median = (
        sorted_counts[mid]
        if len(sorted_counts) % 2
        else (sorted_counts[mid - 1] + sorted_counts[mid]) / 2
    )
    adaptive_threshold = max(min_threshold_cuts, int(baseline_multiplier * median + 0.5))
    logger.info(
        f"Scene density: median={median:.1f} cuts/{window_sec:.0f}s, "
        f"threshold={adaptive_threshold} (min={min_threshold_cuts}, "
        f"{baseline_multiplier}×baseline={baseline_multiplier*median:.1f})"
    )

    raw_hotspots = []
    t = 0.0
    idx = 0
    while t + window_sec <= video_end:
        cuts_in_window = windowed_counts[idx]
        if cuts_in_window >= adaptive_threshold:
            raw_hotspots.append({
                "start": round(t, 2),
                "end": round(t + window_sec, 2),
                "cuts_in_window": cuts_in_window,
            })
        t += step_sec
        idx += 1

    if not raw_hotspots:
        logger.info("Scene density: no hotspots found")
        return []

    # Merge overlapping hotspots
    merged = [raw_hotspots[0].copy()]
    for hs in raw_hotspots[1:]:
        if hs["start"] <= merged[-1]["end"]:
            merged[-1]["end"] = max(merged[-1]["end"], hs["end"])
            merged[-1]["cuts_in_window"] = max(
                merged[-1]["cuts_in_window"], hs["cuts_in_window"]
            )
        else:
            merged.append(hs.copy())

    # Tighten each hotspot to its first/last actual cut
    if tighten:
        for m in merged:
            cuts_inside = [ct for ct in cut_times if m["start"] <= ct <= m["end"]]
            if len(cuts_inside) >= 2:
                # Use median inter-cut spacing to decide "dense" cluster
                # Fall back: use first and last cut as tight bounds.
                tight_start = max(0.0, cuts_inside[0] - 1.0)
                tight_end = min(video_end, cuts_inside[-1] + 2.0)
                m["start"] = round(tight_start, 2)
                m["end"] = round(tight_end, 2)

    for m in merged:
        m["hint"] = "high_scene_density"

    logger.info(
        f"Scene density: {len(merged)} hotspot(s) found "
        f"(window={window_sec}s, threshold={adaptive_threshold} cuts, tighten={tighten})"
    )
    return merged
