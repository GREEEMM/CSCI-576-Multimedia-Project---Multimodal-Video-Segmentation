"""Stage 2a — whole-video overview.

Sparse-sampled video preview + transcript summary → structured overview JSON
that downstream prompts inject as host-video context.
"""
from __future__ import annotations
import json
import logging
import subprocess
import time
from pathlib import Path

from .asr import get_transcript
from .config import Stage2Config, run_dir
from .prompts import OVERVIEW_PROMPT
from .vlm import call_vlm_video

logger = logging.getLogger(__name__)


_DEFAULT = {
    "video_type": "unknown",
    "main_topic": "Could not determine",
    "main_speakers": "unknown",
    "visual_style": "unknown",
    "expected_non_content": [],
    "topic_keywords": [],
}


def _load_transcript(video_id: str, duration: float | None = None) -> dict | None:
    """Own ASR cache-or-compute (mlx-whisper)."""
    try:
        return get_transcript(video_id, video_duration=duration)
    except Exception as e:
        logger.warning(f"[overview] transcript unavailable for {video_id}: {e}")
        return None


def _summarize_transcript(transcript: dict | None,
                            max_segments: int = 40) -> str:
    if not transcript:
        return "(no transcript available)"
    segs = [s for s in transcript.get("segments", [])
            if not s.get("hallucination")]
    if not segs:
        return "(no real speech detected)"
    if len(segs) <= max_segments:
        sampled = segs
    else:
        n_edge = min(8, max_segments // 4)
        n_mid = max_segments - 2 * n_edge
        head = segs[:n_edge]
        tail = segs[-n_edge:]
        mid_pool = segs[n_edge:-n_edge]
        step = max(1, len(mid_pool) // n_mid)
        mid = mid_pool[::step][:n_mid]
        sampled = head + mid + tail
    lines = [f"[{s['start']:.1f}s] {s['text'].strip()}" for s in sampled]
    gaps = transcript.get("asr_gaps", [])
    if gaps:
        lines.append("\nASR gaps (no speech — likely music/silence):")
        for g in gaps[:8]:
            lines.append(f"  [{g['start']:.1f}s-{g['end']:.1f}s] "
                          f"{g.get('reason', '')}")
    return "\n".join(lines)


def _make_preview(video_path: str, duration: float, out_path: Path,
                  cfg: Stage2Config) -> Path:
    """Build a low-fps preview clip of the whole video for the VLM."""
    out_path.parent.mkdir(parents=True, exist_ok=True)
    target_frames = min(cfg.overview_max_frames, max(30, int(duration / 20)))
    fps = round(target_frames / duration, 4) if duration > 0 else 0.1
    fps = min(fps, cfg.overview_fps_max)
    vf = (
        f"fps={fps},"
        "scale='min(360,iw)':'min(360,ih)':force_original_aspect_ratio=decrease,"
        "pad=ceil(iw/2)*2:ceil(ih/2)*2"
    )
    subprocess.run(
        [
            "ffmpeg", "-y", "-i", video_path,
            "-vf", vf, "-an",
            "-c:v", "libx264", "-preset", "ultrafast", "-crf", "35",
            str(out_path),
        ],
        check=True, capture_output=True, timeout=600,
    )
    return out_path


def generate_overview(video_path: str, video_id: str, duration: float,
                       run_dir_path: Path, cfg: Stage2Config) -> dict:
    t0 = time.time()
    transcript = _load_transcript(video_id, duration=duration)
    transcript_summary = _summarize_transcript(transcript)

    preview = run_dir_path / "overview_preview.mp4"
    _make_preview(video_path, duration, preview, cfg)

    user_text = (
        f"Video duration: {duration:.0f}s ({duration / 60:.1f} min).\n\n"
        f"Transcript summary:\n{transcript_summary}\n\n"
        f"Analyze this video and produce the overview JSON now."
    )

    parsed, raw, dt, tin = call_vlm_video(
        system_prompt=OVERVIEW_PROMPT,
        user_text=user_text,
        video_path=preview,
        max_pixels=360 * 360,
        fps=1.0,
        max_tokens=cfg.max_tokens_overview,
    )
    if parsed is None:
        logger.warning(f"[overview] parse failed; raw={raw[:200]!r}")
        parsed = dict(_DEFAULT)
    for k, v in _DEFAULT.items():
        parsed.setdefault(k, v)

    # Persist
    out_path = run_dir_path / "overview.json"
    out_path.write_text(json.dumps(parsed, indent=2, ensure_ascii=False))
    raw_path = run_dir_path / "overview.raw.txt"
    raw_path.write_text(raw)
    logger.info(
        f"[overview] {video_id}: {time.time() - t0:.1f}s "
        f"(VLM gen={dt:.1f}s, in={tin}tok); type={parsed['video_type']!r}")
    return parsed


def format_overview_block(overview: dict) -> str:
    """Compact, human-readable form for prompt injection."""
    lines = [
        f"  video_type     : {overview.get('video_type', 'unknown')}",
        f"  main_topic     : {overview.get('main_topic', 'unknown')}",
        f"  main_speakers  : {overview.get('main_speakers', 'unknown')}",
        f"  visual_style   : {overview.get('visual_style', 'unknown')}",
    ]
    enc = overview.get("expected_non_content") or []
    if enc:
        lines.append("  expected_non_content:")
        for item in enc[:5]:
            lines.append(f"    - {item}")
    kw = overview.get("topic_keywords") or []
    if kw:
        lines.append(f"  topic_keywords : [{', '.join(kw[:10])}]")
    return "\n".join(lines)
