"""Central config for analyzer_v3.

Single source of truth for paths, model IDs, thresholds. Originally vendored
from analyzer_v2; now a first-class v3 module — modify freely.

Paths:
- INPUT data lives in `Project Material/` (videos + GT, shared)
- v3-internal cache + output sit next to this file at `analyzer_v3/`
"""
from __future__ import annotations
import os
from dataclasses import dataclass, field
from pathlib import Path

# ─── Repo paths ───────────────────────────────────────────────────────────
# This file lives at: …/Project/analyzer_v3/config.py
#   parents[0] = …/analyzer_v3/      parents[1] = …/Project/
PROJECT_ROOT = Path(__file__).resolve().parents[1]   # …/Project
REPO_ROOT = PROJECT_ROOT.parent                      # …/Multimedia Project
MATERIAL = REPO_ROOT / "Project Material"

# Source video / GT directories. Resolution is "first match wins" via
# video_path() / gt_path() helpers below.
VIDEOS_DIRS = [
    MATERIAL / "videos_with_ads",            # teacher: test_001-005
    MATERIAL / "videos_with_ads_uploaded",   # Spring Boot frontend uploads (upload_NNNNN.mp4)
]
GT_DIRS = [
    MATERIAL / "video_info",
    MATERIAL / "video_info_uploaded",  # Spring Boot frontend writes empty stubs here
                                        # for user uploads so eval doesn't crash.
]
# Back-compat aliases (some places still import these names directly).
VIDEOS_DIR = VIDEOS_DIRS[0]
GT_DIR = GT_DIRS[0]

# v3 cache + output (next to this config file inside analyzer_v3/)
OUTPUT_DIR = Path(__file__).parent / "output"
_CACHE = Path(__file__).parent / "cache"
SHOTS_CACHE_DIR = _CACHE / "shots"
CLIP_EMB_CACHE_DIR = _CACHE / "clip_embeddings"
CLAP_EMB_CACHE_DIR = _CACHE / "clap_embeddings"
TRANSCRIPT_CACHE_DIR = _CACHE / "transcripts"
TS_COMPUTE_CACHE_DIR = _CACHE / "ts_signals"  # per-video fused + rerank output
FRAME_MATCH_CACHE_DIR = _CACHE / "frame_match_hashes"  # dHash bit cache

for _d in (OUTPUT_DIR, SHOTS_CACHE_DIR, CLIP_EMB_CACHE_DIR, CLAP_EMB_CACHE_DIR,
            TRANSCRIPT_CACHE_DIR, TS_COMPUTE_CACHE_DIR, FRAME_MATCH_CACHE_DIR):
    _d.mkdir(parents=True, exist_ok=True)

# ─── Model IDs ────────────────────────────────────────────────────────────
# Override via env var VLM_MODEL to swap quantization / size without
# editing this file. Frontend's quality selector plumbs the choice
# through here when spawning the analyzer subprocess.
#
# Default = 8B-Instruct-4bit. May 2026 sweep on dev (8 videos, cold) showed:
#   8B-4bit:  F1=0.911, 22 min total, 2x faster than 8B-6bit
#   8B-6bit:  F1=0.911, 44 min total
#   4B-4bit:  F1=0.841, 19 min total
# 8B-4bit pareto-dominates 8B-6bit (same F1, half the time). 4B-4bit is the
# "fast" option — sub-1% additional speedup vs 8B-4bit but loses 7 F1 points.
VLM_MODEL = os.environ.get(
    "VLM_MODEL",
    "mlx-community/Qwen3-VL-8B-Instruct-4bit",
)
CLIP_MODEL = "openai/clip-vit-base-patch32"


# ─── Per-stage knobs ──────────────────────────────────────────────────────

@dataclass
class Stage1Config:
    """Stage 1: which TS candidates we forward to Stage 2."""
    keep_decisions: tuple[str, ...] = ("ad", "sub")  # skip "drop"


@dataclass
class Stage2Config:
    """Stage 2: VLM adjudicator."""
    overview_max_frames: int = 60
    overview_fps_max: float = 1.0
    candidate_pad_seconds: float = 2.0
    candidate_clip_fps: float = 1.0
    candidate_clip_max_pixels: int = 360 * 360
    max_tokens_overview: int = 1024
    max_tokens_verdict: int = 512
    keep_threshold: float = 0.5      # VLM is_ad && conf>=0.5 → keep
    per_video_call_cap: int = 20     # if exceeded, rank by `combined` score
    # `_signal_score` reference values used by `_signal_reviewer_votes_ad`.
    # The unified threshold itself (UNIFIED_SIGNAL_THRESHOLD = 4.7) lives
    # in adjudicator.py, picked by LOO-CV on dev. These per-signal
    # references are the points at which each term contributes 1.0 to
    # the score (capped at 1.5x to prevent any one signal from dominating).
    novelty_score_ref: float = 0.20      # clip_novelty / clap_novelty reference
    sub_rescue_score_threshold: float = 1.2   # (scene_cuts + clap_audio) reference


@dataclass
class Config:
    stage1: Stage1Config = field(default_factory=Stage1Config)
    stage2: Stage2Config = field(default_factory=Stage2Config)
    # Stage 3 (CLIP-margin hysteresis boundary localizer) was removed on
    # Day 3 — Layer 1.5 frame_match refine in Stage 1 now produces the
    # tight boundaries Stage 3 was designed to achieve. See ITERATION_LOG.


def gt_path(video_id: str) -> Path:
    """Return the path to the GT JSON. Searches GT_DIRS in order; returns the
    first existing match. Falls back to GT_DIRS[0] if none found (so the
    caller can produce a useful "missing file" error)."""
    for d in GT_DIRS:
        p = d / f"{video_id}.json"
        if p.exists():
            return p
    return GT_DIRS[0] / f"{video_id}.json"


# Process-level overrides honored by video_path() before the VIDEOS_DIRS
# search. Set by run.py's main() when invoked with --video-path so the
# Spring Boot frontend can store uploads anywhere on disk (e.g. next to
# the jar) without coupling to VIDEOS_DIRS / `Project Material/`.
_VIDEO_PATH_OVERRIDES: dict[str, Path] = {}


def set_video_path_override(video_id: str, path: Path) -> None:
    """Frontend-mode hook: tell {@link video_path} where this video lives
    instead of searching VIDEOS_DIRS. Idempotent; calling again with the
    same video_id replaces the prior override."""
    _VIDEO_PATH_OVERRIDES[video_id] = path


def video_path(video_id: str) -> Path:
    """Return the path to the source .mp4. Honors process-level overrides
    first, then searches VIDEOS_DIRS in order."""
    override = _VIDEO_PATH_OVERRIDES.get(video_id)
    if override is not None:
        return override
    for d in VIDEOS_DIRS:
        p = d / f"{video_id}.mp4"
        if p.exists():
            return p
    return VIDEOS_DIRS[0] / f"{video_id}.mp4"


def run_dir(run_name: str) -> Path:
    p = OUTPUT_DIR / run_name
    p.mkdir(parents=True, exist_ok=True)
    return p
