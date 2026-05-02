"""Central config for analyzer_v3.

Single source of truth for paths, model IDs, thresholds. Originally vendored
from analyzer_v2; now a first-class v3 module — modify freely.

Paths:
- INPUT data lives in `Project Material/` (videos + GT, shared)
- v3-internal cache + output sit next to this file at `analyzer_v3/`
"""
from __future__ import annotations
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
VLM_MODEL = "lmstudio-community/Qwen3-VL-8B-Instruct-MLX-6bit"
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
    keep_threshold: float = 0.5      # is_ad && conf>=0.5 -> keep
    per_video_call_cap: int = 20     # if exceeded, rank by `combined` score
    # Multi-signal rescue (`_multi_signal_rescue`) — promote a sub
    # candidate even if VLM said is_ad=false, IF it is long enough AND
    # its combined audio + visual-cut TS evidence is strong.
    sub_rescue_min_duration: float = 30.0
    sub_rescue_score_threshold: float = 1.2   # scene_cuts + clap_audio
    # Dual-novelty rescue (`_dual_novelty_rescue`) — when CLIP novelty
    # AND CLAP novelty both fire strongly on a candidate, override VLM's
    # is_ad=false. Targets style-mismatched hosts (e.g. animation host
    # with live-action ad) where VLM systematically rejects ads as
    # "matches host visual style".
    fix_d_novelty_min: float = 0.20      # both clip_novelty and clap_novelty
                                          # contribution mean must exceed this
    fix_d_min_duration: float = 20.0     # short = high false-positive risk
    # Near-miss combined rescue (`_near_miss_combined_rescue`) — looser
    # duration cutoff than _multi_signal_rescue (25s vs 30s), but additionally
    # requires novelty to confirm. Catches ads at the 25-30s boundary where
    # fused signals AND novelty both agree but the longer multi-signal
    # rescue misses by a few seconds.
    sub_rescue_combined_min_duration: float = 25.0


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


def video_path(video_id: str) -> Path:
    """Return the path to the source .mp4. Searches VIDEOS_DIRS in order."""
    for d in VIDEOS_DIRS:
        p = d / f"{video_id}.mp4"
        if p.exists():
            return p
    return VIDEOS_DIRS[0] / f"{video_id}.mp4"


def run_dir(run_name: str) -> Path:
    p = OUTPUT_DIR / run_name
    p.mkdir(parents=True, exist_ok=True)
    return p
