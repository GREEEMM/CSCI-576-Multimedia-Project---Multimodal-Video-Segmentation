"""Central config for the traditional-signals experiment."""
from dataclasses import dataclass, field
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[3]
MATERIAL = REPO_ROOT / "Project Material"
VIDEOS_DIR = MATERIAL / "videos_with_ads"
GT_DIR = MATERIAL / "video_info"
OUTPUT_DIR = Path(__file__).parent / "output"


@dataclass
class Config:
    # Timeline resolution. Every signal resamples to this hop.
    hop_seconds: float = 1.0

    # --- per-signal knobs (tune later) ---
    scene_cuts_window_s: float = 10.0     # sliding window for cut density
    loudness_window_s: float = 3.0        # short-term LUFS window
    silence_min_s: float = 0.2            # min silence gap to flag a boundary
    black_pixel_thresh: float = 0.1       # ffmpeg blackdetect pix_th
    black_min_duration_s: float = 0.05
    repetition_phash_size: int = 16       # dHash/pHash bits per axis
    repetition_keyframe_hop_s: float = 2.0
    speech_music_vad_aggressiveness: int = 2  # 0..3

    # --- fusion ---
    # Base weights identical to v1. frame_match is NOT in the weighted
    # mean — it's applied as an additive boost (see frame_match_boost).
    # Putting it in the mean would dilute other signals at bins where
    # frame_match is silent.
    weights: dict = field(default_factory=lambda: {
        "scene_cuts": 0.20,
        "audio_loudness": 0.05,
        "black_frames": 0.15,
        "repetition": 0.00,
        "speech_music": 0.05,
        "encoding_discontinuity": 0.15,
        "clap_audio": 0.25,
    })
    # frame_match integration mode:
    #   "boost"  — additive per-bin boost in fusion (can over-merge; off)
    #   "refine" — run v1 fusion unchanged, then USE frame_match to snap
    #              each candidate's boundaries to the best (t_i, t_j) pair
    #              inside its span. Preserves v1 detection, adds boundary
    #              precision. Frame_match signal is still extracted so its
    #              events can be read by the refine step.
    frame_match_mode: str = "refine"
    frame_match_boost: float = 0.0
    fuse_threshold: float = 0.30          # binarize fused track
    min_segment_s: float = 5.0            # drop segments shorter than this
    merge_gap_s: float = 10.0             # merge segments separated by < gap
