"""TS-signal-extraction knobs. Kept separate from analyzer_v3/config.py so
that the signal extractors remain a self-contained subsystem."""
from dataclasses import dataclass, field


@dataclass
class Config:
    # Timeline resolution. Every signal resamples to this hop.
    hop_seconds: float = 1.0

    scene_cuts_window_s: float = 10.0
    loudness_window_s: float = 3.0
    silence_min_s: float = 0.2
    black_pixel_thresh: float = 0.1
    black_min_duration_s: float = 0.05
    repetition_phash_size: int = 16
    repetition_keyframe_hop_s: float = 2.0
    speech_music_vad_aggressiveness: int = 2

    weights: dict = field(default_factory=lambda: {
        # Original 7 (unchanged sums dominate normal videos)
        "scene_cuts": 0.20,
        "audio_loudness": 0.05,
        "black_frames": 0.15,
        "repetition": 0.00,
        "speech_music": 0.05,
        "encoding_discontinuity": 0.15,
        "clap_audio": 0.25,
        # v3 additions: video-adaptive novelty signals (see clip_novelty.py
        # / clap_novelty.py). Each weighted at 0.20 — strong enough to
        # promote candidates in animation/lecture-style videos where the
        # prompt-based signals collapse, but small enough that they can
        # never single-handedly fire a false segment in normal videos.
        "clip_novelty": 0.20,
        "clap_novelty": 0.20,
    })
    fuse_threshold: float = 0.30
    min_segment_s: float = 5.0
    merge_gap_s: float = 10.0

    # Novelty centroid trim fraction (drop the most-novel `frac` of
    # embeddings before re-meaning, so videos where ads occupy a noticeable
    # fraction don't bias the centroid toward the ads).
    novelty_centroid_trim_frac: float = 0.20
    # Floor for novelty-direct supplementary candidates: both clip_novelty
    # and clap_novelty must exceed this for a bin to count. Conservative
    # (0.15 = mild dual-signal evidence) so we don't fabricate candidates
    # in normal-fusion cases; the standard fused-threshold path still
    # owns most candidate generation.
    novelty_direct_min: float = 0.15
    # Tight merge-gap for novelty-direct path (vs the 10 s used by the
    # 7-signal fusion): just enough to bridge the alternate-bin scatter
    # gap from CLAP's 2 s hop, without bridging actual content boundaries.
    novelty_merge_gap_s: float = 3.0
    # Hard cap on novelty-direct candidate length to avoid bridging
    # multiple distinct novelty regions into one mega-candidate (e.g. ad +
    # post-ad noisy cartoon).
    novelty_max_candidate_s: float = 120.0

    # frame_match integration (Layer 1.5 boundary refine). Algorithm:
    # for each segment, pick the frame_match event with max IoU with it
    # (overlap, not containment). If IoU ≥ min_iou, replace the segment
    # boundaries with the intersection of segment × FM event. Refine only
    # TIGHTENS (never extends beyond the original fused span).
    frame_match_mode: str = "refine"      # "refine" | "boost" | "off"
    frame_match_boost: float = 0.0        # used only if mode == "boost"
    frame_match_min_iou: float = 0.50
    frame_match_min_dur_ratio: float = 0.40
