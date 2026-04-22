"""Test adding visual_outlier as a 9th signal to Layer 1 fusion.

Does NOT modify the production pipeline. Reads the 8 existing cached
signal tracks from output/<vid>.json, computes the visual_outlier track
from cached CLIP embeddings, then fuses all 9 with sweepable weights.

Reports Layer 1 metrics (P/R/F1 @ candidate level) for each weight
config. The key question is whether R stays at 1.00 (safety) and whether
test_003 becomes easier to handle.
"""
from __future__ import annotations
import json
from pathlib import Path
import numpy as np

from .config import GT_DIR, OUTPUT_DIR, Config
from .signals.base import SignalTrack
from .signals import visual_outlier
from .fusion import fuse, AdSegment
from .evaluate import evaluate

VIDS = ["test_001", "test_002", "test_003", "test_004", "test_005"]


def load_existing_tracks(vid: str) -> tuple[dict[str, SignalTrack], int]:
    d = json.loads((OUTPUT_DIR / f"{vid}.json").read_text())
    hop = d["hop_seconds"]
    tracks = {}
    for name, info in d["tracks"].items():
        conf = np.array(info["confidence"], dtype=np.float32)
        tracks[name] = SignalTrack(
            name=name, hop_seconds=hop, confidence=conf,
            events=[], meta=info.get("meta", {}),
        )
    return tracks, len(next(iter(tracks.values())).confidence)


def compute_vo_track(vid: str, cfg: Config) -> SignalTrack:
    from pathlib import Path
    video_path = Path(f"Project Material/videos_with_ads/{vid}.mp4")
    # Use repo-relative path — config.REPO_ROOT is three parents up
    from .config import VIDEOS_DIR
    return visual_outlier.extract(VIDEOS_DIR / f"{vid}.mp4", cfg)


def run_config(weights_override: dict, cfg_base: Config) -> dict:
    cfg = Config()
    cfg.fuse_threshold = cfg_base.fuse_threshold
    cfg.merge_gap_s = cfg_base.merge_gap_s
    cfg.min_segment_s = cfg_base.min_segment_s
    cfg.hop_seconds = cfg_base.hop_seconds
    cfg.weights = weights_override

    per_video = {}
    for vid in VIDS:
        tracks, _ = load_existing_tracks(vid)
        if "visual_outlier" in weights_override and weights_override["visual_outlier"] > 0:
            tracks["visual_outlier"] = compute_vo_track(vid, cfg)
        _, segs = fuse(tracks, cfg)
        rep = evaluate(segs, GT_DIR / f"{vid}.json")
        per_video[vid] = {
            "n_segs": len(segs), "P": rep.precision, "R": rep.recall,
            "F1": rep.f1, "mIoU": rep.mean_iou,
        }
    return per_video


def summarize(label: str, per_video: dict):
    P = np.mean([v["P"] for v in per_video.values()])
    R = np.mean([v["R"] for v in per_video.values()])
    F = np.mean([v["F1"] for v in per_video.values()])
    I = np.mean([v["mIoU"] for v in per_video.values()])
    N = sum(v["n_segs"] for v in per_video.values())
    print(f"{label:40s}  segs={N:>3d}  P={P:.2f} R={R:.2f} F1={F:.2f} mIoU={I:.2f}")
    per_v = "  ".join(f"{v}:R={per_video[v]['R']:.2f}" for v in VIDS)
    print(f"{'':40s}  {per_v}")


def main():
    base = Config()  # use production defaults
    print(f"Baseline config: fuse_thr={base.fuse_threshold}, "
          f"merge_gap={base.merge_gap_s}, min_seg={base.min_segment_s}")
    print()

    # Current 8-signal weights.
    W8 = {
        "scene_cuts": 0.20, "audio_loudness": 0.05, "black_frames": 0.15,
        "repetition": 0.00, "speech_music": 0.05,
        "encoding_discontinuity": 0.15, "ocr_text": 0.10, "clap_audio": 0.25,
    }

    # Run 8-signal baseline (no vo).
    r = run_config(W8, base)
    summarize("baseline (no vo)", r)
    print()

    # Add vo at several weights WITHOUT rebalancing others.
    for w_vo in [0.10, 0.15, 0.20, 0.25, 0.30]:
        w = dict(W8); w["visual_outlier"] = w_vo
        r = run_config(w, base)
        summarize(f"+vo w={w_vo:.2f} (unrebalanced)", r)
    print()

    # Add vo with proportional rebalancing (keep total weight constant).
    base_total = sum(W8.values())
    for w_vo in [0.10, 0.15, 0.20, 0.25]:
        scale = (base_total - w_vo) / base_total if w_vo < base_total else 0
        w = {k: v * scale for k, v in W8.items()}
        w["visual_outlier"] = w_vo
        r = run_config(w, base)
        summarize(f"+vo w={w_vo:.2f} (rebalanced)", r)
    print()

    # --- Stress test: threshold sweep (find min R=1.00 threshold) ---
    print("=== Stress: fuse_threshold sweep (R must stay 1.00) ===")
    for fuse_thr in [0.30, 0.35, 0.40, 0.45, 0.50]:
        base.fuse_threshold = fuse_thr
        r8 = run_config(W8, base)
        w9 = dict(W8); w9["visual_outlier"] = 0.20
        r9 = run_config(w9, base)
        def minR(r): return min(v["R"] for v in r.values())
        def meanF(r): return np.mean([v["F1"] for v in r.values()])
        def segs(r): return sum(v["n_segs"] for v in r.values())
        print(f"  thr={fuse_thr:.2f}  8sig: minR={minR(r8):.2f} F1={meanF(r8):.2f} segs={segs(r8):>3d}   "
              f"+vo0.20: minR={minR(r9):.2f} F1={meanF(r9):.2f} segs={segs(r9):>3d}")
    base.fuse_threshold = 0.30
    print()

    # --- Ablation: drop each signal, see if vo recovers R ---
    print("=== Ablation: drop one signal at a time (thr=0.30) ===")
    for ablated in W8.keys():
        W_abl = {k: v for k, v in W8.items() if k != ablated}
        r_abl = run_config(W_abl, base)
        W_abl_vo = dict(W_abl); W_abl_vo["visual_outlier"] = 0.20
        r_abl_vo = run_config(W_abl_vo, base)
        def minR(r): return min(v["R"] for v in r.values())
        print(f"  drop {ablated:25s}  minR={minR(r_abl):.2f}  +vo0.20: minR={minR(r_abl_vo):.2f}")


if __name__ == "__main__":
    main()
