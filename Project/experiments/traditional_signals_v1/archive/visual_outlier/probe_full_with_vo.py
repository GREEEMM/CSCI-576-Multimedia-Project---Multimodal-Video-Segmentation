"""End-to-end test: add visual_outlier to Layer 1, then run Layer 2 +
combined-score threshold. Compare final F1 to the snapshot baseline (0.81).
Non-destructive: doesn't modify config.py or rerank_clip.py.
"""
from __future__ import annotations
import json
from pathlib import Path
import numpy as np

from .config import GT_DIR, VIDEOS_DIR, Config
from .signals.base import SignalTrack
from .signals import visual_outlier
from .fusion import fuse
from .evaluate import evaluate, load_ground_truth
from .rerank_clip import (score_segment, classify, refine_boundaries,
                          _text_embeddings, OUTPUT_DIR)

VIDS = ["test_001", "test_002", "test_003", "test_004", "test_005"]


def load_tracks(vid, cfg, include_vo):
    d = json.loads((OUTPUT_DIR / f"{vid}.json").read_text())
    hop = d["hop_seconds"]
    tracks = {}
    for name, info in d["tracks"].items():
        conf = np.array(info["confidence"], dtype=np.float32)
        tracks[name] = SignalTrack(name=name, hop_seconds=hop, confidence=conf,
                                   events=[], meta={})
    if include_vo:
        tracks["visual_outlier"] = visual_outlier.extract(
            VIDEOS_DIR / f"{vid}.mp4", cfg)
    return tracks


def run(cfg_weights, include_vo, alpha=0.10, combined_thr=0.045):
    cfg = Config()
    cfg.weights = cfg_weights
    ad_emb, prog_emb = _text_embeddings()

    total_tp = 0; total_pred = 0; total_gt = 0
    per_video = {}
    for vid in VIDS:
        tracks = load_tracks(vid, cfg, include_vo)
        _, segs = fuse(tracks, cfg)

        # CLIP rerank
        cache = OUTPUT_DIR / f"clip_img_emb_{vid}.npz"
        data = np.load(cache)
        emb, ts = data["emb"], data["ts"]
        kept_after_drop = []
        for s in segs:
            sc = score_segment(emb, ts, s.start_s, s.end_s, ad_emb, prog_emb)
            label = classify(sc)
            if label == "drop" or sc["n_frames"] == 0:
                if label == "drop":
                    continue
                refined = (s.start_s, s.end_s)
            else:
                refined = refine_boundaries(sc, s.start_s, s.end_s)
            margin = sc.get("margin_mean", -999)
            combined = margin + alpha * s.score
            kept_after_drop.append((refined[0], refined[1], combined, s))

        # Apply combined threshold
        from .fusion import AdSegment
        preds = [AdSegment(a, b, s.score, s.contributions)
                 for (a, b, c, s) in kept_after_drop if c >= combined_thr]

        # Eval
        gt_file = GT_DIR / f"{vid}.json"
        rep = evaluate(preds, gt_file)
        per_video[vid] = rep
        total_tp += sum(1 for p in rep.per_ad if p["matched"])
        total_pred += len(preds)
        total_gt += len(rep.per_ad)

    mean_P = np.mean([r.precision for r in per_video.values()])
    mean_R = np.mean([r.recall for r in per_video.values()])
    mean_F = np.mean([r.f1 for r in per_video.values()])
    mean_I = np.mean([r.mean_iou for r in per_video.values()])
    return per_video, (mean_P, mean_R, mean_F, mean_I, total_tp, total_pred, total_gt)


W8 = {
    "scene_cuts": 0.20, "audio_loudness": 0.05, "black_frames": 0.15,
    "repetition": 0.00, "speech_music": 0.05,
    "encoding_discontinuity": 0.15, "ocr_text": 0.10, "clap_audio": 0.25,
}


def main():
    print("Comparing final pipeline (Layer 1 + 2 + combined_thr=0.045)\n")

    # Baseline: 8 signals, no vo
    per, (P, R, F, I, tp, pd, gt) = run(W8, include_vo=False)
    print(f"{'Baseline (8 sig, no vo)':40s}  P={P:.2f} R={R:.2f} F1={F:.2f} "
          f"mIoU={I:.2f}  TP={tp} pred={pd} gt={gt}")
    for v, r in per.items():
        print(f"  {v}: P={r.precision:.2f} R={r.recall:.2f} F1={r.f1:.2f}")

    # Sweep combined_thr for each vo config to find best F1
    print("\n=== Threshold sweep per config (alpha=0.10) ===")
    print(f"{'config':30s}  {'best_thr':>8s}  {'F1':>5s}  {'P':>5s}  {'R':>5s}  pred")
    base_total = sum(W8.values())
    # Baseline first
    best = (0, 0, 0, 0, 0)
    for thr in np.arange(0.020, 0.065, 0.003):
        _, (P, R, F, I, tp, pd, gt) = run(W8, include_vo=False, combined_thr=thr)
        if F > best[0]: best = (F, P, R, thr, pd)
    print(f"{'baseline (no vo)':30s}  {best[3]:>8.3f}  {best[0]:>5.2f}  "
          f"{best[1]:>5.2f}  {best[2]:>5.2f}  {best[4]}")

    for w_vo in [0.10, 0.15, 0.20, 0.25]:
        scale = (base_total - w_vo) / base_total
        W9 = {k: v * scale for k, v in W8.items()}
        W9["visual_outlier"] = w_vo
        best = (0, 0, 0, 0, 0)
        for thr in np.arange(0.020, 0.065, 0.003):
            _, (P, R, F, I, tp, pd, gt) = run(W9, include_vo=True, combined_thr=thr)
            if F > best[0]: best = (F, P, R, thr, pd)
        print(f"{'+vo w=' + f'{w_vo:.2f}' + ' rebalanced':30s}  "
              f"{best[3]:>8.3f}  {best[0]:>5.2f}  "
              f"{best[1]:>5.2f}  {best[2]:>5.2f}  {best[4]}")


if __name__ == "__main__":
    main()
