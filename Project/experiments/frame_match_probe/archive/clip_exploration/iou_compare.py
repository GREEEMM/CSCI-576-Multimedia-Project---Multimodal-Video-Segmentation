"""Measure TP boundary quality (IoU distribution) for the two detectors
at their best-F1 configuration."""
from __future__ import annotations
import json
import numpy as np
from pathlib import Path

import frame_match as FM
import self_match as SM

def iou(a, b):
    inter = max(0.0, min(a[1], b[1]) - max(a[0], b[0]))
    union = max(a[1], b[1]) - min(a[0], b[0])
    return inter / union if union > 0 else 0.0


def match_tp_iou(preds, gt):
    """Greedy best-IoU match, return list of per-TP IoU."""
    matched = set()
    tp_ious = []
    for p in preds:
        best_gi, best_iou = -1, 0.0
        for gi, g in enumerate(gt):
            if gi in matched:
                continue
            i = iou((p.t_start, p.t_end), g)
            if i > best_iou:
                best_iou, best_gi = i, gi
        if best_gi >= 0 and best_iou >= 0.3:
            matched.add(best_gi)
            tp_ious.append((best_iou, (p.t_start, p.t_end), gt[best_gi]))
    return tp_ious


def frame_match_run(dhash_max=8, contrast_min=80):
    videos = sorted(p.stem for p in FM.VIDEOS_DIR.glob("test_*.mp4"))
    all_ious = []
    for v in videos:
        bits, ts = FM.sample_hashes(FM.VIDEOS_DIR / f"{v}.mp4")
        H = FM.pairwise_hamming(bits)
        cands = FM.detect(H, ts, dhash_max=96, top_k=5)
        filt = FM.apply_filters(cands, dhash_max, contrast_min)
        kept = FM.dedup(filt)
        gt = FM.load_gt(v)
        all_ious.extend(match_tp_iou(kept, gt))
    return all_ious


def self_match_run(tiers=[(0.94, 0.3), (0.88, 0.4), (0.82, 0.45)]):
    videos = sorted(p.stem.removeprefix("clip_img_emb_")
                    for p in SM.EMB_DIR.glob("clip_img_emb_test_*.npz"))
    all_ious = []
    for v in videos:
        z = np.load(SM.EMB_DIR / f"clip_img_emb_{v}.npz")
        emb, ts = z["emb"], z["ts"]
        cands = SM.detect(emb, ts, tiers=tiers, mutual_best=True)
        kept = SM.dedup(cands)
        gt = SM.load_gt(v)
        all_ious.extend(match_tp_iou(kept, gt))
    return all_ious


def summarize(name, ious):
    vals = [i[0] for i in ious]
    if not vals:
        print(f"{name}: no TPs")
        return
    a = np.array(vals)
    print(f"{name}: n_TP={len(vals)}")
    print(f"  IoU  min={a.min():.2f}  5%={np.quantile(a,0.05):.2f}  "
          f"med={np.median(a):.2f}  mean={a.mean():.2f}  max={a.max():.2f}")
    # boundary errors
    print(f"  boundary drift (seconds):")
    start_err = [abs(p[0] - g[0]) for _, p, g in ious]
    end_err = [abs(p[1] - g[1]) for _, p, g in ious]
    print(f"    start: med={np.median(start_err):.1f}s "
          f"95%={np.quantile(start_err,0.95):.1f}s max={max(start_err):.1f}s")
    print(f"    end:   med={np.median(end_err):.1f}s "
          f"95%={np.quantile(end_err,0.95):.1f}s max={max(end_err):.1f}s")


if __name__ == "__main__":
    print("=== CLIP self_match best-F1 (R=0.97) ===")
    ious = self_match_run([(0.94, 0.3), (0.88, 0.4), (0.82, 0.45)])
    summarize("CLIP-bestF1", ious)
    print()
    print("=== CLIP self_match R=1.0 config ===")
    ious = self_match_run([(0.90, 0.20), (0.80, 0.35)])
    summarize("CLIP-R=1.0", ious)
    print()
    print("=== Frame match best-F1 (T=8, C=80) ===")
    ious = frame_match_run(dhash_max=8, contrast_min=80)
    summarize("FRAME-bestF1", ious)
    print()
    print("=== Frame match R=1.0 (T=96, C=40) ===")
    ious = frame_match_run(dhash_max=96, contrast_min=40)
    summarize("FRAME-R=1.0", ious)
