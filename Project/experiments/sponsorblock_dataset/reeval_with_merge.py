"""Re-evaluate ext_NNN with two corrections:

  1. Merge GT: SponsorBlock annotates sponsor / selfpromo / interaction as
     SEPARATE segments even when they're back-to-back. Our taxonomy treats
     all of these as `sponsorship`. Merge adjacent (gap < MERGE_GAP_S) sponsor-
     like GT segments before evaluation.

  2. Merge predictions: our v3 ad pipeline can output multiple sub-segments
     per single real ad (logo intro, demo, CTA, QR card). Merge adjacent
     same-type predictions (gap < MERGE_GAP_S) in segments.json.

Without these corrections, an analyzer that correctly sees ONE Incogni ad
and a SponsorBlock GT that has ONE Incogni span can both be right but score
F1=0 because pred is split into 6 fragments.

Reports: per-video F1 raw vs after-merge, plus aggregate.
"""
from __future__ import annotations

import json
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
GT_DIR = REPO.parent / "Project Material" / "video_info_external"
OUT_DIR = REPO / "analyzer_v3" / "output"

MERGE_GAP_S = 5.0   # segments within this gap are considered same physical block
IOU_THR = 0.7


def merge_intervals(spans: list[tuple[float, float]],
                     gap: float = MERGE_GAP_S) -> list[tuple[float, float]]:
    if not spans:
        return []
    sorted_spans = sorted(spans, key=lambda x: x[0])
    out = [sorted_spans[0]]
    for s, e in sorted_spans[1:]:
        ps, pe = out[-1]
        if s - pe <= gap:
            out[-1] = (ps, max(pe, e))
        else:
            out.append((s, e))
    return out


def iou(a: tuple[float, float], b: tuple[float, float]) -> float:
    inter = max(0.0, min(a[1], b[1]) - max(a[0], b[0]))
    union = max(a[1], b[1]) - min(a[0], b[0])
    return inter / union if union > 0 else 0.0


def eval_pairs(preds: list[tuple[float, float]], gts: list[tuple[float, float]],
                thr: float = IOU_THR) -> tuple[int, int, int, list[float]]:
    """Returns (TP, FP, FN, matched_iou_list). Greedy match: each GT consumed once."""
    matched_pred = set()
    matched_gt = set()
    matched_iou = []
    for i, p in enumerate(preds):
        best_j = -1; best_iou = 0.0
        for j, g in enumerate(gts):
            if j in matched_gt:
                continue
            v = iou(p, g)
            if v > best_iou:
                best_iou = v; best_j = j
        if best_j >= 0 and best_iou >= thr:
            matched_pred.add(i); matched_gt.add(best_j)
            matched_iou.append(best_iou)
    tp = len(matched_iou)
    fp = len(preds) - tp
    fn = len(gts) - tp
    return tp, fp, fn, matched_iou


def main():
    rows = []
    for vid_dir in sorted(OUT_DIR.glob("ext_*")):
        vid = vid_dir.name
        gt_p = GT_DIR / f"{vid}.json"
        if not gt_p.exists():
            continue
        seg_p = vid_dir / "segments.json"
        if not seg_p.exists():
            continue
        gt = json.loads(gt_p.read_text())
        segs = json.loads(seg_p.read_text())["segments"]

        # GT raw + merged
        gt_raw = [(a["final_video_ad_start_seconds"], a["final_video_ad_end_seconds"])
                  for a in gt.get("inserted_ads", [])]
        gt_merged = merge_intervals(gt_raw, MERGE_GAP_S)

        # Preds raw + merged (sponsorship type only)
        pred_raw = [(s["start"], s["end"])
                    for s in segs if s.get("type") == "sponsorship"]
        pred_merged = merge_intervals(pred_raw, MERGE_GAP_S)

        # 4 evals: (raw,raw), (raw,merged), (merged,raw), (merged,merged)
        cases = {
            "raw / raw":         (pred_raw, gt_raw),
            "raw / merged_gt":   (pred_raw, gt_merged),
            "merged / raw_gt":   (pred_merged, gt_raw),
            "merged / merged":   (pred_merged, gt_merged),
        }

        rows.append({"vid": vid,
                     "n_pred_raw": len(pred_raw),
                     "n_pred_merged": len(pred_merged),
                     "n_gt_raw": len(gt_raw),
                     "n_gt_merged": len(gt_merged),
                     "cases": {k: eval_pairs(p, g) for k, (p, g) in cases.items()}})

    # Print per-video
    print(f"\n{'video':<10}  {'P_raw':>5} {'P_mrg':>5}  {'G_raw':>5} {'G_mrg':>5}   "
          f"{'raw F1':>7}  {'mrg-pred F1':>11}  {'mrg-gt F1':>9}  {'both F1':>7}")
    print("-" * 90)
    agg = {k: [0, 0, 0] for k in ["raw / raw", "raw / merged_gt",
                                    "merged / raw_gt", "merged / merged"]}
    for r in rows:
        line = f"{r['vid']:<10}  {r['n_pred_raw']:>5} {r['n_pred_merged']:>5}  " \
               f"{r['n_gt_raw']:>5} {r['n_gt_merged']:>5}   "
        for k in ["raw / raw", "merged / raw_gt", "raw / merged_gt", "merged / merged"]:
            tp, fp, fn, _ = r["cases"][k]
            f1 = 2*tp / (2*tp + fp + fn) if (tp + fp + fn) else 0
            line += f"{f1:>{7 if k=='raw / raw' else 11 if k=='merged / raw_gt' else 9 if k=='raw / merged_gt' else 7}.3f}  "
            agg[k][0] += tp; agg[k][1] += fp; agg[k][2] += fn
        print(line)

    print("-" * 90)
    print(f"\nAggregate (sum across {len(rows)} videos):")
    for k in ["raw / raw", "merged / raw_gt", "raw / merged_gt", "merged / merged"]:
        tp, fp, fn = agg[k]
        f1 = 2*tp / (2*tp + fp + fn) if (tp + fp + fn) else 0
        print(f"  {k:<20}  TP={tp:>3}  FP={fp:>3}  FN={fn:>3}  F1={f1:.3f}")


if __name__ == "__main__":
    main()
