"""Evaluate player-oriented segmentation against ground truth.

The project goal is NOT strict ad detection — it is to drive a player that
skips `non-content` and plays `core-content`.  GT (video_info/*.json) only
tells us where inserted ads are; the rest of the timeline is the original
video which *may* still contain bumpers / fillers / transitions / recaps
that are legitimately skippable.

Metrics reported:
  1. Ad recall + per-ad IoU + boundary error
       — do we find every known inserted ad?
  2. Ad-skip frame accuracy
       — in "Skip Non-Content" mode, what fraction of GT ad seconds are
         covered by a predicted non-content segment?
  3. Core-content preservation
       — of all GT core-content (= original video minus ads), how much
         stays in our `core-content` label?  Low = over-aggressive skipping.
  4. Extra non-content breakdown
       — non-content seconds that fall outside GT ads, grouped by type.
         Reported as *informational*, not as false positives.
"""

import argparse
import json
import sys
from collections import defaultdict
from pathlib import Path


def _iou(a_start: float, a_end: float, b_start: float, b_end: float) -> float:
    inter = max(0.0, min(a_end, b_end) - max(a_start, b_start))
    union = (a_end - a_start) + (b_end - b_start) - inter
    return inter / union if union > 0 else 0.0


def _overlap(a_start: float, a_end: float, b_start: float, b_end: float) -> float:
    return max(0.0, min(a_end, b_end) - max(a_start, b_start))


def load_ground_truth(gt_path: str) -> dict:
    with open(gt_path) as f:
        data = json.load(f)

    ads = [
        {
            "ad_index": ad.get("ad_index"),
            "start": ad["final_video_ad_start_seconds"],
            "end": ad["final_video_ad_end_seconds"],
            "duration": ad.get("ad_duration_seconds"),
        }
        for ad in data.get("inserted_ads", [])
    ]
    total_duration = data.get("output_duration_seconds") or data.get(
        "original_video_duration_seconds"
    )
    if total_duration is None:
        raise ValueError(
            f"Ground-truth file {gt_path} is missing both "
            f"'output_duration_seconds' and 'original_video_duration_seconds'."
        )
    return {"ads": ads, "total_duration": float(total_duration)}


def load_segments(segments_path: str) -> list[dict]:
    with open(segments_path) as f:
        return json.load(f)


def evaluate(segments_path: str, gt_path: str, iou_threshold: float = 0.3) -> dict:
    gt = load_ground_truth(gt_path)
    gt_ads = gt["ads"]
    total_duration = gt["total_duration"]

    segments = load_segments(segments_path)
    noncontent = [s for s in segments if s.get("category") == "non-content"]

    # ── 1. Per-ad detection ──────────────────────────────────────────────
    ad_results = []
    for ad in gt_ads:
        # Best segment by IoU
        best = {"iou": 0.0, "seg": None}
        for seg in noncontent:
            iou = _iou(ad["start"], ad["end"], seg["start"], seg["end"])
            if iou > best["iou"]:
                best = {"iou": iou, "seg": seg}

        # For MISSED ads, also find the closest non-content by overlap
        # (might be a different segment than the best-IoU one if the best-IoU
        # is a tiny segment partially inside the ad).  Closest = max overlap.
        closest = {"overlap": 0.0, "seg": None}
        for seg in noncontent:
            ov = _overlap(ad["start"], ad["end"], seg["start"], seg["end"])
            if ov > closest["overlap"]:
                closest = {"overlap": ov, "seg": seg}

        detected = best["iou"] >= iou_threshold
        result = {
            "ad_index": ad["ad_index"],
            "gt_start": ad["start"],
            "gt_end": ad["end"],
            "gt_duration": round(ad["end"] - ad["start"], 2),
            "detected": detected,
            "best_iou": round(best["iou"], 4),
        }
        # Always populate matched_seg so the report can show the predicted
        # interval — for MISSED ads use the highest-overlap non-content if any.
        match_seg = best["seg"] if detected else closest["seg"]
        if match_seg is not None:
            result["matched_start"] = match_seg["start"]
            result["matched_end"] = match_seg["end"]
            result["matched_duration"] = round(match_seg["end"] - match_seg["start"], 2)
            result["matched_type"] = match_seg.get("type")
            result["matched_title"] = match_seg.get("title")
            # Signed deltas: + means predicted boundary is later than GT,
            #                – means earlier.
            result["delta_start"] = round(match_seg["start"] - ad["start"], 2)
            result["delta_end"] = round(match_seg["end"] - ad["end"], 2)
            # Backward-compatible absolute errors (used elsewhere)
            result["boundary_error_start"] = round(abs(result["delta_start"]), 2)
            result["boundary_error_end"] = round(abs(result["delta_end"]), 2)
        ad_results.append(result)

    detected_count = sum(1 for r in ad_results if r["detected"])
    ad_recall = detected_count / len(gt_ads) if gt_ads else 0.0
    detected_results = [r for r in ad_results if r["detected"]]
    # Boundary errors only meaningful for detected ads
    avg_boundary_start = (
        sum(r["boundary_error_start"] for r in detected_results) / len(detected_results)
        if detected_results else None
    )
    avg_boundary_end = (
        sum(r["boundary_error_end"] for r in detected_results) / len(detected_results)
        if detected_results else None
    )

    # ── 2. Frame-level skip / play accuracy ──────────────────────────────
    ad_total = sum(a["end"] - a["start"] for a in gt_ads)
    ad_covered_by_nc = sum(
        _overlap(a["start"], a["end"], s["start"], s["end"])
        for a in gt_ads for s in noncontent
    )
    ad_skip_rate = ad_covered_by_nc / ad_total if ad_total > 0 else 1.0

    core_total = total_duration - ad_total
    nc_outside_ads = 0.0
    for s in noncontent:
        dur = s["end"] - s["start"]
        inside = sum(_overlap(a["start"], a["end"], s["start"], s["end"]) for a in gt_ads)
        nc_outside_ads += max(0.0, dur - inside)
    core_preservation = (
        (core_total - nc_outside_ads) / core_total if core_total > 0 else 1.0
    )

    # ── 3. Extra non-content breakdown (informational) ───────────────────
    extra_by_type: dict[str, float] = defaultdict(float)
    extra_segments = []
    for s in noncontent:
        dur = s["end"] - s["start"]
        inside_ads = sum(_overlap(a["start"], a["end"], s["start"], s["end"]) for a in gt_ads)
        outside = dur - inside_ads
        if outside > 0.5:
            t = s.get("type", "unknown")
            extra_by_type[t] += outside
            extra_segments.append({
                "start": s["start"], "end": s["end"],
                "type": t, "title": s.get("title", ""),
                "seconds_outside_ads": round(outside, 2),
            })

    return {
        "iou_threshold": iou_threshold,
        "ground_truth_ads": len(gt_ads),
        "total_duration_sec": round(total_duration, 1),
        "ad_total_sec": round(ad_total, 1),
        "core_total_sec": round(core_total, 1),
        "predicted_noncontent_segments": len(noncontent),
        "ad_detection": {
            "recall": round(ad_recall, 4),
            "detected": detected_count,
            "missed": len(gt_ads) - detected_count,
            "avg_iou": round(
                sum(r["best_iou"] for r in ad_results) / len(ad_results), 4
            ) if ad_results else 0.0,
            "avg_boundary_error_start_sec":
                round(avg_boundary_start, 2) if avg_boundary_start is not None else None,
            "avg_boundary_error_end_sec":
                round(avg_boundary_end, 2) if avg_boundary_end is not None else None,
        },
        "skip_play_accuracy": {
            "ad_skip_rate": round(ad_skip_rate, 4),
            "core_preservation": round(core_preservation, 4),
            "extra_nc_seconds_outside_ads": round(nc_outside_ads, 1),
        },
        "per_ad_details": ad_results,
        "extra_noncontent_by_type_sec": {k: round(v, 1) for k, v in extra_by_type.items()},
        "extra_noncontent_segments": extra_segments,
    }


def print_report(result: dict) -> None:
    print("=" * 64)
    print("  PLAYER-ORIENTED SEGMENTATION REPORT")
    print("=" * 64)
    print(f"Video duration: {result['total_duration_sec']}s "
          f"(ads={result['ad_total_sec']}s, core={result['core_total_sec']}s)")
    print(f"Predicted non-content segments: {result['predicted_noncontent_segments']}")
    print()

    ad = result["ad_detection"]
    print("── Ad Detection ────────────────────────────────────────────")
    print(f"  Recall (IoU ≥ {result['iou_threshold']}): "
          f"{ad['recall']:.2%}  ({ad['detected']}/{ad['detected']+ad['missed']})")
    if ad["avg_boundary_error_start_sec"] is not None:
        print(f"  Avg boundary error (detected): "
              f"start={ad['avg_boundary_error_start_sec']:.1f}s, "
              f"end={ad['avg_boundary_error_end_sec']:.1f}s")
    print()

    skip = result["skip_play_accuracy"]
    print("── Skip / Play Accuracy ────────────────────────────────────")
    print(f"  Ad-skip rate         : {skip['ad_skip_rate']:.2%}  "
          f"(fraction of GT ad seconds covered by non-content)")
    print(f"  Core-preservation    : {skip['core_preservation']:.2%}  "
          f"(fraction of GT core seconds kept as core-content)")
    print(f"  Extra non-content    : {skip['extra_nc_seconds_outside_ads']}s "
          f"flagged outside GT ads (not necessarily wrong)")
    print()

    print("── Per-Ad Detail ───────────────────────────────────────────")
    for r in result["per_ad_details"]:
        tag = "DETECTED ✓" if r["detected"] else "MISSED ✗"
        print(f"  Ad {r['ad_index']}: {tag}  (IoU={r['best_iou']:.3f})")
        print(f"      GT   [{r['gt_start']:7.1f}s → {r['gt_end']:7.1f}s] "
              f"({r['gt_duration']:5.1f}s)")
        if "matched_start" in r:
            ds = f"{r['delta_start']:+.1f}"
            de = f"{r['delta_end']:+.1f}"
            type_label = r.get("matched_type") or "?"
            title = (r.get("matched_title") or "").strip()[:60]
            note = "" if r["detected"] else "  ← closest non-content (below IoU threshold)"
            print(f"      Pred [{r['matched_start']:7.1f}s → {r['matched_end']:7.1f}s] "
                  f"({r['matched_duration']:5.1f}s)  Δstart={ds:>5}s  Δend={de:>5}s")
            print(f"           {type_label}: \"{title}\"{note}")
        else:
            print(f"      Pred (no non-content segment overlaps this region)")
    print()

    if result["extra_noncontent_by_type_sec"]:
        print("── Extra Non-Content (outside GT ads, informational) ───────")
        for t, sec in sorted(result["extra_noncontent_by_type_sec"].items(),
                             key=lambda kv: -kv[1]):
            print(f"  {t:>12}: {sec:>6.1f}s")
        print()
        for seg in result["extra_noncontent_segments"]:
            print(f"    [{seg['start']:.1f}s - {seg['end']:.1f}s] "
                  f"{seg['type']} ({seg['seconds_outside_ads']}s outside) "
                  f"— \"{seg['title'][:50]}\"")
    print("=" * 64)


def main():
    parser = argparse.ArgumentParser(description="Player-oriented segmentation evaluation")
    parser.add_argument("--segments", required=True)
    parser.add_argument("--ground-truth", required=True)
    parser.add_argument("--iou-threshold", type=float, default=0.3)
    parser.add_argument("--json", action="store_true")
    args = parser.parse_args()

    result = evaluate(args.segments, args.ground_truth, args.iou_threshold)
    if args.json:
        print(json.dumps(result, indent=2))
    else:
        print_report(result)

    if result["ad_detection"]["recall"] < 0.67:
        sys.exit(1)


if __name__ == "__main__":
    main()
