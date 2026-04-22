"""Diagnose IoU error composition for ad predictions.

For every GT ad, find the best-matching predicted non-content segment, then:
  - Δstart, Δend (signed), |Δstart|, |Δend|
  - IoU, GT length, pred length
  - distance from pred_start / pred_end to nearest shot boundary
  - distance from GT_start  / GT_end  to nearest shot boundary
  - "snap headroom": would snapping pred boundaries to the nearest shot
    boundary within ±5s improve IoU? By how much?

Usage (run from Project/ so the relative paths resolve):
    .venv/bin/python analyzer_v2/diagnostics/diagnose_iou.py \
        --runs analyzer_v1/output \
        --run-suffix _v2 \
        --gt-dir "../Project Material/video_info"

The script is format-agnostic on segments.json: it picks any element whose
"category" == "non-content" as an ad prediction. Any pipeline that writes
the same schema (start / end / category / title) is diagnose-able.
"""
from __future__ import annotations
import argparse
import json
from pathlib import Path
from statistics import mean, median


def iou(a0, a1, b0, b1):
    inter = max(0.0, min(a1, b1) - max(a0, b0))
    union = (a1 - a0) + (b1 - b0) - inter
    return inter / union if union > 0 else 0.0


def nearest_shot(t, shot_boundaries):
    best = min(shot_boundaries, key=lambda b: abs(b - t))
    return best, abs(best - t)


def nearest_shot_within(t, shot_boundaries, radius):
    cands = [b for b in shot_boundaries if abs(b - t) <= radius]
    if not cands:
        return None, None
    best = min(cands, key=lambda b: abs(b - t))
    return best, abs(best - t)


def load_shots(scenes_json_path):
    scenes = json.load(open(scenes_json_path))
    bounds = {0.0}
    for s in scenes:
        bounds.add(round(float(s["start"]), 3))
        bounds.add(round(float(s["end"]), 3))
    return sorted(bounds)


def match_and_diagnose(gt_ads, pred_segs, shots, snap_radius=5.0):
    """Match each GT ad to best-overlapping prediction; report per-ad stats."""
    non_content = [s for s in pred_segs if s.get("category") == "non-content"]
    rows = []
    used = set()
    for g in gt_ads:
        gs, ge = g["final_video_ad_start_seconds"], g["final_video_ad_end_seconds"]
        best_i, best_iou = -1, -1.0
        for i, p in enumerate(non_content):
            if i in used:
                continue
            s = iou(gs, ge, p["start"], p["end"])
            if s > best_iou:
                best_iou, best_i = s, i
        if best_i < 0 or best_iou <= 0:
            rows.append({
                "gt": [round(gs, 2), round(ge, 2)],
                "gt_len": round(ge - gs, 2),
                "match": None,
                "iou": 0.0,
            })
            continue
        used.add(best_i)
        p = non_content[best_i]
        ps, pe = p["start"], p["end"]

        _, gs_shot_d = nearest_shot(gs, shots)
        _, ge_shot_d = nearest_shot(ge, shots)
        _, ps_shot_d = nearest_shot(ps, shots)
        _, pe_shot_d = nearest_shot(pe, shots)

        # snap headroom: find shot nearest pred boundary WITHIN snap_radius that
        # is closer to GT than the current pred boundary
        snap_s = ps
        snap_candidates = [b for b in shots if abs(b - ps) <= snap_radius]
        for b in snap_candidates:
            if abs(b - gs) < abs(snap_s - gs):
                snap_s = b
        snap_e = pe
        snap_candidates = [b for b in shots if abs(b - pe) <= snap_radius]
        for b in snap_candidates:
            if abs(b - ge) < abs(snap_e - ge):
                snap_e = b
        snap_iou = iou(gs, ge, snap_s, snap_e)

        # "oracle snap": the BEST shot within snap_radius of each pred boundary
        # even if moving the boundary farther from the current pred — this
        # caps what shot-snap alone can do
        candidate_s = [ps] + [b for b in shots if abs(b - ps) <= snap_radius]
        candidate_e = [pe] + [b for b in shots if abs(b - pe) <= snap_radius]
        best_oracle_iou = max(
            iou(gs, ge, ss, ee) for ss in candidate_s for ee in candidate_e
            if ee > ss
        )

        rows.append({
            "gt": [round(gs, 2), round(ge, 2)],
            "gt_len": round(ge - gs, 2),
            "pred": [round(ps, 2), round(pe, 2)],
            "pred_len": round(pe - ps, 2),
            "iou": round(best_iou, 3),
            "delta_start": round(ps - gs, 2),
            "delta_end": round(pe - ge, 2),
            "gt_start_to_shot": round(gs_shot_d, 2),
            "gt_end_to_shot": round(ge_shot_d, 2),
            "pred_start_to_shot": round(ps_shot_d, 2),
            "pred_end_to_shot": round(pe_shot_d, 2),
            "iou_after_snap": round(snap_iou, 3),
            "iou_oracle_snap": round(best_oracle_iou, 3),
            "brand_title": p.get("title", ""),
        })
    return rows


def summarize(all_rows):
    matched = [r for r in all_rows if r.get("match") is not False and r.get("iou", 0) > 0]
    print("\n=== Aggregate ===")
    print(f"total GT ads: {len(all_rows)}")
    print(f"matched (IoU>0): {len(matched)}")
    missed = [r for r in all_rows if r.get("iou", 0) == 0]
    print(f"MISSED: {len(missed)}")

    if not matched:
        return

    ious = [r["iou"] for r in matched]
    snap_ious = [r["iou_after_snap"] for r in matched]
    oracle_ious = [r["iou_oracle_snap"] for r in matched]
    print(f"\nIoU:          mean={mean(ious):.3f}  median={median(ious):.3f}  "
          f"min={min(ious):.3f}  max={max(ious):.3f}")
    print(f"IoU snap:     mean={mean(snap_ious):.3f}  "
          f"median={median(snap_ious):.3f}")
    print(f"IoU oracle:   mean={mean(oracle_ious):.3f}  "
          f"median={median(oracle_ious):.3f}")
    print(f"  mean gain (snap vs raw):  "
          f"Δ={mean(snap_ious) - mean(ious):+.3f}")
    print(f"  mean gain (oracle vs raw): "
          f"Δ={mean(oracle_ious) - mean(ious):+.3f}")

    ds = [r["delta_start"] for r in matched]
    de = [r["delta_end"] for r in matched]
    print(f"\nΔstart (signed, sec):  mean={mean(ds):+.2f}  "
          f"median={median(ds):+.2f}  "
          f"min={min(ds):+.2f}  max={max(ds):+.2f}")
    print(f"Δend   (signed, sec):  mean={mean(de):+.2f}  "
          f"median={median(de):+.2f}  "
          f"min={min(de):+.2f}  max={max(de):+.2f}")

    gtss = [r["gt_start_to_shot"] for r in matched]
    gees = [r["gt_end_to_shot"] for r in matched]
    print(f"\ndist(GT_start → nearest shot): mean={mean(gtss):.2f}s  "
          f"median={median(gtss):.2f}s  max={max(gtss):.2f}s")
    print(f"dist(GT_end   → nearest shot): mean={mean(gees):.2f}s  "
          f"median={median(gees):.2f}s  max={max(gees):.2f}s")

    # Error-class histogram
    close_err_both = sum(1 for r in matched
                          if abs(r["delta_start"]) <= 3 and abs(r["delta_end"]) <= 3)
    close_err_one = sum(1 for r in matched
                        if (abs(r["delta_start"]) <= 3) ^ (abs(r["delta_end"]) <= 3))
    big_err = sum(1 for r in matched
                  if abs(r["delta_start"]) > 10 or abs(r["delta_end"]) > 10)
    print(f"\nError class (by |Δ|):")
    print(f"  both ends ≤ 3s off (snap candidates): {close_err_both}")
    print(f"  exactly one end ≤ 3s off:             {close_err_one}")
    print(f"  one or both ends > 10s off:           {big_err}")

    # GT-on-shot-boundary analysis
    on_shot = sum(1 for r in matched if r["gt_start_to_shot"] <= 1.0
                                    and r["gt_end_to_shot"] <= 1.0)
    print(f"\nGT ads with BOTH boundaries within 1s of a shot cut: "
          f"{on_shot}/{len(matched)}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", default="analyzer_v1/output",
                    help="directory containing per-video run folders")
    ap.add_argument("--run-suffix", default="_v2",
                    help="suffix after test_xxx (e.g. _v2)")
    ap.add_argument("--gt-dir", default="../Project Material/video_info")
    ap.add_argument("--snap-radius", type=float, default=5.0)
    args = ap.parse_args()

    runs_dir = Path(args.runs)
    gt_dir = Path(args.gt_dir)

    all_rows = []
    for i in range(1, 10):
        name = f"test_{i:03d}"
        run_dir = runs_dir / f"{name}{args.run_suffix}"
        gt_file = gt_dir / f"{name}.json"
        seg_file = run_dir / "segments.json"
        scenes_file = run_dir / "scenes.json"
        if not seg_file.exists() or not scenes_file.exists() or not gt_file.exists():
            print(f"skip {name} (missing files)")
            continue
        gt = json.load(open(gt_file))
        segs = json.load(open(seg_file))
        shots = load_shots(scenes_file)

        rows = match_and_diagnose(gt["inserted_ads"], segs, shots,
                                   snap_radius=args.snap_radius)
        print(f"\n--- {name} (duration {gt.get('output_duration_seconds', '?')}s, "
              f"{len(shots)} shot bounds, {len(gt['inserted_ads'])} GT ads) ---")
        for r in rows:
            if r["iou"] == 0:
                print(f"  GT {r['gt']} len={r['gt_len']}s  MISSED")
            else:
                print(f"  GT {r['gt']} len={r['gt_len']}s → PRED {r['pred']} "
                      f"IoU={r['iou']} Δs={r['delta_start']:+} Δe={r['delta_end']:+} "
                      f"(snap→{r['iou_after_snap']}, oracle→{r['iou_oracle_snap']}) "
                      f"gtshot_s={r['gt_start_to_shot']} gtshot_e={r['gt_end_to_shot']}")
        all_rows.extend(rows)

    summarize(all_rows)


if __name__ == "__main__":
    main()
