"""analyzer_v3 — per-type IoU evaluator.

Reads:
  - segments.json         (predictions, v3 schema)
  - video_info json       (GT: inserted_ads + non_content_segments)

Computes per-type Precision/Recall/F1 with greedy IoU matching.
Also validates that segments form a partition of [0, duration].

Usage:
    python -m analyzer_v3.eval \
        --pred analyzer_v3/output/test_010/segments.json \
        --gt   "Project Material/video_info/test_010.json" \
        [--out analyzer_v3/output/test_010/eval.json]

Per-type IoU thresholds (from PLAN §1):
  sponsorship   : 0.7  (hard target, unchanged from v2)
  intro/outro   : 0.5  (eyeball GT precision)
  silence_black : 0.95 (frame-accurate synthetic GT)
  repetition    : 0.9  (synthetic GT, allows minor re-encode drift)
"""
from __future__ import annotations

import argparse
import json
from dataclasses import dataclass, field
from pathlib import Path

# Default IoU thresholds per type (PLAN §1).
# silence_black at 0.95 is achievable now that synth.py post-measures actual
# black positions via blackdetect (eliminating the prior 30-160ms re-encoding
# drift). repetition stays at 0.9 — pHash sampling at 1fps gives ~1s grain.
DEFAULT_IOU_THRESH = {
    "sponsorship":   0.7,
    "intro":         0.5,
    "outro":         0.5,
    "silence_black": 0.95,
    "repetition":    0.9,
}


@dataclass
class Segment:
    start: float
    end: float
    type: str
    title: str = ""
    confidence: float = 0.0
    ref_start: float | None = None  # repetition GT only
    ref_end: float | None = None

    @property
    def duration(self) -> float:
        return self.end - self.start


def iou(a: Segment, b: Segment) -> float:
    inter = max(0.0, min(a.end, b.end) - max(a.start, b.start))
    union = max(a.end, b.end) - min(a.start, b.start)
    return inter / union if union > 0 else 0.0


def greedy_match(preds: list[Segment], gts: list[Segment],
                  iou_thresh: float) -> tuple[list[tuple[int, int, float]],
                                                set[int], set[int]]:
    """Sort all (pred, gt) pairs by IoU desc; greedily pair them above thresh.
    Returns (matches, unmatched_pred_idx, unmatched_gt_idx)."""
    pairs = []
    for pi, p in enumerate(preds):
        for gi, g in enumerate(gts):
            v = iou(p, g)
            if v >= iou_thresh:
                pairs.append((v, pi, gi))
    pairs.sort(reverse=True)
    used_p, used_g = set(), set()
    matches = []
    for v, pi, gi in pairs:
        if pi in used_p or gi in used_g:
            continue
        matches.append((pi, gi, v))
        used_p.add(pi)
        used_g.add(gi)
    unmatched_p = set(range(len(preds))) - used_p
    unmatched_g = set(range(len(gts))) - used_g
    return matches, unmatched_p, unmatched_g


def parse_predictions(path: Path) -> tuple[list[Segment], float]:
    """Read v3 segments.json. Returns (segments, duration)."""
    data = json.loads(path.read_text())
    segs = []
    for s in data["segments"]:
        segs.append(Segment(
            start=float(s["start"]), end=float(s["end"]),
            type=str(s["type"]),
            title=str(s.get("title", "")),
            confidence=float(s.get("confidence", 0.0)),
        ))
    return segs, float(data.get("duration", 0.0))


def parse_gt(path: Path, duration_hint: float = 0.0) -> tuple[
    dict[str, list[Segment]], float]:
    """Read video_info.json. Returns ({type: [Segment]}, duration).

    Two GT schemas supported:

    NEW (test_006+ format):
      - inserted_segments[]   {segment_type, final_video_start_seconds, final_video_end_seconds, segment_filename}
      - natural_segments[]    {type ∈ {intro, outro, self_promotion, ...}, start, end}

    OLD (test_001-005 original format):
      - inserted_ads[]            {final_video_ad_start_seconds, final_video_ad_end_seconds, ad_brand}
      - non_content_segments[]    {type, start, end, source, ref_start?, ref_end?}

    Both new `segment_type=ad` and old `inserted_ads` map to "sponsorship".
    `natural_segments.type=self_promotion` also maps to "sponsorship" since the
    analyzer doesn't distinguish self-promo from external ads.
    'chapter' has no GT (user-evaluated); not returned.
    """
    data = json.loads(path.read_text())
    by_type: dict[str, list[Segment]] = {}

    # NEW schema: inserted_segments
    for seg in data.get("inserted_segments", []):
        st = seg.get("segment_type", "ad")
        if st == "ad":
            ui_type = "sponsorship"
        else:
            ui_type = st  # e.g., 'silence_black', 'repetition' if added later
        by_type.setdefault(ui_type, []).append(Segment(
            start=float(seg["final_video_start_seconds"]),
            end=float(seg["final_video_end_seconds"]),
            type=ui_type,
            title=str(seg.get("segment_filename", st)),
        ))

    # NEW schema: natural_segments (intro / outro / self_promotion)
    for nat in data.get("natural_segments", []):
        nt = str(nat.get("type", ""))
        ui_type = "sponsorship" if nt == "self_promotion" else nt
        if not ui_type:
            continue
        by_type.setdefault(ui_type, []).append(Segment(
            start=float(nat["start"]), end=float(nat["end"]),
            type=ui_type,
            title=nt,
        ))

    # OLD schema: inserted_ads
    for ad in data.get("inserted_ads", []):
        by_type.setdefault("sponsorship", []).append(Segment(
            start=float(ad["final_video_ad_start_seconds"]),
            end=float(ad["final_video_ad_end_seconds"]),
            type="sponsorship",
            title=ad.get("ad_brand", ad.get("ad_filename", "ad")),
        ))

    # OLD schema: non_content_segments (intro/outro/silence_black/repetition)
    for nc in data.get("non_content_segments", []):
        seg = Segment(
            start=float(nc["start"]), end=float(nc["end"]),
            type=str(nc["type"]),
            title=str(nc.get("source", "")),
            ref_start=nc.get("ref_start"),
            ref_end=nc.get("ref_end"),
        )
        by_type.setdefault(nc["type"], []).append(seg)

    duration = float(data.get("output_duration_seconds", duration_hint))
    return by_type, duration


def partition_check(segs: list[Segment], duration: float) -> dict:
    """Verify segments cover [0, duration] with no overlap and no gap."""
    if not segs:
        return {"covered_seconds": 0.0, "total_seconds": duration,
                "gap_count": 0 if duration == 0 else 1, "overlap_count": 0,
                "ok": False, "issues": ["no segments"]}
    s = sorted(segs, key=lambda x: x.start)
    issues = []
    gap_count = 0
    overlap_count = 0
    if s[0].start > 0.05:
        issues.append(f"first segment starts at {s[0].start:.3f}, not 0")
        gap_count += 1
    for prev, cur in zip(s, s[1:]):
        d = cur.start - prev.end
        if d > 0.05:
            issues.append(f"gap [{prev.end:.3f}, {cur.start:.3f}] ({d:.3f}s)")
            gap_count += 1
        elif d < -0.05:
            issues.append(f"overlap [{cur.start:.3f}, {prev.end:.3f}] "
                          f"({-d:.3f}s) between types {prev.type}/{cur.type}")
            overlap_count += 1
    if duration > 0 and abs(s[-1].end - duration) > 0.5:
        issues.append(f"last segment ends at {s[-1].end:.3f}, "
                      f"duration is {duration:.3f}")
        if s[-1].end < duration:
            gap_count += 1
    covered = sum(seg.duration for seg in s)
    return {
        "covered_seconds": round(covered, 3),
        "total_seconds": round(duration, 3),
        "gap_count": gap_count,
        "overlap_count": overlap_count,
        "ok": gap_count == 0 and overlap_count == 0,
        "issues": issues,
    }


def evaluate(pred_path: Path, gt_path: Path,
              iou_thresh: dict[str, float] | None = None) -> dict:
    iou_thresh = {**DEFAULT_IOU_THRESH, **(iou_thresh or {})}
    pred_all, pred_dur = parse_predictions(pred_path)
    gt_by_type, gt_dur = parse_gt(gt_path, duration_hint=pred_dur)

    by_type_eval = {}
    for typ, gts in gt_by_type.items():
        preds = [p for p in pred_all if p.type == typ]
        thresh = iou_thresh.get(typ, 0.5)
        matches, unp, ung = greedy_match(preds, gts, thresh)
        tp = len(matches)
        fp = len(unp)
        fn = len(ung)
        precision = tp / (tp + fp) if (tp + fp) else 0.0
        recall = tp / (tp + fn) if (tp + fn) else 0.0
        f1 = 2 * precision * recall / (precision + recall) if (precision + recall) else 0.0
        matched_iou = sorted([round(v, 3) for _, _, v in matches], reverse=True)
        by_type_eval[typ] = {
            "iou_thresh": thresh,
            "n_pred": len(preds),
            "n_gt": len(gts),
            "TP": tp, "FP": fp, "FN": fn,
            "P": round(precision, 4), "R": round(recall, 4),
            "F1": round(f1, 4),
            "matched_iou": matched_iou,
            "unmatched_pred": [{"start": preds[i].start, "end": preds[i].end,
                                "title": preds[i].title} for i in sorted(unp)],
            "unmatched_gt": [{"start": gts[i].start, "end": gts[i].end,
                              "title": gts[i].title} for i in sorted(ung)],
        }

    # Also report any predicted types that have no GT (e.g., predicted
    # `repetition` on a video without GT repetitions → all FP)
    pred_types = {p.type for p in pred_all}
    gt_types = set(gt_by_type.keys())
    for ptype in pred_types - gt_types - {"chapter"}:
        preds = [p for p in pred_all if p.type == ptype]
        by_type_eval[ptype] = {
            "iou_thresh": iou_thresh.get(ptype, 0.5),
            "n_pred": len(preds), "n_gt": 0,
            "TP": 0, "FP": len(preds), "FN": 0,
            "P": 0.0, "R": float("nan"), "F1": 0.0,
            "matched_iou": [],
            "unmatched_pred": [{"start": p.start, "end": p.end,
                                "title": p.title} for p in preds],
            "unmatched_gt": [],
            "note": "predicted type has no GT in this video",
        }

    chapter_count = sum(1 for p in pred_all if p.type == "chapter")
    return {
        "video_id": pred_path.parent.name,
        "by_type": by_type_eval,
        "partition_check": partition_check(pred_all, pred_dur or gt_dur),
        "chapter_count": chapter_count,
        "pred_path": str(pred_path),
        "gt_path": str(gt_path),
    }


def print_report(report: dict):
    print(f"\n=== eval: {report['video_id']} ===")
    print(f"  pred: {report['pred_path']}")
    print(f"  gt:   {report['gt_path']}")
    print(f"\n  per-type:")
    print(f"  {'type':<14} {'thr':>5} {'P':>6} {'R':>6} {'F1':>6} "
          f"{'TP':>3} {'FP':>3} {'FN':>3}  IoUs")
    for typ, r in report["by_type"].items():
        ious = ",".join(f"{v:.2f}" for v in r["matched_iou"])
        print(f"  {typ:<14} {r['iou_thresh']:>5.2f} "
              f"{r['P']:>6.3f} {r['R']:>6.3f} {r['F1']:>6.3f} "
              f"{r['TP']:>3} {r['FP']:>3} {r['FN']:>3}  [{ious}]")
    pc = report["partition_check"]
    print(f"\n  partition: covered={pc['covered_seconds']:.2f}s / "
          f"total={pc['total_seconds']:.2f}s, "
          f"gaps={pc['gap_count']}, overlaps={pc['overlap_count']}, "
          f"ok={pc['ok']}")
    if pc["issues"]:
        for iss in pc["issues"][:5]:
            print(f"    - {iss}")
    print(f"  chapters: {report['chapter_count']}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--pred", type=Path, required=True)
    ap.add_argument("--gt", type=Path, required=True)
    ap.add_argument("--out", type=Path, default=None)
    args = ap.parse_args()
    report = evaluate(args.pred, args.gt)
    print_report(report)
    if args.out:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(json.dumps(report, indent=2))
        print(f"\n  saved: {args.out}")


if __name__ == "__main__":
    main()
