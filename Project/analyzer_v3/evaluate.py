"""Ad-detection metrics for analyzer_v2.

Self-contained — does NOT import from analyzer_v1. Computes:
  - Per-ad recall + IoU + signed Δstart, Δend
  - Aggregate Precision / Recall / F1 at IoU≥thr
  - Δend bias (the diagnose_iou.py headline metric)
  - Ad-skip frame coverage (fraction of GT-ad seconds we covered)
  - Core-preservation (fraction of GT-non-ad seconds we left as core)
"""
from __future__ import annotations
import json
from dataclasses import dataclass, field, asdict
from pathlib import Path
from statistics import mean, median


def _iou(a0, a1, b0, b1) -> float:
    inter = max(0.0, min(a1, b1) - max(a0, b0))
    union = (a1 - a0) + (b1 - b0) - inter
    return inter / union if union > 0 else 0.0


def _overlap(a0, a1, b0, b1) -> float:
    return max(0.0, min(a1, b1) - max(a0, b0))


@dataclass
class AdMatch:
    gt_index: int
    gt: tuple[float, float]
    pred: tuple[float, float] | None
    iou: float = 0.0
    delta_start: float = 0.0
    delta_end: float = 0.0
    pred_brand: str = ""


@dataclass
class EvalReport:
    video_id: str
    duration: float
    n_gt: int
    n_pred: int
    tp: int
    fp: int
    fn: int
    precision: float
    recall: float
    f1: float
    iou_threshold: float
    matches: list[dict] = field(default_factory=list)
    false_positives: list[dict] = field(default_factory=list)
    iou_mean: float = 0.0
    iou_median: float = 0.0
    delta_end_median: float = 0.0
    delta_start_median: float = 0.0
    ad_skip: float = 0.0
    core_preservation: float = 0.0

    def to_dict(self) -> dict:
        return asdict(self)


def load_gt_ads(gt_path: str | Path) -> tuple[list[dict], float]:
    data = json.loads(Path(gt_path).read_text())
    ads = [
        {"start": float(a["final_video_ad_start_seconds"]),
         "end": float(a["final_video_ad_end_seconds"])}
        for a in data.get("inserted_ads", [])
    ]
    duration = float(data.get("output_duration_seconds")
                      or data.get("original_video_duration_seconds")
                      or 0.0)
    return ads, duration


def evaluate(
    pred_ads: list[dict],   # each {start, end, brand_hint?}
    gt_path: str | Path,
    video_id: str,
    iou_threshold: float = 0.3,
) -> EvalReport:
    gt_ads, duration = load_gt_ads(gt_path)
    n_gt = len(gt_ads)
    n_pred = len(pred_ads)

    matches: list[AdMatch] = []
    used_pred: set[int] = set()
    for gi, g in enumerate(gt_ads):
        best_iou, best_idx = 0.0, -1
        for pi, p in enumerate(pred_ads):
            if pi in used_pred:
                continue
            score = _iou(g["start"], g["end"], p["start"], p["end"])
            if score > best_iou:
                best_iou, best_idx = score, pi
        if best_idx >= 0 and best_iou > 0:
            used_pred.add(best_idx)
            p = pred_ads[best_idx]
            matches.append(AdMatch(
                gt_index=gi,
                gt=(g["start"], g["end"]),
                pred=(p["start"], p["end"]),
                iou=best_iou,
                delta_start=p["start"] - g["start"],
                delta_end=p["end"] - g["end"],
                pred_brand=str(p.get("brand_hint", "")),
            ))
        else:
            matches.append(AdMatch(
                gt_index=gi,
                gt=(g["start"], g["end"]),
                pred=None,
            ))

    fps = [pred_ads[i] for i in range(n_pred) if i not in used_pred]
    tp_at_thr = sum(1 for m in matches if m.iou >= iou_threshold)
    fn = n_gt - tp_at_thr
    fp = n_pred - tp_at_thr

    P = tp_at_thr / max(1, tp_at_thr + fp)
    R = tp_at_thr / max(1, tp_at_thr + fn)
    F1 = 2 * P * R / (P + R) if (P + R) > 0 else 0.0

    matched = [m for m in matches if m.pred is not None and m.iou > 0]
    iou_mean = mean(m.iou for m in matched) if matched else 0.0
    iou_med = median(m.iou for m in matched) if matched else 0.0
    de_med = median(m.delta_end for m in matched) if matched else 0.0
    ds_med = median(m.delta_start for m in matched) if matched else 0.0

    # Ad-skip: how much GT-ad time is covered by any prediction?
    gt_total = sum(g["end"] - g["start"] for g in gt_ads)
    if gt_total > 0:
        covered = 0.0
        for g in gt_ads:
            for p in pred_ads:
                covered += _overlap(g["start"], g["end"],
                                     p["start"], p["end"])
        ad_skip = min(1.0, covered / gt_total)
    else:
        ad_skip = 0.0

    # Core-preservation: fraction of non-ad GT seconds we left as core
    if duration > 0:
        non_ad_total = duration - gt_total
        ad_outside_gt = 0.0
        for p in pred_ads:
            inside_gt = 0.0
            for g in gt_ads:
                inside_gt += _overlap(p["start"], p["end"],
                                       g["start"], g["end"])
            ad_outside_gt += max(0.0, (p["end"] - p["start"]) - inside_gt)
        core_pres = (max(0.0, non_ad_total - ad_outside_gt)
                     / non_ad_total) if non_ad_total > 0 else 1.0
    else:
        core_pres = 0.0

    return EvalReport(
        video_id=video_id,
        duration=round(duration, 2),
        n_gt=n_gt, n_pred=n_pred,
        tp=tp_at_thr, fp=fp, fn=fn,
        precision=round(P, 3), recall=round(R, 3), f1=round(F1, 3),
        iou_threshold=iou_threshold,
        matches=[
            {"gt": list(m.gt),
             "pred": list(m.pred) if m.pred else None,
             "iou": round(m.iou, 3),
             "delta_start": round(m.delta_start, 2),
             "delta_end": round(m.delta_end, 2),
             "brand_hint": m.pred_brand}
            for m in matches
        ],
        false_positives=[
            {"start": p["start"], "end": p["end"],
             "brand_hint": p.get("brand_hint", "")}
            for p in fps
        ],
        iou_mean=round(iou_mean, 3),
        iou_median=round(iou_med, 3),
        delta_end_median=round(de_med, 2),
        delta_start_median=round(ds_med, 2),
        ad_skip=round(ad_skip, 3),
        core_preservation=round(core_pres, 3),
    )


def print_report(r: EvalReport) -> None:
    print(f"\n=== {r.video_id} (duration {r.duration}s) ===")
    print(f"  GT={r.n_gt}  Pred={r.n_pred}  "
          f"TP={r.tp}  FP={r.fp}  FN={r.fn}")
    print(f"  P={r.precision}  R={r.recall}  F1={r.f1}  "
          f"(IoU≥{r.iou_threshold})")
    print(f"  IoU mean={r.iou_mean}  median={r.iou_median}")
    print(f"  Δstart median={r.delta_start_median:+.2f}s  "
          f"Δend median={r.delta_end_median:+.2f}s")
    print(f"  ad-skip={r.ad_skip}  core-preservation={r.core_preservation}")
    for i, m in enumerate(r.matches):
        g = m["gt"]
        p = m.get("pred")
        if p:
            print(f"    GT[{i+1}] [{g[0]:.1f}-{g[1]:.1f}] vs "
                  f"PRED [{p[0]:.1f}-{p[1]:.1f}]  "
                  f"IoU={m['iou']}  Δs={m['delta_start']:+}  "
                  f"Δe={m['delta_end']:+}  '{m['brand_hint']}'")
        else:
            print(f"    GT[{i+1}] [{g[0]:.1f}-{g[1]:.1f}]  MISSED")
    for fp in r.false_positives:
        print(f"    FP [{fp['start']:.1f}-{fp['end']:.1f}] "
              f"'{fp['brand_hint']}'")
