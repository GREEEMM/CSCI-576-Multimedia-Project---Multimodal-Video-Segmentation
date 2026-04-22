"""IoU / precision / recall against video_info ground truth."""
from __future__ import annotations
from dataclasses import dataclass, asdict
import json
from pathlib import Path
from .fusion import AdSegment


@dataclass
class EvalReport:
    video_id: str
    precision: float
    recall: float
    f1: float
    mean_iou: float
    per_ad: list
    false_positives: list

    def to_dict(self):
        return asdict(self)


def load_ground_truth(gt_json: Path) -> list[tuple[float, float]]:
    data = json.loads(gt_json.read_text())
    return [(s["final_video_start_seconds"], s["final_video_end_seconds"])
            for s in data["timeline_segments"] if s["type"] == "ad"]


def _iou(a, b) -> float:
    inter = max(0.0, min(a[1], b[1]) - max(a[0], b[0]))
    union = max(a[1], b[1]) - min(a[0], b[0])
    return inter / union if union > 0 else 0.0


def evaluate(pred: list[AdSegment], gt_json: Path, iou_threshold: float = 0.3) -> EvalReport:
    gts = load_ground_truth(gt_json)
    pred_ivs = [(p.start_s, p.end_s) for p in pred]

    per_ad = []
    matched_pred = set()
    matched_gt = 0
    iou_sum = 0.0
    for gi, g in enumerate(gts):
        best_j, best_iou = -1, 0.0
        for j, p in enumerate(pred_ivs):
            i = _iou(g, p)
            if i > best_iou:
                best_iou, best_j = i, j
        matched = best_iou >= iou_threshold
        per_ad.append({
            "gt_start": g[0], "gt_end": g[1],
            "best_iou": best_iou,
            "best_pred_index": best_j,
            "matched": matched,
        })
        if matched:
            matched_gt += 1
            matched_pred.add(best_j)
            iou_sum += best_iou

    tp = matched_gt
    fp = len(pred_ivs) - len(matched_pred)
    fn = len(gts) - matched_gt
    precision = tp / (tp + fp) if (tp + fp) else 0.0
    recall = tp / (tp + fn) if (tp + fn) else 0.0
    f1 = 2 * precision * recall / (precision + recall) if (precision + recall) else 0.0
    mean_iou = iou_sum / matched_gt if matched_gt else 0.0

    fps = [pred[j].to_dict() for j in range(len(pred)) if j not in matched_pred]

    return EvalReport(
        video_id=gt_json.stem,
        precision=precision, recall=recall, f1=f1,
        mean_iou=mean_iou, per_ad=per_ad, false_positives=fps,
    )
