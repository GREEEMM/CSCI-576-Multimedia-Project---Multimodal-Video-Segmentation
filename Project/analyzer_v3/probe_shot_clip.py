"""v3 Probe — can shot-enumeration + CLIP margin pick tight ad boundaries?

For each test case:
  1. Take a probe window around v2.1's prediction (± pad seconds)
  2. Get PySceneDetect shot boundaries within that window
  3. Enumerate all (shot_i, shot_j) pairs with duration ∈ [5, 150] s
  4. Score each pair by CLIP margin_mean (ad_sim − program_sim)
  5. Rank pairs by CLIP margin; report IoU of top-ranked vs GT

If the top-1 pair's IoU is close to the best achievable IoU, this probe
validates "shot-CLIP boundary selection" as v3's Stage 2. If the best
pair is buried deep in CLIP's ranking, CLIP can't pick right — we need
VLM or another scorer.

Cases cover 3 boundary failures (IoU<0.7) and 3 controls (IoU≥0.9).
"""
from __future__ import annotations

import json
import time
from dataclasses import dataclass
from pathlib import Path

import numpy as np

# --- imports from analyzer_v2 (reuse CLIP infra; no code dup) -------------
import sys
REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))

from analyzer_v2.config import (
    CLIP_EMB_CACHE_DIR, GT_DIR, OUTPUT_DIR, SHOTS_CACHE_DIR, video_path,
)
from analyzer_v2.shots import get_shot_boundaries
from analyzer_v2.signals.clip_rerank import _text_embeddings, score_segment
from analyzer_v2.signals._util import ffprobe_duration


OUT_DIR = Path(__file__).parent / "probe_shot_clip_out"
OUT_DIR.mkdir(exist_ok=True)


# --- Test cases: (video_id, gt_range, v21_pred, pad_s, note) -------------
CASES = [
    # Boundary failures (IoU < 0.7 in v2.1 final)
    ("test_003", (1447.5, 1477.7), (1384.4, 1447.7), 70.0,
     "GT2 — pred ended exactly where GT starts; need to flip boundary"),
    ("test_005", (151.1, 196.1), (140.2, 244.0), 30.0,
     "GT0 — pred too wide by ~50s on right"),
    ("test_005", (676.9, 707.0), (674.8, 744.0), 40.0,
     "GT1 — pred too wide by ~40s on right"),
    # Controls (IoU ≥ 0.9 in v2.1 final)
    ("test_001", (106.2, 224.4), (106.4, 225.1), 20.0,
     "CONTROL GT0 — long ad, v2.1 IoU 0.99"),
    ("test_007", (241.1, 256.2), (242.0, 256.3), 20.0,
     "CONTROL GT0 — short 15s ad, v2.1 IoU 0.93"),
    ("test_008", (412.5, 554.8), (422.1, 552.0), 30.0,
     "CONTROL GT1 — long 142s ad, v2.1 IoU 0.91"),
]


@dataclass
class Pair:
    start: float
    end: float
    n_shots_span: int
    clip_margin: float
    iou_gt: float


def _iou(a, b):
    inter = max(0.0, min(a[1], b[1]) - max(a[0], b[0]))
    union = max(a[1], b[1]) - min(a[0], b[0])
    return inter / union if union > 0 else 0.0


def _enumerate_pairs(shots_in_window: list[float],
                      min_dur: float = 5.0,
                      max_dur: float = 160.0) -> list[tuple[float, float, int]]:
    """All (shot_i, shot_j) pairs with j>i, duration within [min_dur, max_dur].
    Returns (start, end, n_shots_between_i_and_j)."""
    pairs = []
    for i, si in enumerate(shots_in_window):
        for j in range(i + 1, len(shots_in_window)):
            sj = shots_in_window[j]
            d = sj - si
            if d < min_dur or d > max_dur:
                continue
            pairs.append((si, sj, j - i))
    return pairs


def probe_one(video_id: str, gt: tuple[float, float],
               v21_pred: tuple[float, float], pad: float,
               note: str) -> dict:
    print(f"\n{'='*70}\n{video_id}  GT={gt}  v21_pred={v21_pred}  pad={pad}")
    print(f"note: {note}")

    vpath = video_path(video_id)
    dur = ffprobe_duration(vpath)
    shots = get_shot_boundaries(str(vpath), video_id, dur)
    print(f"  shots total: {len(shots)}")

    # Probe window = v21_pred ± pad
    w_s = max(0.0, v21_pred[0] - pad)
    w_e = min(dur, v21_pred[1] + pad)
    in_window = [s for s in shots if w_s <= s <= w_e]
    # Always include window boundaries so we can land at them if needed
    in_window = sorted(set([w_s] + in_window + [w_e]))
    print(f"  window [{w_s:.1f}, {w_e:.1f}]  shots_in_window={len(in_window)}")

    # CLIP embeddings
    clip_npz = CLIP_EMB_CACHE_DIR / f"clip_img_emb_{video_id}.npz"
    data = np.load(clip_npz)
    emb, ts = data["emb"], data["ts"]
    ad_emb, prog_emb = _text_embeddings()

    # Enumerate and score pairs
    raw_pairs = _enumerate_pairs(in_window)
    print(f"  candidate pairs: {len(raw_pairs)}")
    pairs: list[Pair] = []
    for (a, b, nshots) in raw_pairs:
        sc = score_segment(emb, ts, a, b, ad_emb, prog_emb)
        if sc.get("n_frames", 0) == 0:
            continue
        pairs.append(Pair(
            start=round(a, 2), end=round(b, 2),
            n_shots_span=nshots,
            clip_margin=round(sc["margin_mean"], 4),
            iou_gt=round(_iou((a, b), gt), 3),
        ))
    # Rank by CLIP margin (desc)
    pairs.sort(key=lambda p: -p.clip_margin)

    # Find the pair with best IoU — the "ceiling" of this approach
    best_iou_pair = max(pairs, key=lambda p: p.iou_gt) if pairs else None
    # Find rank of best-IoU in CLIP ordering
    best_iou_rank = 1 + [p.iou_gt for p in pairs].index(best_iou_pair.iou_gt)  \
        if best_iou_pair else 0

    # Top-5 by CLIP
    print(f"  === TOP-5 by CLIP margin ===")
    print(f"  {'rank':>4} {'start':>7} {'end':>7} {'dur':>6} "
          f"{'margin':>8} {'IoU':>6}")
    for k, p in enumerate(pairs[:5], 1):
        print(f"  {k:>4} {p.start:>7.2f} {p.end:>7.2f} "
              f"{p.end-p.start:>6.1f} {p.clip_margin:>+8.4f} {p.iou_gt:>6.3f}")
    if best_iou_pair:
        print(f"  BEST-IoU pair: start={best_iou_pair.start:.2f} "
              f"end={best_iou_pair.end:.2f} IoU={best_iou_pair.iou_gt:.3f} "
              f"margin={best_iou_pair.clip_margin:+.4f} "
              f"(rank #{best_iou_rank} by CLIP)")
    print(f"  v2.1 current IoU: {_iou(v21_pred, gt):.3f}")

    return {
        "video_id": video_id,
        "gt": gt,
        "v21_pred": list(v21_pred),
        "v21_iou": round(_iou(v21_pred, gt), 3),
        "note": note,
        "window": [round(w_s, 2), round(w_e, 2)],
        "n_shots_in_window": len(in_window),
        "n_pairs_scored": len(pairs),
        "top5_by_clip": [vars(p) for p in pairs[:5]],
        "best_iou_pair": vars(best_iou_pair) if best_iou_pair else None,
        "best_iou_rank_by_clip": best_iou_rank,
    }


def main():
    t0 = time.time()
    results = []
    for case in CASES:
        results.append(probe_one(*case))
    (OUT_DIR / "results.json").write_text(
        json.dumps(results, indent=2, ensure_ascii=False))

    print(f"\n{'='*70}\nSUMMARY")
    print(f"{'case':<40} {'v21 IoU':>8} {'top1 IoU':>9} "
          f"{'best IoU':>9} {'best rank':>10}")
    for r in results:
        case_name = f"{r['video_id']} {r['gt'][0]:.0f}-{r['gt'][1]:.0f}"
        top1_iou = r["top5_by_clip"][0]["iou_gt"] if r["top5_by_clip"] else 0
        best_iou = r["best_iou_pair"]["iou_gt"] if r["best_iou_pair"] else 0
        print(f"{case_name:<40} {r['v21_iou']:>8.3f} "
              f"{top1_iou:>9.3f} {best_iou:>9.3f} "
              f"{r['best_iou_rank_by_clip']:>10}")
    print(f"\nTotal time: {time.time()-t0:.1f}s")
    print(f"Artifacts: {OUT_DIR}/results.json")


if __name__ == "__main__":
    main()
