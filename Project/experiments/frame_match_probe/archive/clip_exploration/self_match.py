"""Self-matching ad detector.

Hypothesis (validated in probe.py): for any inserted ad [s, e], the
program frames immediately before s and immediately after e are nearly
identical. So to *detect* ads without any signal/model, scan the full
video for pairs of frames (i, j) that are very similar AND separated by
a realistic ad duration.

We use the cached CLIP image embeddings from traditional_signals/
(2 s hop, L2-normalized). Full self-similarity is emb @ emb.T — fast.

Per video:
  1. Load emb (N×512), ts (N,)
  2. S = emb @ emb.T                         (N×N cosine sim)
  3. Mask: pairs (i, j) with gap = ts[j]-ts[i] in [MIN_DUR, MAX_DUR]
  4. Keep (i, j) with S[i,j] ≥ SIM_THRESH
  5. Inside-dissimilarity filter: for each (i, j), require that the
     mean similarity from inside frames to frame i is < INSIDE_MAX.
     That kills "static program" matches where the whole span is
     self-similar.
  6. Greedy dedup: sort by S[i,j] desc, keep non-overlapping
     (IoU ≤ 0.3 to already-kept).

Then evaluate: each kept (i, j) is a predicted ad [ts[i], ts[j]].
Match to GT with IoU ≥ 0.3.
"""
from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
REPO_ROOT = HERE.parents[2]
MATERIAL = REPO_ROOT / "Project Material"
GT_DIR = MATERIAL / "video_info"
EMB_DIR = REPO_ROOT / "Project" / "experiments" / "traditional_signals" / "output"
OUT_DIR = HERE / "output"

# --- tunables ---
MIN_DUR = 5.0           # min ad duration (s)
MAX_DUR = 300.0         # max ad duration (s)
SIM_MIN = 0.90          # minimum endpoint similarity to even consider
CONTRAST_MIN = 0.25     # sim(i,j) - mean(inside sim to i or j) must exceed this
IOU_DEDUP = 0.3         # greedy dedup IoU threshold
MATCH_IOU = 0.3         # eval IoU (match Layer 2.5 convention)


@dataclass
class Candidate:
    i: int
    j: int
    t_start: float
    t_end: float
    sim: float
    inside_to_i: float
    inside_to_j: float

    @property
    def dur(self) -> float:
        return self.t_end - self.t_start

    @property
    def inside_mean(self) -> float:
        return 0.5 * (self.inside_to_i + self.inside_to_j)

    @property
    def contrast(self) -> float:
        return self.sim - self.inside_mean


def iou(a: tuple[float, float], b: tuple[float, float]) -> float:
    inter = max(0.0, min(a[1], b[1]) - max(a[0], b[0]))
    union = max(a[1], b[1]) - min(a[0], b[0])
    return inter / union if union > 0 else 0.0


def detect(emb: np.ndarray, ts: np.ndarray,
           tiers: list[tuple[float, float]] | None = None,
           mutual_best: bool = False,
           mutual_tol: float = 0.02) -> list[Candidate]:
    """Tiered acceptance: keep pair (i,j) if ANY tier (sim_min, contrast_min)
    is satisfied.

    mutual_best=True: additionally require that j is (near-)the best partner
    for i among all frames at distance >= MIN_DUR, AND vice versa. Formally:
      S[i, j] >= max(S[i, k] for k with gap(i,k) >= MIN_DUR) - mutual_tol
      and same from j's side.
    This kills generic "host at desk" patterns that match many frames.
    """
    if tiers is None:
        tiers = [(SIM_MIN, CONTRAST_MIN)]
    S = emb @ emb.T
    gap = ts[None, :] - ts[:, None]
    sim_floor = min(t[0] for t in tiers)
    valid = (gap >= MIN_DUR) & (gap <= MAX_DUR) & (S >= sim_floor)

    # Precompute per-row max sim at gap >= MIN_DUR (forward direction).
    if mutual_best:
        fwd_mask = gap >= MIN_DUR      # from i looking forward to j>i (but also includes negative gaps; we want abs gap)
        abs_mask = np.abs(gap) >= MIN_DUR
        S_masked = np.where(abs_mask, S, -np.inf)
        row_max = S_masked.max(axis=1)  # max S[i, *] over k with |gap| >= MIN_DUR

    idx = np.argwhere(valid)
    cands: list[Candidate] = []
    for i, j in idx:
        if j <= i or j - i < 2:
            continue
        inner = slice(i + 1, j)
        inside_to_i = float(S[i, inner].mean())
        inside_to_j = float(S[inner, j].mean())
        sim_ij = float(S[i, j])
        inside_mean = 0.5 * (inside_to_i + inside_to_j)
        contrast = sim_ij - inside_mean
        accepted = any(sim_ij >= sm and contrast >= cm for sm, cm in tiers)
        if not accepted:
            continue
        if mutual_best:
            if sim_ij < row_max[i] - mutual_tol:
                continue
            if sim_ij < row_max[j] - mutual_tol:
                continue
        cands.append(Candidate(
            i=int(i), j=int(j),
            t_start=float(ts[i]), t_end=float(ts[j]),
            sim=sim_ij, inside_to_i=inside_to_i, inside_to_j=inside_to_j,
        ))
    return cands


def dedup(cands: list[Candidate], iou_thresh: float = IOU_DEDUP) -> list[Candidate]:
    kept: list[Candidate] = []
    for c in sorted(cands, key=lambda x: -x.contrast):
        ov = False
        for k in kept:
            if iou((c.t_start, c.t_end), (k.t_start, k.t_end)) > iou_thresh:
                ov = True
                break
        if not ov:
            kept.append(c)
    kept.sort(key=lambda x: x.t_start)
    return kept


def evaluate(preds: list[Candidate], gt_ads: list[tuple[float, float]],
             match_iou: float = MATCH_IOU):
    # greedy match
    matched_gt = set()
    tp_preds: list[Candidate] = []
    fp_preds: list[Candidate] = []
    per_match = []
    for p in preds:
        best = -1
        best_iou = 0.0
        for gi, g in enumerate(gt_ads):
            if gi in matched_gt:
                continue
            x = iou((p.t_start, p.t_end), g)
            if x > best_iou:
                best_iou = x
                best = gi
        if best >= 0 and best_iou >= match_iou:
            matched_gt.add(best)
            tp_preds.append(p)
            per_match.append((p, gt_ads[best], best_iou))
        else:
            fp_preds.append(p)
    fn = [g for gi, g in enumerate(gt_ads) if gi not in matched_gt]
    return tp_preds, fp_preds, fn, per_match


def load_gt(video_id: str) -> list[tuple[float, float]]:
    d = json.loads((GT_DIR / f"{video_id}.json").read_text())
    return [(a["final_video_ad_start_seconds"], a["final_video_ad_end_seconds"])
            for a in d["inserted_ads"]]


def run_video(video_id: str, tiers, mutual_best: bool = False, mutual_tol: float = 0.02):
    z = np.load(EMB_DIR / f"clip_img_emb_{video_id}.npz")
    emb, ts = z["emb"], z["ts"]
    gt = load_gt(video_id)
    cands = detect(emb, ts, tiers=tiers, mutual_best=mutual_best, mutual_tol=mutual_tol)
    kept = dedup(cands)
    tp, fp, fn, per = evaluate(kept, gt)
    return {"video": video_id, "n_frames": len(ts),
            "raw_candidates": len(cands),
            "after_dedup": len(kept),
            "gt": gt, "preds": kept,
            "tp": tp, "fp": fp, "fn": fn, "per": per}


def pr_f1(tp: int, fp: int, fn: int):
    p = tp / (tp + fp) if (tp + fp) else 0.0
    r = tp / (tp + fn) if (tp + fn) else 0.0
    f1 = 2 * p * r / (p + r) if (p + r) else 0.0
    return p, r, f1


def main(tiers=None, mutual_best: bool = False, mutual_tol: float = 0.02,
         verbose: bool = True):
    if tiers is None:
        tiers = [(SIM_MIN, CONTRAST_MIN)]
    videos = sorted(p.stem.removeprefix("clip_img_emb_")
                    for p in EMB_DIR.glob("clip_img_emb_test_*.npz"))
    all_tp = all_fp = all_fn = 0
    all_results = []
    lines = [f"# Self-match ad detector\n\ntiers={tiers}, mutual_best={mutual_best} tol={mutual_tol}, "
             f"dur∈[{MIN_DUR},{MAX_DUR}]s, match_iou={MATCH_IOU}\n"]
    lines.append("| video | #GT | raw | kept | TP | FP | FN | P | R | F1 |")
    lines.append("|---|---|---|---|---|---|---|---|---|---|")
    per_video_detail = []
    for v in videos:
        r = run_video(v, tiers, mutual_best=mutual_best, mutual_tol=mutual_tol)
        tp, fp, fn = len(r["tp"]), len(r["fp"]), len(r["fn"])
        p, rec, f1 = pr_f1(tp, fp, fn)
        all_tp += tp; all_fp += fp; all_fn += fn
        lines.append(f"| {v} | {len(r['gt'])} | {r['raw_candidates']} | {r['after_dedup']} | "
                     f"{tp} | {fp} | {fn} | {p:.2f} | {rec:.2f} | {f1:.2f} |")
        per_video_detail.append(r)
        all_results.append(r)
    p, rec, f1 = pr_f1(all_tp, all_fp, all_fn)
    lines.append(f"| **total** | {all_tp + all_fn} | — | — | **{all_tp}** | **{all_fp}** | **{all_fn}** | "
                 f"**{p:.2f}** | **{rec:.2f}** | **{f1:.2f}** |")

    # Per-video detail
    lines.append("\n## Per-video detail\n")
    for r in per_video_detail:
        lines.append(f"\n### {r['video']}")
        lines.append("GT:")
        for g in r["gt"]:
            lines.append(f"- [{g[0]:.1f}, {g[1]:.1f}]  dur={g[1]-g[0]:.1f}s")
        lines.append("Kept predictions:")
        for p_ in r["preds"]:
            # is it TP or FP?
            tp_ids = {id(x) for x in r["tp"]}
            mark = "✓TP" if id(p_) in tp_ids else "✗FP"
            lines.append(f"- [{p_.t_start:.1f}, {p_.t_end:.1f}]  dur={p_.dur:.1f}s  "
                         f"sim={p_.sim:.3f}  inside={p_.inside_mean:.3f}  "
                         f"contrast={p_.contrast:.3f}  {mark}")
        if r["fn"]:
            lines.append("Missed GT:")
            for g in r["fn"]:
                lines.append(f"- [{g[0]:.1f}, {g[1]:.1f}]")

    md = "\n".join(lines) + "\n"
    if verbose:
        print(md[:5000])
    return md, all_tp, all_fp, all_fn


def sweep():
    rows = ["| tiers | mut | tol | TP | FP | FN | P | R | F1 |",
            "|---|---|---|---|---|---|---|---|---|"]
    best = (0, None)
    recall1 = (999, None)  # track smallest FP at R=1.0
    configs = [
        # recall-first (R=1.0 or near)
        [(0.90, 0.20), (0.80, 0.35)],
        [(0.94, 0.30), (0.88, 0.40), (0.82, 0.45)],
        [(0.94, 0.30), (0.88, 0.40), (0.82, 0.50)],
        # balanced
        [(0.94, 0.30), (0.88, 0.40)],
        [(0.94, 0.30)],
    ]
    for tiers in configs:
        for mutual in (False, True):
            for tol in ([0.02] if mutual else [0.02]):
                _, tp, fp, fn = main(tiers=tiers, mutual_best=mutual, mutual_tol=tol, verbose=False)
                p, r, f1 = pr_f1(tp, fp, fn)
                rows.append(f"| {tiers} | {mutual} | {tol} | {tp} | {fp} | {fn} | {p:.2f} | {r:.2f} | {f1:.2f} |")
                if f1 > best[0]:
                    best = (f1, (tiers, mutual, tol, tp, fp, fn, p, r, f1))
                if fn == 0 and fp < recall1[0]:
                    recall1 = (fp, (tiers, mutual, tol, tp, fp, fn, p, r, f1))
    print("\n".join(rows))
    if best[1]:
        print(f"\nBest F1: tiers={best[1][0]} mut={best[1][1]} tol={best[1][2]}  "
              f"TP={best[1][3]} FP={best[1][4]} FN={best[1][5]}  "
              f"P={best[1][6]:.2f} R={best[1][7]:.2f} F1={best[1][8]:.2f}")
    if recall1[1]:
        print(f"\nBest at R=1.0: tiers={recall1[1][0]} mut={recall1[1][1]}  "
              f"TP={recall1[1][3]} FP={recall1[1][4]} FN={recall1[1][5]}  "
              f"P={recall1[1][6]:.2f} R={recall1[1][7]:.2f} F1={recall1[1][8]:.2f}")


if __name__ == "__main__":
    import sys
    if len(sys.argv) > 1 and sys.argv[1] == "sweep":
        sweep()
    else:
        md, tp, fp, fn = main()
        (OUT_DIR / "self_match_summary.md").write_text(md)
        p, r, f1 = pr_f1(tp, fp, fn)
        print(f"Overall: TP={tp} FP={fp} FN={fn}  P={p:.2f} R={r:.2f} F1={f1:.2f}")
        print(f"\nSaved to {OUT_DIR / 'self_match_summary.md'}")
        print(f"Overall: TP={tp} FP={fp} FN={fn}")
