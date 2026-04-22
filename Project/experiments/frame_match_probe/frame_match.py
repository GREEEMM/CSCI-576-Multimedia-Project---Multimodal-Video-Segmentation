"""Pure frame-level ad detector — no CLIP, no embeddings.

Hypothesis: inserted ads splice frame-exactly, so a true ad [s, e] creates
two program frames at times just before s and just after e that were
originally ADJACENT frames in the source — near-identical in pixels.

Method:
  1. Sample the entire video at STEP_S seconds with OpenCV sequential
     read (fast — no seeks).
  2. For every sampled frame, compute a dHash (16×16 = 256 bits).
  3. Compute the full pairwise Hamming-distance matrix H[i,j] with a
     numpy trick:   H = ones[:,None] + ones[None,:] - 2 * bits @ bits.T
  4. Enumerate pairs (i, j) with H[i,j] ≤ DHASH_MAX and the time gap
     ts[j]-ts[i] in [MIN_DUR, MAX_DUR].
  5. Greedy NMS by lowest dHash, keeping non-overlapping predictions.
  6. Evaluate vs GT with IoU ≥ MATCH_IOU.

Self-contained. Outputs under output/frame_match/.
"""
from __future__ import annotations

import json
import time
from dataclasses import dataclass, asdict
from pathlib import Path

import cv2
import numpy as np
from PIL import Image

HERE = Path(__file__).resolve().parent
REPO_ROOT = HERE.parents[2]
MATERIAL = REPO_ROOT / "Project Material"
VIDEOS_DIR = MATERIAL / "videos_with_ads"
GT_DIR = MATERIAL / "video_info"
OUT_DIR = HERE / "output" / "frame_match"
OUT_DIR.mkdir(parents=True, exist_ok=True)

# --- sampling ---
STEP_S = 0.2         # seconds between sampled frames
HASH_SIZE = 16       # dHash 16×16 = 256 bits

# --- detection ---
MIN_DUR = 5.0
MAX_DUR = 300.0
DHASH_MAX = 32       # accept pair if Hamming distance <= this (evaluated by sweep)
IOU_DEDUP = 0.3
MATCH_IOU = 0.3


# =====================================================================
# Frame sampling + hashing
# =====================================================================

def sample_hashes(video_path: Path, step_s: float = STEP_S,
                  hash_size: int = HASH_SIZE,
                  ) -> tuple[np.ndarray, np.ndarray]:
    """Return (bits [N, hash_size*hash_size] int8 ∈ {0,1}, ts [N] float32).

    Uses OpenCV sequential read for speed (no per-frame seek). Also caches
    the result to OUT_DIR to avoid re-computation.
    """
    cache = OUT_DIR / f"hash_{video_path.stem}_step{step_s:.2f}_h{hash_size}.npz"
    if cache.exists():
        d = np.load(cache)
        return d["bits"].astype(np.int8), d["ts"].astype(np.float32)

    cap = cv2.VideoCapture(str(video_path))
    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    stride = max(1, int(round(fps * step_s)))
    bits, ts = [], []
    i = 0
    t0 = time.time()
    while True:
        ok, frame = cap.read()
        if not ok:
            break
        if i % stride == 0:
            # BGR -> gray, resize to (hash_size+1, hash_size)
            g = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
            g = cv2.resize(g, (hash_size + 1, hash_size),
                           interpolation=cv2.INTER_AREA)
            dh = (g[:, 1:] > g[:, :-1]).astype(np.int8).flatten()
            bits.append(dh)
            ts.append(i / fps)
        i += 1
    cap.release()
    bits = (np.stack(bits, axis=0) if bits
            else np.zeros((0, hash_size * hash_size), dtype=np.int8))
    ts = np.array(ts, dtype=np.float32)
    np.savez(cache, bits=bits, ts=ts)
    print(f"    hashed {len(ts)} frames in {time.time()-t0:.1f}s -> {cache.name}")
    return bits, ts


# =====================================================================
# Pairwise Hamming distance (numpy-vectorized)
# =====================================================================

def pairwise_hamming(bits: np.ndarray) -> np.ndarray:
    """H[i,j] = popcount(bits[i] XOR bits[j]).

    For {0,1} vectors: popcount(XOR) = sum(a) + sum(b) - 2*(a·b).
    """
    b32 = bits.astype(np.int32)
    ones = b32.sum(axis=1)              # (N,)
    dot = b32 @ b32.T                   # (N, N)
    return ones[:, None] + ones[None, :] - 2 * dot


# =====================================================================
# Candidate enumeration + NMS
# =====================================================================

@dataclass
class Candidate:
    i: int
    j: int
    t_start: float
    t_end: float
    dhash: int                    # H[i, j]
    inside_dhash: float = -1.0    # mean H from inner frames to endpoints
    cut_dhash_pre: int = -1       # H[i-1, i]  (how "sharp" is the left edge)
    cut_dhash_post: int = -1      # H[j, j+1] (how "sharp" is the right edge)

    @property
    def dur(self) -> float:
        return self.t_end - self.t_start

    @property
    def contrast(self) -> float:
        """inside_dhash - dhash. Larger = more 'step'-like (real ad)."""
        return self.inside_dhash - self.dhash


def _iou(a, b):
    inter = max(0.0, min(a[1], b[1]) - max(a[0], b[0]))
    union = max(a[1], b[1]) - min(a[0], b[0])
    return inter / union if union > 0 else 0.0


def detect(H: np.ndarray, ts: np.ndarray,
           dhash_max: int,
           top_k: int = 3) -> list[Candidate]:
    """For each start index i, keep at most top_k best (lowest dHash)
    partners j with dhash ≤ dhash_max and gap in [MIN_DUR, MAX_DUR].
    Also computes `inside_dhash` (mean H of inner frames to BOTH endpoints)
    and `cut_dhash_pre/post` (H at the candidate's immediate neighbors).
    """
    N = H.shape[0]
    gap = ts[None, :] - ts[:, None]
    INF = np.iinfo(np.int32).max
    H_masked = np.where((gap >= MIN_DUR) & (gap <= MAX_DUR) & (H <= dhash_max),
                        H.astype(np.int32), INF)
    cands: list[Candidate] = []
    for i in range(N):
        row = H_masked[i]
        if row.min() == INF:
            continue
        K = min(top_k, N - 1)
        order = np.argpartition(row, K)[:K]
        for j in order:
            if row[j] == INF or j <= i + 1:
                continue
            # inside mean: H from k in (i, j) to i and j, averaged
            inner = H[i, i + 1: j]
            inner2 = H[i + 1: j, j]
            if inner.size == 0:
                continue
            inside_mean = float(0.5 * (inner.mean() + inner2.mean()))
            cut_pre = int(H[i - 1, i]) if i - 1 >= 0 else -1
            cut_post = int(H[j, j + 1]) if j + 1 < N else -1
            cands.append(Candidate(
                i=int(i), j=int(j),
                t_start=float(ts[i]), t_end=float(ts[j]),
                dhash=int(row[j]),
                inside_dhash=inside_mean,
                cut_dhash_pre=cut_pre, cut_dhash_post=cut_post,
            ))
    return cands


def dedup(cands: list[Candidate], iou_thresh: float = IOU_DEDUP) -> list[Candidate]:
    kept = []
    # Prefer highest contrast (stronger step), then lowest dHash.
    for c in sorted(cands, key=lambda x: (-x.contrast, x.dhash)):
        if all(_iou((c.t_start, c.t_end), (k.t_start, k.t_end)) <= iou_thresh
               for k in kept):
            kept.append(c)
    kept.sort(key=lambda x: x.t_start)
    return kept


def apply_filters(cands, dhash_max: int, contrast_min: float,
                  cut_min: int = 0):
    return [c for c in cands
            if c.dhash <= dhash_max and c.contrast >= contrast_min
            and c.cut_dhash_pre >= cut_min and c.cut_dhash_post >= cut_min]


# =====================================================================
# GT + evaluation
# =====================================================================

def load_gt(video_id: str) -> list[tuple[float, float]]:
    d = json.loads((GT_DIR / f"{video_id}.json").read_text())
    return [(a["final_video_ad_start_seconds"], a["final_video_ad_end_seconds"])
            for a in d["inserted_ads"]]


def evaluate(preds: list[Candidate], gt):
    matched = set()
    tp, fp = [], []
    for p in preds:
        best_gi, best_iou = -1, 0.0
        for gi, g in enumerate(gt):
            if gi in matched:
                continue
            iou = _iou((p.t_start, p.t_end), g)
            if iou > best_iou:
                best_iou, best_gi = iou, gi
        if best_gi >= 0 and best_iou >= MATCH_IOU:
            matched.add(best_gi)
            tp.append(p)
        else:
            fp.append(p)
    fn = [g for gi, g in enumerate(gt) if gi not in matched]
    return tp, fp, fn


def prf(tp, fp, fn):
    p = tp / (tp + fp) if (tp + fp) else 0.0
    r = tp / (tp + fn) if (tp + fn) else 0.0
    f1 = 2 * p * r / (p + r) if (p + r) else 0.0
    return p, r, f1


# =====================================================================
# Main: sweep dHash threshold, report
# =====================================================================

def main():
    videos = sorted(p.stem for p in VIDEOS_DIR.glob("test_*.mp4"))
    per_video_H_ts = {}
    for v in videos:
        print(f"  {v}: sampling + hashing at step={STEP_S}s ...", flush=True)
        bits, ts = sample_hashes(VIDEOS_DIR / f"{v}.mp4")
        print(f"    computing pairwise Hamming for N={len(ts)} ...", flush=True)
        H = pairwise_hamming(bits)
        per_video_H_ts[v] = (H, ts)

    # Generate a large pool of candidates ONCE at a loose dHash cap, then
    # filter at sweep time.  Loose cap=64 covers everything up to R≈0.97.
    LOOSE_CAP = 96
    print(f"  Generating candidate pool at dhash_max={LOOSE_CAP} ...", flush=True)
    pool_per_v = {}
    for v in videos:
        H, ts = per_video_H_ts[v]
        cands = detect(H, ts, dhash_max=LOOSE_CAP, top_k=5)
        pool_per_v[v] = cands
        print(f"    {v}: {len(cands)} raw candidates", flush=True)

    # Also characterize the TP / FP populations at the loose pool, for picking
    # filter thresholds based on distribution (not fitted to FN).
    print("  Characterizing pool TP vs FP ...", flush=True)
    tp_contrast, fp_contrast = [], []
    tp_dhash, fp_dhash = [], []
    tp_cut_pre, fp_cut_pre = [], []
    tp_cut_post, fp_cut_post = [], []
    tp_cut_min, fp_cut_min = [], []
    for v in videos:
        kept = dedup(pool_per_v[v])
        tp, fp, fn = evaluate(kept, load_gt(v))
        tp_ids = {id(x) for x in tp}
        for c in kept:
            (tp_contrast if id(c) in tp_ids else fp_contrast).append(c.contrast)
            (tp_dhash if id(c) in tp_ids else fp_dhash).append(c.dhash)
            (tp_cut_pre if id(c) in tp_ids else fp_cut_pre).append(c.cut_dhash_pre)
            (tp_cut_post if id(c) in tp_ids else fp_cut_post).append(c.cut_dhash_post)
            (tp_cut_min if id(c) in tp_ids else fp_cut_min).append(
                min(c.cut_dhash_pre, c.cut_dhash_post))

    def qstr(xs, qs=(0.05, 0.25, 0.5, 0.75, 0.95)):
        if not xs: return "n=0"
        a = np.array(xs)
        return (f"n={len(xs)} "
                f"min={a.min():.1f} 5%={np.quantile(a, 0.05):.1f} "
                f"med={np.quantile(a, 0.5):.1f} 95%={np.quantile(a, 0.95):.1f} "
                f"max={a.max():.1f}")

    pool_stats = [
        f"pool loose_cap={LOOSE_CAP} top_k=5",
        f"TP dhash:       {qstr(tp_dhash)}",
        f"FP dhash:       {qstr(fp_dhash)}",
        f"TP contrast:    {qstr(tp_contrast)}",
        f"FP contrast:    {qstr(fp_contrast)}",
        f"TP cut_pre:     {qstr(tp_cut_pre)}",
        f"FP cut_pre:     {qstr(fp_cut_pre)}",
        f"TP cut_post:    {qstr(tp_cut_post)}",
        f"FP cut_post:    {qstr(fp_cut_post)}",
        f"TP min(cut):    {qstr(tp_cut_min)}",
        f"FP min(cut):    {qstr(fp_cut_min)}",
    ]
    for line in pool_stats:
        print("   ", line)

    # 3D sweep on (dhash_max, contrast_min, cut_min)
    sweep_rows = ["| T | C | cut | kept | TP | FP | FN | P | R | F1 |",
                  "|---|---|---|---|---|---|---|---|---|---|"]
    best_f1 = (0.0, None)
    r1_best = (999, None)
    detailed_for_best = None

    for T in (12, 24, 48, 96):
        for C in (20, 40, 60, 80):
            for cut in (0, 20, 40, 60, 80):
                agg_tp = agg_fp = agg_fn = 0
                agg_kept = 0
                per_v = []
                for v in videos:
                    filt = apply_filters(pool_per_v[v], T, float(C), cut_min=cut)
                    kept = dedup(filt)
                    agg_kept += len(kept)
                    tp, fp, fn = evaluate(kept, load_gt(v))
                    agg_tp += len(tp); agg_fp += len(fp); agg_fn += len(fn)
                    per_v.append((v, kept, tp, fp, fn))
                p, r, f1 = prf(agg_tp, agg_fp, agg_fn)
                sweep_rows.append(f"| {T} | {C} | {cut} | {agg_kept} | {agg_tp} | "
                                  f"{agg_fp} | {agg_fn} | {p:.2f} | {r:.2f} | {f1:.2f} |")
                if f1 > best_f1[0]:
                    best_f1 = (f1, (T, C, cut, agg_tp, agg_fp, agg_fn, p, r, f1))
                    detailed_for_best = per_v
                if agg_fn == 0 and agg_fp < r1_best[0]:
                    r1_best = (agg_fp, (T, C, cut, agg_tp, agg_fp, agg_fn, p, r, f1))

    # Build summary
    lines = [f"# Pure frame-level self-match detector\n\n",
             f"step_s={STEP_S}s  hash_size={HASH_SIZE}  dur∈[{MIN_DUR},{MAX_DUR}]s  "
             f"match_iou={MATCH_IOU}\n\n",
             "## Pool distribution (before filtering)\n",
             "```",
             *pool_stats,
             "```\n",
             "## Threshold sweep on (dhash_max, contrast_min)\n"]
    lines.extend(sweep_rows)
    if best_f1[1]:
        T, C, cut, tp, fp, fn, p, r, f1 = best_f1[1]
        lines.append(f"\n**Best F1**: T={T} C={C} cut={cut}  "
                     f"TP={tp} FP={fp} FN={fn}  P={p:.2f} R={r:.2f} F1={f1:.2f}")
    if r1_best[1]:
        T, C, cut, tp, fp, fn, p, r, f1 = r1_best[1]
        lines.append(f"\n**Best at R=1.0**: T={T} C={C} cut={cut}  "
                     f"TP={tp} FP={fp} FN={fn}  P={p:.2f} R={r:.2f} F1={f1:.2f}")

    # Per-video detail at best-F1 threshold
    if detailed_for_best is not None:
        lines.append(f"\n\n## Per-video at best-F1 (T={best_f1[1][0]}, "
                     f"C={best_f1[1][1]}, cut={best_f1[1][2]})\n")
        lines.append("| video | #GT | kept | TP | FP | FN | P | R | F1 |")
        lines.append("|---|---|---|---|---|---|---|---|---|")
        for v, kept, tp, fp, fn in detailed_for_best:
            p, r, f1 = prf(len(tp), len(fp), len(fn))
            lines.append(f"| {v} | {len(tp)+len(fn)} | {len(kept)} | {len(tp)} | "
                         f"{len(fp)} | {len(fn)} | {p:.2f} | {r:.2f} | {f1:.2f} |")

        # Kept predictions per video
        lines.append(f"\n## Kept predictions at best F1\n")
        for v, kept, tp, fp, fn in detailed_for_best:
            gt = load_gt(v)
            tp_ids = {id(x) for x in tp}
            lines.append(f"\n### {v}")
            lines.append(f"GT: {[(round(s,1), round(e,1)) for s,e in gt]}")
            for k in kept:
                mark = "TP" if id(k) in tp_ids else "FP"
                lines.append(f"- [{k.t_start:.1f}, {k.t_end:.1f}] dur={k.dur:.1f}s  "
                             f"dHash={k.dhash} inside={k.inside_dhash:.1f} "
                             f"contrast={k.contrast:.1f}  {mark}")
            for g in fn:
                lines.append(f"- GT MISSED [{g[0]:.1f}, {g[1]:.1f}]")

    md = "\n".join(lines) + "\n"
    (OUT_DIR / "summary.md").write_text(md)
    print("\n" + md[:4000])
    print(f"\nSaved to {OUT_DIR / 'summary.md'}")


if __name__ == "__main__":
    main()
