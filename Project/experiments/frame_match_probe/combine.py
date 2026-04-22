"""Intersect frame_match and audio_match candidates.

Hypothesis: a real ad splice produces BOTH a visual boundary-match step
AND an audio step. The two detectors' FPs live in different population
(visual FP = static-visual-with-dynamic-interior; audio FP = static-audio
-with-dynamic-interior), so the intersection should kill most FPs while
preserving TPs.

Decision rule: a frame candidate is kept iff some audio candidate has
IoU ≥ AGREEMENT_IOU with it. Sweep thresholds on both detectors.
"""
from __future__ import annotations
import numpy as np

import frame_match as FM
import audio_match as AM

AGREEMENT_IOU = 0.3


def iou(a, b):
    inter = max(0.0, min(a[1], b[1]) - max(a[0], b[0]))
    union = max(a[1], b[1]) - min(a[0], b[0])
    return inter / union if union > 0 else 0.0


def agree(f_cand, a_cands, thresh: float) -> bool:
    fseg = (f_cand.t_start, f_cand.t_end)
    return any(iou(fseg, (ac.t_start, ac.t_end)) >= thresh for ac in a_cands)


def run(frame_pool, audio_pool, f_T, f_C, a_sim, a_C, agreement_iou):
    """Apply filters to both, then intersect."""
    kept_per_v = {}
    for v in frame_pool.keys():
        ff = FM.apply_filters(frame_pool[v], f_T, float(f_C), cut_min=0)
        ff = FM.dedup(ff)
        af = AM.apply_filters(audio_pool[v], a_sim, a_C)
        af = AM.dedup(af)
        kept = [fc for fc in ff if agree(fc, af, agreement_iou)]
        kept_per_v[v] = kept
    return kept_per_v


def eval_all(kept_per_v):
    agg_tp = agg_fp = agg_fn = 0
    for v, kept in kept_per_v.items():
        tp, fp, fn = FM.evaluate(kept, FM.load_gt(v))
        agg_tp += len(tp); agg_fp += len(fp); agg_fn += len(fn)
    return agg_tp, agg_fp, agg_fn


def prf(tp, fp, fn):
    p = tp / (tp + fp) if (tp + fp) else 0.0
    r = tp / (tp + fn) if (tp + fn) else 0.0
    f1 = 2 * p * r / (p + r) if (p + r) else 0.0
    return p, r, f1


def main():
    videos = sorted(p.stem for p in FM.VIDEOS_DIR.glob("test_*.mp4"))

    # Build both pools
    frame_pool, audio_pool = {}, {}
    print("Loading frame + audio features & building loose pools...")
    for v in videos:
        print(f"  {v}", flush=True)
        bits, ts_v = FM.sample_hashes(FM.VIDEOS_DIR / f"{v}.mp4")
        H = FM.pairwise_hamming(bits)
        frame_pool[v] = FM.detect(H, ts_v, dhash_max=96, top_k=5)
        emb, ts_a = AM.sample_audio_emb(FM.VIDEOS_DIR / f"{v}.mp4")
        audio_pool[v] = AM.detect(emb, ts_a, sim_min=0.80, top_k=5)

    # Sweep. Frame filter (T, C); audio filter (sim, C).
    # Use a small grid: cover strict/loose on both.
    rows = ["| f_T | f_C | a_sim | a_C | agree_iou | TP | FP | FN | P | R | F1 |",
            "|---|---|---|---|---|---|---|---|---|---|---|"]
    best_f1 = (0.0, None)
    r1_best = (999, None)

    for f_T in (24, 48, 96):
        for f_C in (20, 40, 60):
            for a_sim in (0.85, 0.90, 0.95):
                for a_C in (0.05, 0.10, 0.15):
                    for aio in (0.3, 0.5):
                        kept_per_v = run(
                            frame_pool, audio_pool,
                            f_T=f_T, f_C=f_C, a_sim=a_sim, a_C=a_C,
                            agreement_iou=aio,
                        )
                        tp, fp, fn = eval_all(kept_per_v)
                        p, r, f1 = prf(tp, fp, fn)
                        rows.append(f"| {f_T} | {f_C} | {a_sim} | {a_C} | "
                                    f"{aio} | {tp} | {fp} | {fn} | "
                                    f"{p:.2f} | {r:.2f} | {f1:.2f} |")
                        key = (f_T, f_C, a_sim, a_C, aio)
                        if f1 > best_f1[0]:
                            best_f1 = (f1, (key, tp, fp, fn, p, r, f1))
                        if fn == 0 and fp < r1_best[0]:
                            r1_best = (fp, (key, tp, fp, fn, p, r, f1))

    lines = ["# Combined visual + audio detector (intersection)\n\n",
             "Keeps frame_match candidates that agree with some audio_match\n"
             "candidate at IoU ≥ agree_iou (both detectors' candidates pre-filtered).\n\n",
             "## Sweep\n"]
    lines.extend(rows)
    if best_f1[1]:
        k, tp, fp, fn, p, r, f1 = best_f1[1]
        lines.append(f"\n**Best F1**: {k}  TP={tp} FP={fp} FN={fn}  "
                     f"P={p:.2f} R={r:.2f} F1={f1:.2f}")
    if r1_best[1]:
        k, tp, fp, fn, p, r, f1 = r1_best[1]
        lines.append(f"\n**Best at R=1.0**: {k}  TP={tp} FP={fp} FN={fn}  "
                     f"P={p:.2f} R={r:.2f} F1={f1:.2f}")

    OUT = FM.HERE / "output" / "combine"
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "summary.md").write_text("\n".join(lines) + "\n")
    print("\n".join(lines[-80:]))
    print(f"\nSaved to {OUT/'summary.md'}")


if __name__ == "__main__":
    main()
