"""CLIP rerank: score each pipeline candidate as ad vs program.

For each candidate segment, sample the per-2s CLIP image embeddings that
fall inside the segment. Compare each frame against ad-prompt and
program-prompt text embeddings. Aggregate into {ad_mean, ad_max, ad_min,
prog_mean, prog_max, prog_min, margin_mean, margin_max}.

Score = ad_max_mean - prog_max_mean (per-frame margin averaged).
Classify per two thresholds: keep / uncertain / drop.

Usage:
    python -m experiments.traditional_signals.rerank_clip --all
"""
from __future__ import annotations
import argparse
import json
from functools import lru_cache
from pathlib import Path
import numpy as np

from ..config import (
    VIDEOS_DIR, GT_DIR,
    TS_COMPUTE_CACHE_DIR as OUTPUT_DIR,
    CLIP_EMB_CACHE_DIR as _CLIP_CACHE,
)
from .fusion import AdSegment

# The original clip_rerank.py had a CLI that evaluated against GT. The
# pipeline calls only the rerank-and-classify helpers; the CLI __main__ block
# at the bottom is never entered from analyzer_v3.ad_pipeline.
def evaluate(*_args, **_kwargs):  # noqa: D401 — shim for dead CLI path
    raise RuntimeError("evaluate() is CLI-only; not used by analyzer_v3.ad_pipeline")

MODEL_ID = "openai/clip-vit-base-patch32"
SAMPLE_HOP_S = 2.0  # must match probe_visual_outlier cache

AD_PROMPTS = [
    "a product advertisement with brand name and price on screen",
    "a close-up shot of a commercial product package",
    "a spokesperson holding a product and promoting it",
    "a food or beverage commercial with appetizing visuals",
    "an e-commerce promo with product photos and prices",
    "an animated brand mascot or logo reveal",
    "text overlay showing a discount, sale, or phone number",
    "a jingle scene with repeating brand name",
    "a cosmetics commercial with a model applying a product",
    "a car advertisement with the vehicle against a branded backdrop",
]

PROGRAM_PROMPTS = [
    "two people having a conversation in a drama scene",
    "a news anchor at a desk reading news",
    "an animated cartoon character in a narrative scene",
    "people in a variety show studio with hosts and guests",
    "an outdoor documentary scene with natural scenery",
    "a sports broadcast with athletes playing",
    "a talk show host interviewing a guest on a sofa",
    "a dramatic film scene with actors and cinematic lighting",
    "characters walking through a story set",
    "a music performance on stage",
]

KEEP_THR = 0.06      # ad is confidently ad
DROP_THR = -0.02     # segment-level: margin_mean <= this → drop
PROG_DROP = 0.265    # segment-level: prog_mean >= this → drop (non-ad confident)

# Boundary refinement: trim only from the edges (not middle).
# Use loose thresholds so only clearly program-like edge frames are trimmed.
FRAME_MARGIN_THR = -0.035
FRAME_PROG_THR = 0.285
SMOOTH_W = 3          # frames (6s at 2s hop)
MIN_REFINED_S = 5.0   # if refined run shorter than this, fall back to original


@lru_cache(maxsize=1)
def _text_embeddings():
    import torch
    from transformers import CLIPModel, CLIPProcessor
    device = "mps" if torch.backends.mps.is_available() else (
        "cuda" if torch.cuda.is_available() else "cpu")
    proc = CLIPProcessor.from_pretrained(MODEL_ID)
    model = CLIPModel.from_pretrained(MODEL_ID).to(device).eval()

    def embed(texts):
        inputs = proc(text=texts, return_tensors="pt", padding=True).to(device)
        with torch.no_grad():
            e = model.get_text_features(**inputs)
            if hasattr(e, "pooler_output"):
                e = e.pooler_output
            e = torch.nn.functional.normalize(e, dim=-1)
        return e.cpu().numpy()

    return embed(AD_PROMPTS), embed(PROGRAM_PROMPTS)


def score_segment(emb: np.ndarray, ts: np.ndarray,
                  seg_start: float, seg_end: float,
                  ad_emb: np.ndarray, prog_emb: np.ndarray) -> dict:
    mask = (ts >= seg_start) & (ts < seg_end + SAMPLE_HOP_S)
    if not mask.any():
        return {"n_frames": 0}
    e = emb[mask]
    frame_ts = ts[mask]
    sim_ad = (e @ ad_emb.T).max(axis=1)
    sim_pg = (e @ prog_emb.T).max(axis=1)
    margin = sim_ad - sim_pg
    return {
        "n_frames": int(e.shape[0]),
        "frame_ts": frame_ts,
        "sim_ad": sim_ad,
        "sim_pg": sim_pg,
        "margin": margin,
        "ad_mean": float(sim_ad.mean()),
        "ad_max": float(sim_ad.max()),
        "ad_min": float(sim_ad.min()),
        "prog_mean": float(sim_pg.mean()),
        "prog_max": float(sim_pg.max()),
        "prog_min": float(sim_pg.min()),
        "margin_mean": float(margin.mean()),
        "margin_max": float(margin.max()),
        "margin_min": float(margin.min()),
    }


def classify(score: dict) -> str:
    if score["n_frames"] == 0:
        return "uncertain"
    if score["margin_mean"] <= DROP_THR or score["prog_mean"] >= PROG_DROP:
        return "drop"
    if score["margin_mean"] >= KEEP_THR:
        return "keep"
    return "uncertain"


def _longest_run(mask: np.ndarray) -> tuple[int, int] | None:
    best = None
    i, n = 0, len(mask)
    while i < n:
        if mask[i]:
            j = i
            while j < n and mask[j]:
                j += 1
            if best is None or (j - i) > (best[1] - best[0]):
                best = (i, j)
            i = j
        else:
            i += 1
    return best


def refine_boundaries(score: dict, seg_start: float, seg_end: float
                      ) -> tuple[float, float]:
    """Trim clearly-program-like frames from each end of the segment.
    Never re-shapes the middle. Falls back to original if result < MIN_REFINED_S."""
    if score["n_frames"] < 3:
        return seg_start, seg_end
    m = score["margin"]; p = score["sim_pg"]; t = score["frame_ts"]
    w = min(SMOOTH_W, len(m))
    if w > 1:
        k = np.ones(w, dtype=np.float32) / w
        ms = np.convolve(m, k, mode="same")
        ps = np.convolve(p, k, mode="same")
    else:
        ms, ps = m, p
    good = (ms > FRAME_MARGIN_THR) & (ps < FRAME_PROG_THR)
    idx = np.where(good)[0]
    if len(idx) == 0:
        return seg_start, seg_end
    a, b = int(idx[0]), int(idx[-1])
    new_start = max(seg_start, float(t[a]))
    new_end = min(seg_end, float(t[b] + SAMPLE_HOP_S))
    if new_end - new_start < MIN_REFINED_S:
        return seg_start, seg_end
    return new_start, new_end


def _compute_clip_embeddings(video_path: Path, sample_hop_s: float = 2.0
                             ) -> tuple[np.ndarray, np.ndarray]:
    """Sample frames at `sample_hop_s` and encode with CLIP image tower."""
    import cv2
    import torch
    from PIL import Image
    from transformers import CLIPModel, CLIPProcessor

    device = "mps" if torch.backends.mps.is_available() else (
        "cuda" if torch.cuda.is_available() else "cpu")
    proc = CLIPProcessor.from_pretrained(MODEL_ID)
    model = CLIPModel.from_pretrained(MODEL_ID).to(device).eval()

    cap = cv2.VideoCapture(str(video_path))
    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    step = max(1, int(round(fps * sample_hop_s)))
    frames, ts = [], []
    i = 0
    while True:
        ok, f = cap.read()
        if not ok: break
        if i % step == 0:
            frames.append(f); ts.append(i / fps)
        i += 1
    cap.release()
    ts = np.array(ts, dtype=np.float32)

    embs = []
    BATCH = 32
    for k in range(0, len(frames), BATCH):
        pil = [Image.fromarray(cv2.cvtColor(f, cv2.COLOR_BGR2RGB))
               for f in frames[k:k + BATCH]]
        inputs = proc(images=pil, return_tensors="pt").to(device)
        with torch.no_grad():
            e = model.get_image_features(**inputs)
            if hasattr(e, "pooler_output"):
                e = e.pooler_output
            e = torch.nn.functional.normalize(e, dim=-1)
        embs.append(e.cpu().numpy())
    emb = np.concatenate(embs, axis=0) if embs else np.zeros((0, 512))
    return emb, ts


def rerank_video(vid: str) -> tuple[list[AdSegment], dict]:
    from .config import VIDEOS_DIR
    fuse_out = json.loads((OUTPUT_DIR / f"{vid}.json").read_text())
    segs = fuse_out["segments"]

    cache = _CLIP_CACHE / f"clip_img_emb_{vid}.npz"
    if not cache.exists():
        print(f"  [{vid}] computing CLIP image embeddings (cache miss)...")
        emb, ts = _compute_clip_embeddings(VIDEOS_DIR / f"{vid}.mp4")
        _CLIP_CACHE.mkdir(parents=True, exist_ok=True)
        np.savez(cache, emb=emb, ts=ts)
    data = np.load(cache)
    emb, ts = data["emb"], data["ts"]
    ad_emb, prog_emb = _text_embeddings()

    scored = []
    for s in segs:
        sc = score_segment(emb, ts, s["start_s"], s["end_s"], ad_emb, prog_emb)
        label = classify(sc)
        if label == "drop" or sc["n_frames"] == 0:
            refined = (s["start_s"], s["end_s"])
        else:
            refined = refine_boundaries(sc, s["start_s"], s["end_s"])
        scored.append({"seg": s, "score": sc, "label": label,
                       "refined_start": refined[0], "refined_end": refined[1]})
    return scored, fuse_out


def build_predictions(scored, mode: str) -> list[AdSegment]:
    """mode: 'keep_only' or 'keep_plus_uncertain'."""
    out = []
    for item in scored:
        label = item["label"]
        s = item["seg"]
        if label == "keep" or (mode == "keep_plus_uncertain" and label == "uncertain"):
            out.append(AdSegment(
                start_s=item["refined_start"], end_s=item["refined_end"],
                score=s["score"], contributions=s["contributions"],
            ))
    return out


ALPHA = 0.10      # combined = margin + ALPHA * fused
THR = 0.045       # keep if combined >= THR
SNAP_WINDOW_S = 5.0  # snap predicted boundaries to nearest transition within ±5s


def _mmss(t: float) -> str:
    """Format seconds as mm:ss (or hh:mm:ss if ≥ 1 hour)."""
    if t is None:
        return "—"
    t = max(0, int(round(float(t))))
    h, rem = divmod(t, 3600)
    m, s = divmod(rem, 60)
    return f"{h:d}:{m:02d}:{s:02d}" if h else f"{m:d}:{s:02d}"


def _load_transitions(vid: str) -> tuple[list[float], list[float]]:
    """Return (start_transitions, end_transitions) from black-frame events only.
    Scene cuts were tried but fired on within-ad shot changes, hurting IoU.
    Black frames are stronger evidence of an actual segment boundary."""
    meta = json.loads((OUTPUT_DIR / f"{vid}.json").read_text())["signal_meta"]
    blacks = meta.get("black_frames", {}).get("events", [])
    black_starts = [float(b["start"]) for b in blacks]
    black_ends = [float(b["end"]) for b in blacks]
    # For a segment START, the ad begins right after a black → use black_ends
    # For a segment END, the ad ends right before a black → use black_starts
    return sorted(black_ends), sorted(black_starts)


def _snap(t: float, transitions: list[float], window: float) -> float:
    """Snap t to nearest transition within ±window, else keep t."""
    if not transitions:
        return t
    best_dt, best_val = window + 1, t
    for tr in transitions:
        dt = abs(tr - t)
        if dt <= window and dt < best_dt:
            best_dt, best_val = dt, tr
    return best_val


def snap_candidate_boundaries(candidates: list[dict], vid: str, gts: list):
    """Mutate candidates with decision=='ad' to snap their start/end to nearest
    transition event within SNAP_WINDOW_S. Recompute IoU + tag."""
    start_trans, end_trans = _load_transitions(vid)
    for c in candidates:
        if c["decision"] != "ad":
            continue
        new_start = _snap(c["start"], start_trans, SNAP_WINDOW_S)
        new_end = _snap(c["end"], end_trans, SNAP_WINDOW_S)
        if new_end - new_start < 3.0:  # safety: don't collapse segment
            continue
        c["snapped"] = {"start": round(new_start, 1), "end": round(new_end, 1),
                        "ds": round(new_start - c["start"], 1),
                        "de": round(new_end - c["end"], 1)}
        c["start"] = round(new_start, 1)
        c["end"] = round(new_end, 1)
        c["duration"] = round(new_end - new_start, 1)
        c["start_mmss"] = _mmss(new_start)
        c["end_mmss"] = _mmss(new_end)
        # Recompute IoU against matched GT (if any)
        gt_idx, new_iou = _match_gt(new_start, new_end, gts)
        c["matched_gt_index"] = gt_idx if gt_idx >= 0 else None
        c["iou"] = round(new_iou, 3)
        was_ad = c["tag"] in ("TP", "FN")
        c["tag"] = ("TP" if gt_idx >= 0 else "FP")


def _match_gt(start, end, gts, iou_min=0.3):
    best = (-1, 0.0)
    for i, g in enumerate(gts):
        inter = max(0.0, min(end, g[1]) - max(start, g[0]))
        union = max(end, g[1]) - min(start, g[0])
        iou = inter / union if union > 0 else 0
        if iou > best[1]:
            best = (i, iou)
    return (best[0], best[1]) if best[1] >= iou_min else (-1, best[1])


def build_candidates(vid: str, scored: list) -> list[dict]:
    """Clean per-candidate records: one dict per Layer 1 segment."""
    gts = [(s["final_video_start_seconds"], s["final_video_end_seconds"])
           for s in json.loads((GT_DIR / f"{vid}.json").read_text())
                        ["timeline_segments"] if s["type"] == "ad"]
    out = []
    for it in scored:
        s = it["seg"]
        sc = it["score"]
        margin = float(sc["margin_mean"]) if sc.get("n_frames", 0) else None
        prog = float(sc["prog_mean"]) if sc.get("n_frames", 0) else None
        fused = float(s["score"])
        combined = (margin if margin is not None else 0.0) + ALPHA * fused
        predicted = (it["label"] != "drop") and (combined >= THR)
        gt_idx, iou = _match_gt(it["refined_start"], it["refined_end"], gts)
        is_ad = gt_idx >= 0
        tag = ("TP" if predicted and is_ad
               else "FP" if predicted and not is_ad
               else "FN" if (not predicted) and is_ad
               else "")
        # Final decision combining Layer 2 drop + combined threshold:
        #   ad  - predicted as ad (combined >= THR, not dropped)
        #   sub - candidate but below threshold (goes to Layer 3 / discarded)
        #   drop - killed by Layer 2 CLIP filter
        if it["label"] == "drop":
            decision = "drop"
        elif predicted:
            decision = "ad"
        else:
            decision = "sub"
        out.append({
            "video_id": vid,
            "raw_start": round(s["start_s"], 1),
            "raw_end": round(s["end_s"], 1),
            "start": round(it["refined_start"], 1),
            "end": round(it["refined_end"], 1),
            "duration": round(it["refined_end"] - it["refined_start"], 1),
            "start_mmss": _mmss(it["refined_start"]),
            "end_mmss": _mmss(it["refined_end"]),
            "decision": decision,
            "layer2_label": it["label"],
            "margin": round(margin, 4) if margin is not None else None,
            "prog": round(prog, 4) if prog is not None else None,
            "fused": round(fused, 4),
            "combined": round(combined, 4),
            "matched_gt_index": gt_idx if is_ad else None,
            "iou": round(iou, 3),
            "tag": tag,
        })
    return out


def render_markdown(data: dict) -> str:
    lines = [f"# Pipeline candidates\n",
             f"Decision rule: `combined = margin + {ALPHA} × fused`, "
             f"keep if `combined ≥ {THR}`.\n\n",
             f"## Overall\n"]
    o = data["overall"]
    # Candidate-coverage R across all videos
    total_covered = 0
    for vd in data["videos"].values():
        covered = {c["matched_gt_index"] for c in vd["candidates"]
                   if c["layer2_label"] != "drop" and c["matched_gt_index"] is not None}
        total_covered += len(covered)
    cov_R = total_covered / o["total_gt"] if o["total_gt"] else 0
    lines.append(
        f"- **Layer 1 candidate coverage R**: {total_covered}/{o['total_gt']} "
        f"= {cov_R:.2f}  — upper bound on what downstream can recover\n"
        f"- **Final decision P / R / F1**: {o['P']:.2f} / {o['R']:.2f} / {o['F1']:.2f}  "
        f"(TP={o['tp']}, FP={o['fp']}, FN={o['fn']}, pred={o['total_pred']}, gt={o['total_gt']})\n\n"
    )

    for vid, vd in data["videos"].items():
        lines.append(f"## {vid}\n")
        lines.append("**GT ads**: " +
                     ", ".join(f"[{_mmss(g[0])}–{_mmss(g[1])}]" for g in vd["gt"]) + "\n\n")
        # Layer 1 candidate coverage: how many GT ads have at least one
        # non-dropped candidate overlapping (IoU >= 0.3).
        covered = {c["matched_gt_index"] for c in vd["candidates"]
                   if c["layer2_label"] != "drop" and c["matched_gt_index"] is not None}
        cov_R = len(covered) / len(vd["gt"]) if vd["gt"] else 0
        r = vd["metrics"]
        lines.append(
            f"- **Layer 1 candidate coverage**: {len(covered)}/{len(vd['gt'])} "
            f"(R={cov_R:.2f}) — GT ads touched by at least one surviving candidate\n"
            f"- **Final decision** (combined ≥ {THR}): "
            f"P={r['P']:.2f} R={r['R']:.2f} F1={r['F1']:.2f}  "
            f"(TP={r['tp']}, FP={r['fp']}, FN={r['fn']})\n\n"
        )

        # Show ALL segments (kept + dropped), sorted by start time for timeline view
        all_cands = sorted(vd["candidates"], key=lambda c: c["start"])

        n_ad = sum(1 for c in all_cands if c['decision'] == 'ad')
        n_sub = sum(1 for c in all_cands if c['decision'] == 'sub')
        n_drop = sum(1 for c in all_cands if c['decision'] == 'drop')
        lines.append(f"**All {len(all_cands)} Layer 1 candidates** "
                     f"(→ `ad`={n_ad}, `sub`={n_sub}, `drop`={n_drop}; "
                     f"sorted by start time):\n\n")
        lines.append("| # | start | end | dur | decision | margin | prog | fused | "
                     "**combined** | truth | tag |\n")
        lines.append("|---|-------|-----|-----|----------|--------|------|-------|"
                     "--------------|-------|-----|\n")
        for i, c in enumerate(all_cands, 1):
            m = f"{c['margin']:+.3f}" if c['margin'] is not None else "—"
            p = f"{c['prog']:.3f}" if c['prog'] is not None else "—"
            truth = (f"AD{c['matched_gt_index']+1} (IoU={c['iou']:.2f})"
                     if c['matched_gt_index'] is not None else "—")
            dec = c['decision']
            # Visual styling per decision
            if dec == "ad":
                dec_cell = "**AD**"
            elif dec == "drop":
                dec_cell = "_drop_"
            else:
                dec_cell = "sub"
            lines.append(
                f"| {i} | {c['start_mmss']} | {c['end_mmss']} | {c['duration']:.0f}s | "
                f"{dec_cell} | {m} | {p} | {c['fused']:.3f} | "
                f"**{c['combined']:+.3f}** | {truth} | {c['tag']} |\n"
            )

        # Call out losses
        lost_in_drop = [c for c in all_cands
                        if c["layer2_label"] == "drop" and c["matched_gt_index"] is not None]
        fn_in_kept = [c for c in all_cands if c['tag'] == "FN"]
        missed_gt_indices = sorted({c['matched_gt_index']
                                    for c in lost_in_drop + fn_in_kept})
        if missed_gt_indices:
            lines.append(f"\n**Missed GT ads**: " +
                         ", ".join(f"AD{i+1}" for i in missed_gt_indices) + "\n")
            for c in lost_in_drop:
                lines.append(f"- AD{c['matched_gt_index']+1} [{c['start_mmss']}–{c['end_mmss']}] "
                             f"dropped by Layer 2 "
                             f"(margin={c['margin']:+.3f}, prog={c['prog']:.3f})\n")
            for c in fn_in_kept:
                lines.append(f"- AD{c['matched_gt_index']+1} [{c['start_mmss']}–{c['end_mmss']}] "
                             f"below threshold "
                             f"(combined={c['combined']:+.3f} < {THR})\n")
        lines.append("\n---\n\n")
    return "".join(lines)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--all", action="store_true")
    ap.add_argument("--video")
    args = ap.parse_args()

    from .config import VIDEOS_DIR
    vids = (sorted(p.stem for p in VIDEOS_DIR.glob("test_*.mp4"))
            if args.all else [args.video])

    print(f"{'vid':10s}  {'seg':>4s} {'drop':>4s}  {'P':>5s} {'R':>5s} {'F1':>5s}")

    data = {"alpha": ALPHA, "threshold": THR, "videos": {}}
    agg_tp = agg_fp = agg_fn = agg_gt = 0

    for vid in vids:
        scored, _ = rerank_video(vid)
        candidates = build_candidates(vid, scored)
        gts = [(s["final_video_start_seconds"], s["final_video_end_seconds"])
               for s in json.loads((GT_DIR / f"{vid}.json").read_text())
                             ["timeline_segments"] if s["type"] == "ad"]

        # Snap predicted-ad boundaries to nearest scene cut / black frame
        snap_candidate_boundaries(candidates, vid, gts)

        # Per-video metrics (using only predicted=True candidates)
        tp = sum(1 for c in candidates if c["tag"] == "TP")
        fp = sum(1 for c in candidates if c["tag"] == "FP")
        fn = len(gts) - tp
        P = tp / (tp + fp) if (tp + fp) else 0
        R = tp / len(gts) if gts else 0
        F1 = 2 * P * R / (P + R) if (P + R) else 0

        n_drop = sum(1 for c in candidates if c["layer2_label"] == "drop")
        print(f"{vid:10s}  {len(candidates):>4d} {n_drop:>4d}  "
              f"{P:>5.2f} {R:>5.2f} {F1:>5.2f}")

        data["videos"][vid] = {
            "gt": gts,
            "metrics": {"P": round(P,3), "R": round(R,3), "F1": round(F1,3),
                        "tp": tp, "fp": fp, "fn": fn},
            "candidates": candidates,
        }
        agg_tp += tp; agg_fp += fp; agg_fn += fn; agg_gt += len(gts)

    total_pred = agg_tp + agg_fp
    P = agg_tp / total_pred if total_pred else 0
    R = agg_tp / agg_gt if agg_gt else 0
    F1 = 2 * P * R / (P + R) if (P + R) else 0
    data["overall"] = {"tp": agg_tp, "fp": agg_fp, "fn": agg_fn,
                       "total_pred": total_pred, "total_gt": agg_gt,
                       "P": round(P,3), "R": round(R,3), "F1": round(F1,3)}

    if args.all:
        print(f"\nOverall: P={P:.2f} R={R:.2f} F1={F1:.2f}  "
              f"(TP={agg_tp}, FP={agg_fp}, FN={agg_fn})")

    # segments.md + segments.json: ALL candidate segments (ad/sub/drop) —
    # the raw material humans and debugging tools look at.
    (OUTPUT_DIR / "segments.md").write_text(render_markdown(data))
    flat = []
    for vid, vd in data["videos"].items():
        for c in vd["candidates"]:
            flat.append(c)
    (OUTPUT_DIR / "segments.json").write_text(json.dumps(flat, indent=2))

    # candidates.json: ONLY segments judged as ad — this is the handoff for
    # the next layer (VLM rerank / downstream consumers).
    ads_only = [c for c in flat if c["decision"] == "ad"]
    handoff = {
        "alpha": ALPHA,
        "threshold": THR,
        "overall": data["overall"],
        "per_video": {vid: vd["metrics"] for vid, vd in data["videos"].items()},
        "ads": ads_only,
    }
    (OUTPUT_DIR / "candidates.json").write_text(json.dumps(handoff, indent=2))

    print(f"\nWrote: {OUTPUT_DIR/'segments.md'} (human view — all segments)")
    print(f"Wrote: {OUTPUT_DIR/'segments.json'} (all segments, flat)")
    print(f"Wrote: {OUTPUT_DIR/'candidates.json'} (ads only — handoff for next layer)")


if __name__ == "__main__":
    main()
