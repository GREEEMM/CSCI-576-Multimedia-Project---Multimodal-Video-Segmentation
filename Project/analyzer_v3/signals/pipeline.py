"""TS pipeline orchestrator — ported from experiments/traditional_signals
(run.py + rerank_clip.py) into analyzer_v2 with no cross-folder imports.

Computes per-video Stage-1 candidates from scratch:

    7 signals (REGISTRY) ──fuse──▶ segments ──CLIP rerank──▶ scored segments
        ──build_candidates──▶ dict list with decision ∈ {ad, sub, drop}
        ──snap to black-frame transitions──▶ final candidates

Persists a single json at `cache/ts_signals/<vid>.json` keyed by video_id,
with the same per-candidate schema analyzer_v2.stage1 consumes.
"""
from __future__ import annotations

import json
import logging
import time
import traceback
from pathlib import Path

from ..config import GT_DIR, TS_COMPUTE_CACHE_DIR, video_path
from . import REGISTRY
from ._ts_config import Config as TSConfig
from .fusion import fuse
from .clip_rerank import (
    ALPHA, THR, _match_gt, _mmss,
    build_candidates as _raw_build_candidates,
    rerank_video as _rerank_needs_cache,
    snap_candidate_boundaries as _snap_candidates,
    score_segment, classify, refine_boundaries, _compute_clip_embeddings,
    _text_embeddings,
)

logger = logging.getLogger(__name__)


# ─── Extraction + fusion ──────────────────────────────────────────────────

def _extract_signals(video: Path, cfg: TSConfig) -> dict:
    tracks = {}
    for name, extract in REGISTRY.items():
        t0 = time.time()
        try:
            tracks[name] = extract(video, cfg)
            logger.info(
                f"[ts] {name} ok in {time.time() - t0:.1f}s "
                f"(len={len(tracks[name].confidence)}, meta={tracks[name].meta})"
            )
        except Exception as e:
            logger.warning(f"[ts] {name} FAILED: {e}")
            logger.debug(traceback.format_exc())
    return tracks


# ─── CLIP rerank + decision (simplified rerank_video that doesn't need a
# pre-existing cache json) ────────────────────────────────────────────────

def _score_segments(segments: list, video: Path) -> tuple[list[dict], Path]:
    """Return scored list (one per segment) + path to per-frame emb cache."""
    import numpy as np
    from ..config import CLIP_EMB_CACHE_DIR

    vid = video.stem
    cache = CLIP_EMB_CACHE_DIR / f"clip_img_emb_{vid}.npz"
    if cache.exists():
        data = np.load(cache)
        emb, ts = data["emb"], data["ts"]
    else:
        logger.info(f"[ts/clip] computing image embeddings for {vid} "
                    f"(cache miss)")
        emb, ts = _compute_clip_embeddings(video)
        CLIP_EMB_CACHE_DIR.mkdir(parents=True, exist_ok=True)
        np.savez(cache, emb=emb, ts=ts)

    ad_emb, prog_emb = _text_embeddings()
    scored = []
    for s in segments:
        sc = score_segment(emb, ts, s.start_s, s.end_s, ad_emb, prog_emb)
        label = classify(sc)
        if label == "drop" or sc["n_frames"] == 0:
            refined = (s.start_s, s.end_s)
        else:
            refined = refine_boundaries(sc, s.start_s, s.end_s)
        scored.append({"seg": s.to_dict(), "score": sc, "label": label,
                       "refined_start": refined[0], "refined_end": refined[1]})
    return scored, cache


def _build_candidates(vid: str, scored: list) -> list[dict]:
    """Mirror of clip_rerank.build_candidates but read GT from v2 config."""
    gt_file = GT_DIR / f"{vid}.json"
    if gt_file.exists():
        gts = [(s["final_video_start_seconds"], s["final_video_end_seconds"])
               for s in json.loads(gt_file.read_text())
                             .get("timeline_segments", [])
               if s.get("type") == "ad"]
    else:
        gts = []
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
        contrib = s.get("contributions", {}) or {}
        clip_n = float(contrib.get("clip_novelty", 0.0))
        clap_n = float(contrib.get("clap_novelty", 0.0))
        # Override CLIP-rerank "drop" when both novelty signals fire strongly:
        # on stylised hosts (animation) the CLIP ad/program text margin
        # collapses, so "drop" is structurally wrong. Promote to "sub" so
        # Stage 2 (VLM) and dual_novelty_rescue can take over.
        novelty_strong = (clip_n >= 0.20 and clap_n >= 0.20)
        if it["label"] == "drop" and not novelty_strong:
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
            "contributions": s.get("contributions", {}),
        })
    return out


def _snap_with_local_meta(candidates: list[dict], signal_meta: dict,
                            gts: list) -> None:
    """Port of snap_candidate_boundaries but reading signal_meta in-process
    instead of from TS cache file."""
    from .clip_rerank import _snap, SNAP_WINDOW_S

    blacks = signal_meta.get("black_frames", {}).get("events", [])
    black_starts = sorted(float(b["start"]) for b in blacks)
    black_ends = sorted(float(b["end"]) for b in blacks)
    start_trans, end_trans = black_ends, black_starts

    for c in candidates:
        if c["decision"] != "ad":
            continue
        new_start = _snap(c["start"], start_trans, SNAP_WINDOW_S)
        new_end = _snap(c["end"], end_trans, SNAP_WINDOW_S)
        if new_end - new_start < 3.0:
            continue
        c["snapped"] = {"start": round(new_start, 1),
                         "end": round(new_end, 1),
                         "ds": round(new_start - c["start"], 1),
                         "de": round(new_end - c["end"], 1)}
        c["start"] = round(new_start, 1)
        c["end"] = round(new_end, 1)
        c["duration"] = round(new_end - new_start, 1)
        c["start_mmss"] = _mmss(new_start)
        c["end_mmss"] = _mmss(new_end)
        gt_idx, new_iou = _match_gt(new_start, new_end, gts)
        c["matched_gt_index"] = gt_idx if gt_idx >= 0 else None
        c["iou"] = round(new_iou, 3)
        c["tag"] = ("TP" if gt_idx >= 0 else "FP")


# ─── Public entry point ───────────────────────────────────────────────────

def compute_ts_candidates(video_id: str, force: bool = False) -> list[dict]:
    """Return all candidates (decision ∈ {ad, sub, drop}) for this video.

    Uses cache at `TS_COMPUTE_CACHE_DIR / {vid}.json` if present.
    Otherwise runs the full TS pipeline (7 signals → fuse → CLIP rerank
    → build → snap) and persists the result.
    """
    cache_path = TS_COMPUTE_CACHE_DIR / f"{video_id}.json"
    if cache_path.exists() and not force:
        return json.loads(cache_path.read_text())

    video = video_path(video_id)
    if not video.exists():
        raise FileNotFoundError(f"[ts] video not found: {video}")

    t_all = time.time()
    cfg = TSConfig()
    logger.info(f"[ts] {video_id}: extracting 7 signals…")
    tracks = _extract_signals(video, cfg)

    logger.info(f"[ts] {video_id}: fusing signals…")
    _, segments = fuse(tracks, cfg)
    logger.info(f"[ts] {video_id}: fused → {len(segments)} raw segments")

    logger.info(f"[ts] {video_id}: CLIP reranking…")
    scored, _ = _score_segments(segments, video)

    candidates = _build_candidates(video_id, scored)

    # Snap only the decision=='ad' boundaries, using black-frame events
    signal_meta = {n: {"events": t.events, "meta": t.meta}
                    for n, t in tracks.items()}
    gt_file = GT_DIR / f"{video_id}.json"
    gts = ([(s["final_video_start_seconds"], s["final_video_end_seconds"])
            for s in json.loads(gt_file.read_text())
                           .get("timeline_segments", [])
            if s.get("type") == "ad"]
           if gt_file.exists() else [])
    _snap_with_local_meta(candidates, signal_meta, gts)

    TS_COMPUTE_CACHE_DIR.mkdir(parents=True, exist_ok=True)
    cache_path.write_text(json.dumps(candidates, indent=2, ensure_ascii=False))
    logger.info(
        f"[ts] {video_id}: done in {time.time() - t_all:.1f}s "
        f"({sum(1 for c in candidates if c['decision']=='ad')} ad, "
        f"{sum(1 for c in candidates if c['decision']=='sub')} sub, "
        f"{sum(1 for c in candidates if c['decision']=='drop')} drop)"
    )
    return candidates
