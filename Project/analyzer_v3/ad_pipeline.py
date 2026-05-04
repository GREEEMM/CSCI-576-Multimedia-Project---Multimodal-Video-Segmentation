"""ad_pipeline — orchestrator for analyzer_v3's ad-detection backbone.

(Originally named `analyzer_v2.main`; merged into v3 as a first-class
module, modify freely.)

Stages:
  1. Candidate generation — 7 rule-based signals + weighted fusion +
     Layer 1.5 frame_match boundary refine + CLIP rerank, decision
     ∈ {ad, sub, drop}. Stage 1 keeps {ad, sub}.
  2. VLM adjudication — Qwen3-VL overview + per-candidate verdict, then
     filter_kept_ads (see adjudicator.py for the decision table:
     trust-VLM, dual-novelty rescue, multi-signal rescue, near-miss
     combined rescue, all gated by structural-non-ad reason check).

(Stage 3 was removed during v2 iteration — Layer 1.5 now produces
boundaries tight enough that CLIP-margin hysteresis was net-negative.
See `analyzer_v2/ITERATION_LOG.md` for v2-era history.)

Output: segments.json in the v1 schema (ad vs core-content regions).
v3 wraps this via `analyzer_v3/detectors/ads.py`, which then runs the
CLIP+CLAP boundary refiner from `ad_boundary_refine.py` on top.

Usage from Project/ root (standalone, normally called via run.py):
    .venv/bin/python -m analyzer_v3.ad_pipeline --video test_001 --run-name t001
"""
from __future__ import annotations
import argparse
import json
import logging
import subprocess
import time
from dataclasses import dataclass, asdict
from pathlib import Path

from .adjudicator import Verdict, adjudicate_candidates, filter_kept_ads
from .config import Config, gt_path, run_dir, video_path
from .evaluate import evaluate, print_report
from .overview import format_overview_block, generate_overview
from .stage1 import load_ts_candidates, write_candidates


@dataclass
class AdPrediction:
    """Final per-ad prediction (post-Stage-2 filter). No boundary
    refinement beyond what Stage 1 produces — Layer 1.5 already tightens.
    """
    start: float
    end: float
    brand_hint: str
    confidence: float
    reason: str
    # Carried forward from the candidate so downstream filters
    # (e.g. _drop_host_keyword_hallucinations) can use signal evidence
    # to override pure-text heuristics. Optional — empty dict if missing.
    contributions: dict = None

    def to_dict(self) -> dict:
        d = asdict(self)
        if d.get("contributions") is None:
            d["contributions"] = {}
        return d


def _get_duration(path: str) -> float:
    out = subprocess.check_output(
        ["ffprobe", "-v", "error", "-show_entries", "format=duration",
         "-of", "default=noprint_wrappers=1:nokey=1", path]
    )
    return float(out.decode().strip())


def _verdicts_to_ads(kept: list[Verdict]) -> list[AdPrediction]:
    return [
        AdPrediction(
            start=float(v.candidate["start"]),
            end=float(v.candidate["end"]),
            brand_hint=v.brand_hint,
            confidence=v.ad_confidence,
            reason=v.reason,
            contributions=v.candidate.get("contributions") or {},
        )
        for v in kept
    ]


def _segments_from_ads(ads: list[AdPrediction], duration: float) -> list[dict]:
    """Build v1-schema segments.json: non-content = ads, rest = core-content."""
    ads_sorted = sorted(ads, key=lambda a: a.start)
    segs: list[dict] = []
    cursor = 0.0
    for a in ads_sorted:
        if a.start > cursor + 0.01:
            segs.append({
                "start": round(cursor, 2),
                "end": round(a.start, 2),
                "category": "core-content",
                "type": "chapter",
                "title": "Core content",
                "confidence": 0.5,
            })
        segs.append({
            "start": round(a.start, 2),
            "end": round(a.end, 2),
            "category": "non-content",
            "type": "sponsorship",
            "title": f"Ad: {a.brand_hint}" if a.brand_hint else "Ad",
            "confidence": round(a.confidence, 3),
        })
        cursor = max(cursor, a.end)
    if cursor < duration - 0.01:
        segs.append({
            "start": round(cursor, 2),
            "end": round(duration, 2),
            "category": "core-content",
            "type": "chapter",
            "title": "Core content",
            "confidence": 0.5,
        })
    return segs


def _load_verdicts(out_dir: Path) -> list[Verdict]:
    rows = json.loads((out_dir / "verdicts.json").read_text())
    return [
        Verdict(
            candidate=r["candidate"],
            is_ad=r["is_ad"],
            ad_confidence=r["ad_confidence"],
            brand_hint=r.get("brand_hint", ""),
            reason=r.get("reason", ""),
            raw=r.get("raw", ""),
            gen_seconds=r.get("gen_seconds", 0.0),
        )
        for r in rows
    ]


def run_one(video_id: str, run_name: str, cfg: Config,
            skip_eval: bool = False,
            resume_from_verdicts: bool = False) -> None:
    t_all = time.time()
    # video_path() honors process-level overrides set by run.py's main()
    # when invoked with --video-path (frontend mode), so the ad pipeline
    # doesn't need to know whether the path comes from VIDEOS_DIRS or
    # the frontend's <base>/videos/ dir.
    v_path = video_path(video_id)
    if not v_path.exists():
        raise FileNotFoundError(f"video not found: {v_path}")
    duration = _get_duration(str(v_path))
    logging.info(f"[main] {video_id}  duration={duration:.1f}s")

    out_dir = run_dir(run_name)

    if resume_from_verdicts and (out_dir / "verdicts.json").exists():
        logging.info(f"[main] resume-from-verdicts: reading "
                      f"{out_dir / 'verdicts.json'}")
        verdicts = _load_verdicts(out_dir)
        # Re-attach contributions from current TS data (verdicts may have
        # been written before stage1.py knew how to populate them).
        candidates = load_ts_candidates(video_id, cfg.stage1)
        contrib_by_key = {(c.start, c.end): c.contributions
                           for c in candidates}
        for v in verdicts:
            key = (v.candidate.get("start"), v.candidate.get("end"))
            v.candidate["contributions"] = contrib_by_key.get(
                key, v.candidate.get("contributions", {}))
        kept = filter_kept_ads(verdicts, cfg.stage2)
        logging.info(f"[main] loaded {len(verdicts)} verdicts; "
                      f"{len(kept)} kept")
    else:
        # Stage 1
        t0 = time.time()
        candidates = load_ts_candidates(video_id, cfg.stage1)
        write_candidates(out_dir / "candidates.json", candidates)
        logging.info(f"[main] Stage 1: {len(candidates)} candidates "
                      f"({time.time() - t0:.1f}s)")

        # Stage 2a — overview
        t0 = time.time()
        overview = generate_overview(str(v_path), video_id, duration, out_dir,
                                       cfg.stage2)
        overview_block = format_overview_block(overview)
        logging.info(f"[main] Stage 2a: overview "
                      f"type={overview.get('video_type','?')!r}  "
                      f"({time.time() - t0:.1f}s)")

        # Stage 2b/2c — adjudicator
        t0 = time.time()
        verdicts = adjudicate_candidates(
            str(v_path), video_id, duration, candidates,
            overview_block, out_dir, cfg.stage2,
        )
        kept = filter_kept_ads(verdicts, cfg.stage2)
        logging.info(
            f"[main] Stage 2b/c: {len(kept)}/{len(verdicts)} kept "
            f"({time.time() - t0:.1f}s)"
        )

    # Build final ad predictions from kept verdicts (candidate boundaries,
    # already tightened by Stage 1 Layer 1.5)
    ads = _verdicts_to_ads(kept)
    (out_dir / "localized.json").write_text(
        json.dumps([a.to_dict() for a in ads], indent=2, ensure_ascii=False)
    )

    # Segments
    segs = _segments_from_ads(ads, duration)
    (out_dir / "segments.json").write_text(
        json.dumps(segs, indent=2, ensure_ascii=False)
    )
    logging.info(f"[main] {len(segs)} segments written ({len(ads)} ads)")

    # Eval
    if not skip_eval:
        gt = gt_path(video_id)
        if gt.exists():
            pred_ads = [{"start": a.start, "end": a.end,
                          "brand_hint": a.brand_hint}
                         for a in ads]
            report = evaluate(pred_ads, gt, video_id, iou_threshold=0.3)
            (out_dir / "eval.json").write_text(
                json.dumps(report.to_dict(), indent=2, ensure_ascii=False)
            )
            print_report(report)
        else:
            logging.warning(f"[main] no GT at {gt}; skipping eval")

    logging.info(f"[main] {video_id} DONE in {time.time() - t_all:.1f}s")


def _configure_logging(level: str) -> None:
    logging.basicConfig(
        level=getattr(logging, level.upper(), logging.INFO),
        format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
        datefmt="%H:%M:%S",
    )


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--video", required=True,
                    help="video ID (e.g. test_001)")
    ap.add_argument("--run-name", required=True,
                    help="subdir name under analyzer_v3/output/")
    ap.add_argument("--log-level", default="INFO")
    ap.add_argument("--skip-eval", action="store_true")
    ap.add_argument("--resume-from-verdicts", action="store_true",
                    help="skip Stage 1/2a/2b; reuse verdicts.json if present")
    args = ap.parse_args()

    _configure_logging(args.log_level)
    cfg = Config()
    run_one(args.video, args.run_name, cfg,
             skip_eval=args.skip_eval,
             resume_from_verdicts=args.resume_from_verdicts)


if __name__ == "__main__":
    main()
