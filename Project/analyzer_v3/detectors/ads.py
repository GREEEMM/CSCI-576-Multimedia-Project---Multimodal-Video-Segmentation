"""ads detector — wraps the analyzer_v2 ad pipeline as a black box.

v2.1 is frozen at F1@IoU≥0.7 = 0.781. v3's M4 lifts it whole-hog:
  Stage 1: 7 signals + FM Layer 1.5 refine + CLIP rerank → ad/sub/drop
  Stage 2a: video overview (Qwen3-VL)
  Stage 2b/c: per-candidate VLM adjudicator + Fix A + Fix C

This wrapper:
  - Calls `analyzer_v2.main.run_one` with a v3-specific run_name
  - Reads `localized.json` (final ad list)
  - Adapts the schema to v3's segments.json format

Caching: v2's per-video signal / embedding / shot caches are reused
automatically (they're keyed by video_id, not run_name). The only re-work
on subsequent calls with same video is the VLM overview + adjudicator.
We skip even those if a previous v3-named run output exists.
"""
from __future__ import annotations

import json
import logging
import sys
import time
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]   # …/Project
sys.path.insert(0, str(REPO))

from analyzer_v3.ad_pipeline import run_one as ad_pipeline_run
from analyzer_v3.config import Config, run_dir
from analyzer_v3.detectors import ad_boundary_refine

logger = logging.getLogger(__name__)


def detect(video_id: str, *, force: bool = False,
            verbose: bool = True) -> list[dict]:
    """Run v2 ad pipeline on the video, return list of ad segments
    in v3 schema."""
    run_name = f"v3_{video_id}"
    out_dir = run_dir(run_name)
    localized_path = out_dir / "localized.json"

    if force or not localized_path.exists():
        if verbose:
            print(f"  [ads] running v2 pipeline (run_name={run_name}) ...")
        t0 = time.time()
        ad_pipeline_run(video_id, run_name, Config(), skip_eval=True)
        if verbose:
            print(f"  [ads] v2 pipeline done in {time.time()-t0:.1f}s")
    else:
        if verbose:
            print(f"  [ads] reusing cached output at {localized_path}")

    if not localized_path.exists():
        raise RuntimeError(f"v2 pipeline did not produce {localized_path}")

    ads_raw = json.loads(localized_path.read_text())
    out: list[dict] = []
    for a in ads_raw:
        brand = (a.get("brand_hint") or "").strip()
        title = f"Ad: {brand[:60]}" if brand else "Advertisement"
        out.append({
            "start": round(float(a["start"]), 3),
            "end": round(float(a["end"]), 3),
            "type": "sponsorship",
            "category": "non-content",
            "title": title,
            "confidence": round(float(a.get("confidence", 0.9)), 3),
            # Original duration before any v3 refinement — used by run.py's
            # spurious-ad guard so that a refiner expansion can't slip a
            # short Fix-A artifact past the "short + empty brand" rule.
            "_orig_duration": round(float(a["end"]) - float(a["start"]), 3),
        })
    # v3 boundary refinement: walk outward from the original prediction
    # while content remains more ad-like than program-like (CLIP+CLAP
    # embedding similarity). Fixes the inward bias from frame_match
    # snapping past fades. We refine ALL surviving candidates; run.py's
    # spurious-ad guard uses _orig_duration to make pre-refine decisions
    # so an expansion can't sneak short Fix-A artifacts past the guard.
    ad_boundary_refine.refine_all(out, video_id, verbose=verbose)
    if verbose:
        print(f"  [ads] {len(out)} ads (post-refine):")
        for s in out:
            print(f"    [{s['start']:.1f}, {s['end']:.1f}] "
                  f"conf={s['confidence']:.2f} {s['title']!r}")
    return out


if __name__ == "__main__":
    import argparse
    logging.basicConfig(level=logging.INFO,
                         format="%(asctime)s %(levelname)s %(name)s: %(message)s")
    ap = argparse.ArgumentParser()
    ap.add_argument("video_id")
    ap.add_argument("--force", action="store_true")
    args = ap.parse_args()
    segs = detect(args.video_id, force=args.force)
    print(json.dumps(segs, indent=2))
