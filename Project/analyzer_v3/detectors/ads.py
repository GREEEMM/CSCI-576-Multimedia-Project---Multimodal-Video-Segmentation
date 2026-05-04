"""ads detector — wraps the analyzer_v2 ad pipeline as a black box.

v2.1 is frozen at F1@IoU≥0.7 = 0.781. v3's M4 lifts it whole-hog:
  Stage 1: 7 signals + FM Layer 1.5 refine + CLIP rerank → ad/sub/drop
  Stage 2a: video overview (Qwen3-VL)
  Stage 2b/c: per-candidate VLM adjudicator + filter_kept_ads decision table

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


NOVELTY_OVERRIDE_MIN = 0.20   # mirror Stage2Config.novelty_score_ref


def _drop_host_keyword_hallucinations(ads_raw: list[dict], overview_path: Path,
                                        verbose: bool = True) -> list[dict]:
    """Filter VLM is_ad=True candidates whose brand_hint references host
    topic_keywords (e.g. "Minions" / "LASER" in a Despicable Me video).

    Generic principle, not test-set tuned: when VLM's "brand_hint" is
    actually the host's own characters / show elements, the candidate is
    a visual hallucination on cartoon/show content that LOOKS ad-like
    (in-universe NBC Jumbotron, video-game weapon-select screen, etc.),
    not a real inserted commercial.

    Real-ad brand_hints reference EXTERNAL brands / products that the
    host overview never mentions ("iPhone", "Doritos", "Heinz", "IKEA").
    Cross-reference VLM's brand_hint against `topic_keywords` from
    overview.json — if any keyword (≥ 4 chars to avoid generic-word
    coincidence) appears as a whole word in the brand_hint, drop.

    Novelty escape (added after upload_00008 incident, refined after
    test_008 cold-run regression): the overview generator can leak ad
    content into topic_keywords when it samples a frame from inside an
    ad region (it can't tell host vs ad apart, sparse sampling). When
    that happens, real ads whose brand_hint contains the leaked keyword
    would all be killed by this filter.

    Mitigation: if `clip_novelty` is strong (≥ NOVELTY_OVERRIDE_MIN),
    the candidate is visually distinct from the rest of the video — strong
    evidence it's an inserted clip, not a host-content hallucination.

    Why clip_novelty alone (not clip OR clap, not clip AND clap):
      - Real ads have HIGH clip_n almost by definition — they're
        independently-produced footage spliced into the host. Even if
        audio happens to overlap with host themes (e.g. test_008's
        football-game ad inserted into a USC student vlog where the
        host already has stadium audio — clap_n=0.02), the visual
        shot grammar / lighting / camera identity differs.
      - In-universe hallucinations (e.g. test_006's "gaming PC
        performance overlay" inside an MKBHD PC-build video) have LOW
        clip_n — the host literally shot the same kind of content,
        so the visual centroid doesn't move. clap_n can spike
        misleadingly on a scene-cut audio change, so AND/OR with clap
        is unreliable.
      - clip_n is the cleanest discriminator on dev.

    Mirrors the signal-reviewer's "strong novelty overrides VLM text
    uncertainty" philosophy (see `_signal_score` in adjudicator.py). Sits
    AFTER VLM accepted the ad, so we deferentially override this text
    heuristic when there's hard structural visual evidence.
    """
    if not overview_path.exists():
        return ads_raw
    overview = json.loads(overview_path.read_text())
    keywords = [str(k).strip().lower() for k in overview.get("topic_keywords", [])]
    keywords = [k for k in keywords if len(k) >= 4]  # skip "spy" / "ad" etc.
    if not keywords:
        return ads_raw

    import re
    out = []
    for a in ads_raw:
        bh = (a.get("brand_hint") or "").lower()
        match = next(
            (k for k in keywords
             if re.search(r"\b" + re.escape(k) + r"\b", bh)),
            None,
        )
        if match is None:
            out.append(a)
            continue
        # brand cites host keyword — check novelty escape before dropping
        contrib = a.get("contributions") or {}
        clip_n = float(contrib.get("clip_novelty", 0.0) or 0.0)
        clap_n = float(contrib.get("clap_novelty", 0.0) or 0.0)
        if clip_n >= NOVELTY_OVERRIDE_MIN:
            if verbose:
                print(f"  [ads] keep ad [{a['start']:.1f},{a['end']:.1f}] "
                      f"despite brand_hint citing host keyword {match!r} — "
                      f"novelty override (clip={clip_n:.2f}, clap={clap_n:.2f}); "
                      f"likely overview leaked ad content into topic_keywords")
            out.append(a)
            continue
        if verbose:
            print(f"  [ads] drop hallucination ad [{a['start']:.1f},"
                  f"{a['end']:.1f}] — brand_hint cites host topic keyword "
                  f"{match!r}: {a.get('brand_hint','')[:60]!r}")
    return out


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
    # Filter out VLM-hallucination ads where brand_hint cites host topic
    # keywords (e.g. "Minions" / "LASER" inside a Despicable Me video).
    overview_path = out_dir / "overview.json"
    ads_raw = _drop_host_keyword_hallucinations(ads_raw, overview_path,
                                                  verbose=verbose)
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
            # short VLM-I-dunno artifact past the "short + empty brand" rule.
            "_orig_duration": round(float(a["end"]) - float(a["start"]), 3),
        })
    # v3 boundary refinement: walk outward from the original prediction
    # while content remains more ad-like than program-like (CLIP+CLAP
    # embedding similarity). Fixes the inward bias from frame_match
    # snapping past fades. We refine ALL surviving candidates; run.py's
    # spurious-ad guard uses _orig_duration to make pre-refine decisions
    # so an expansion can't sneak short VLM-I-dunno artifacts past the guard.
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
