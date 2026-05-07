"""analyzer_v3 — full pipeline driver.

Runs all 5 non-content detectors + content segmenter + VLM titler:
  silence_black + repetition + intro/outro + ads (v2 lift)
  → priority merge → chapter subdivision + titler
  → segments.json (v3 schema covering [0, duration])

Usage (from Project/):
    .venv/bin/python -m analyzer_v3.run test_001
    .venv/bin/python -m analyzer_v3.run test_001 test_002 test_003

Each video produces:
  analyzer_v3/output/<video_id>/segments.json   final v3 schema
  analyzer_v3/output/<video_id>/eval.json       per-type IoU report
"""
from __future__ import annotations

import argparse
import concurrent.futures
import json
import os
import sys
import time
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
OUT_ROOT = Path(__file__).resolve().parent / "output"

from analyzer_v3.asr import get_transcript
from analyzer_v3.config import gt_path, video_path, set_video_path_override
from analyzer_v3.detectors import silence_black as det_sb
from analyzer_v3.detectors import repetition as det_rep
from analyzer_v3.detectors import intro_outro as det_io
from analyzer_v3.detectors import ads as det_ads
from analyzer_v3.detectors import content as det_content
from analyzer_v3 import eval as eval_mod
from analyzer_v3.pipeline import (
    PRIORITY, ffprobe_duration, fill_with_chapters, merge_with_priority,
)

# Parallelize Pass 1 (silence_black) + Pass 1 (repetition) + Pass 2's
# Whisper transcription. The three are independent reads of the same mp4
# (no shared mutable state), and Whisper-on-MLX releases the GIL during
# inference so CPU-bound ffmpeg work runs concurrently. Set
# `DISABLE_PARALLEL_PREPROCESS=1` env var to fall back to fully serial.
PARALLEL_PREPROCESS = os.environ.get("DISABLE_PARALLEL_PREPROCESS", "") not in ("1", "true", "yes")


def _filter_spurious_ads(ads: list[dict], non_content: list[dict]) -> list[dict]:
    """Drop spurious ads:
      - Rule B (any conf): ad midpoint falls inside an intro/outro segment.
        intro/outro detector is binary-VLM-confirmed and more specific than the
        ad pipeline's multi-signal fusion; if both fired, intro/outro wins.
        Midpoint (vs fully-inside or IoU≥X): sponsor FP boundaries often spill
        slightly past the intro (e.g. test_001 sponsor [4,18] vs intro [0,15.2]),
        so fully-inside misses the case; IoU≥X needs a tunable threshold.
        Midpoint is parameter-free and cleanly captures "this ad lives in the
        intro/outro region".
      - Rule A (low conf < 0.5): overlap with silence_black/repetition ≥ 1s →
        the silence/rep detector already explains the Stage 1 signal.
      - Rule C (low conf < 0.5): empty brand_hint AND short (< 20s) → ad
        was kept by adjudicator's "VLM I-dunno + dec=ad" path on a quiet
        moment with no concrete brand recognition; treat as artifact.
    """
    out: list[dict] = []
    for a in ads:
        conf = a.get("confidence", 1.0)

        spurious = False
        midpoint = (a["start"] + a["end"]) / 2.0
        for nc in non_content:
            if nc["type"] not in ("intro", "outro"):
                continue
            if nc["start"] <= midpoint <= nc["end"]:
                print(f"  [ads] drop ad [{a['start']:.1f},"
                      f"{a['end']:.1f}] conf={conf:.2f} — midpoint inside "
                      f"{nc['type']} [{nc['start']:.1f},{nc['end']:.1f}] "
                      f"(intro/outro detector is more specific)")
                spurious = True
                break
        if spurious:
            continue

        if conf >= 0.5:
            out.append(a)
            continue
        # Use the ORIGINAL pre-refine duration so the boundary refiner
        # can't sneak short artifacts past this guard by widening them
        # past 20s.
        ad_dur = max(0.001, float(a.get("_orig_duration", a["end"] - a["start"])))
        title = a.get("title", "")
        empty_brand = title == "Advertisement"   # ads.detect emits this when brand_hint is empty

        spurious = False

        # Rule A: overlap with silence_black/repetition
        for nc in non_content:
            if nc["type"] not in ("silence_black", "repetition"):
                continue
            inter = max(0.0,
                        min(a["end"], nc["end"]) - max(a["start"], nc["start"]))
            if inter >= 1.0:
                print(f"  [ads] drop low-conf ad [{a['start']:.1f},"
                      f"{a['end']:.1f}] conf={conf:.2f} — explained by "
                      f"{nc['type']} [{nc['start']:.1f},{nc['end']:.1f}] "
                      f"(overlap {inter:.1f}s)")
                spurious = True
                break
        if spurious:
            continue

        # Rule C: short, empty brand_hint — likely a "VLM I-dunno + dec=ad"
        # artifact (adjudicator kept on a quiet moment without recognizing a
        # specific brand).
        if empty_brand and ad_dur < 20.0:
            print(f"  [ads] drop low-conf ad [{a['start']:.1f},"
                  f"{a['end']:.1f}] conf={conf:.2f} — short ({ad_dur:.0f}s) "
                  f"with no brand_hint (likely VLM-I-dunno artifact)")
            continue

        out.append(a)
    return out


def run_one(video_id: str, *,
             skip_repetition: bool = False,
             skip_silence_black: bool = False,
             skip_intro_outro: bool = False,
             skip_ads: bool = False,
             skip_content: bool = False,
             force_ads: bool = False,
             segments_out_override: Path | None = None) -> dict:
    print(f"\n{'='*70}\n>>> {video_id}")
    # video_path() honors the process-level override registry set by main()
    # when --video-path is provided (frontend mode). Falls back to the
    # VIDEOS_DIRS search for the maintainer-CLI flow.
    video = video_path(video_id)
    info = gt_path(video_id)
    if not video.exists():
        sys.exit(f"video missing: {video}")

    t_total = time.time()
    duration = ffprobe_duration(video)
    non_content: list[dict] = []

    # ─── Pass 1+2 parallel pre-process ────────────────────────────────
    # silence_black / repetition / Whisper all read-only on the same mp4
    # and don't interact, so we run them concurrently. Whisper writes its
    # transcript to cache/transcripts/<id>.json so intro_outro's later
    # get_transcript() call hits the cache and returns instantly.
    sb_result: list[dict] = []
    rep_result: list[dict] = []
    if PARALLEL_PREPROCESS and not (skip_silence_black and skip_repetition and skip_intro_outro):
        active = []
        if not skip_silence_black: active.append("silence_black")
        if not skip_repetition:    active.append("repetition")
        if not skip_intro_outro:   active.append("whisper")
        # Print the [parallel] prefix BEFORE submitting work so the frontend
        # stage badge transitions before any inner detector prints arrive.
        print(f"  [parallel] running {' + '.join(active)} concurrently",
              flush=True)
        t_par = time.time()
        with concurrent.futures.ThreadPoolExecutor(max_workers=3) as pool:
            fut_sb = pool.submit(det_sb.detect, video) if not skip_silence_black else None
            fut_rep = pool.submit(det_rep.detect, video) if not skip_repetition else None
            fut_whisper = pool.submit(get_transcript, video_id, duration) if not skip_intro_outro else None
            # Wait for all three. .result() re-raises any exception so a
            # crash in one thread propagates up cleanly.
            if fut_sb is not None:      sb_result = fut_sb.result()
            if fut_rep is not None:     rep_result = fut_rep.result()
            if fut_whisper is not None: fut_whisper.result()  # cached to disk
        print(f"  [parallel] all done in {time.time()-t_par:.1f}s",
              flush=True)
    else:
        # Serial fallback (DISABLE_PARALLEL_PREPROCESS=1).
        if not skip_silence_black:
            sb_result = det_sb.detect(video)
        if not skip_repetition:
            rep_result = det_rep.detect(video)
        # Whisper runs lazily inside intro_outro.detect() below.

    # Emit summary lines downstream consumers (frontend stage badge,
    # eval table) expect AFTER the parallel block, so they appear
    # in deterministic order regardless of which thread finished first.
    if not skip_silence_black:
        print(f"  [silence_black] {len(sb_result)} segs: " +
              ", ".join(f"[{s['start']:.1f},{s['end']:.1f}]" for s in sb_result))
        non_content.extend(sb_result)

    if not skip_repetition:
        for r in rep_result:
            print(f"  [repetition] [{r['start']:.1f},{r['end']:.1f}] "
                  f"⇐ ref [{r.get('ref_start','?')},{r.get('ref_end','?')}]")
        non_content.extend(rep_result)

    if not skip_intro_outro:
        io = det_io.detect(video, video_id, duration=duration)
        for s in io:
            print(f"  [intro_outro] {s['type']} [{s['start']:.1f},"
                  f"{s['end']:.1f}] conf={s['confidence']:.2f} "
                  f"title={s['title']!r}")
        non_content.extend(io)

    if not skip_ads:
        ads = det_ads.detect(video_id, force=force_ads)
        ads = _filter_spurious_ads(ads, non_content)
        non_content.extend(ads)

    merged = merge_with_priority(non_content)
    if len(merged) != len(non_content):
        print(f"  [merge] {len(non_content)} → {len(merged)} after priority "
              f"resolution")

    # Chapter subdivision: build placeholder ranges between non-content,
    # then content detector turns each into 1+ titled chapters.
    chapter_placeholders = []
    cursor = 0.0
    for s in sorted(merged, key=lambda x: x["start"]):
        if s["start"] - cursor > 0.05:
            chapter_placeholders.append({
                "start": round(cursor, 3),
                "end": round(s["start"], 3),
            })
        cursor = s["end"]
    if duration - cursor > 0.05:
        chapter_placeholders.append({
            "start": round(cursor, 3),
            "end": round(duration, 3),
        })

    if skip_content or not chapter_placeholders:
        all_segs = fill_with_chapters(merged, duration,
                                        placeholder_title="TBD")
    else:
        chapter_segs = det_content.process_chapters(
            chapter_placeholders, video, video_id, verbose=True)
        all_segs = sorted(merged + chapter_segs, key=lambda s: s["start"])

    out_dir = OUT_ROOT / video_id
    out_dir.mkdir(parents=True, exist_ok=True)
    seg_path = out_dir / "segments.json"
    elapsed_ms = int((time.time() - t_total) * 1000)
    # `processingMs` lets the Spring Boot frontend show "processed in M:SS"
    # for offline analyzer outputs uploaded as JSON (without the in-process
    # JobService that normally writes the .processing.json sidecar).
    payload = json.dumps({
        "video_id": video_id,
        "duration": round(duration, 3),
        "analyzer_version": "v3.0",
        "processingMs": elapsed_ms,
        "segments": all_segs,
    }, indent=2)
    seg_path.write_text(payload)
    # Also drop a flat-dir copy so all per-video segments.json are in one
    # place (easier to grab N JSONs at once for the frontend's batch
    # JSON upload, instead of hopping per-video subfolders).
    flat_dir = OUT_ROOT / "_all_segments"
    flat_dir.mkdir(parents=True, exist_ok=True)
    (flat_dir / f"{video_id}.json").write_text(payload)
    print(f"\n  wrote: {seg_path} ({len(all_segs)} segments)")
    print(f"  flat:  {flat_dir / (video_id + '.json')}")
    # Mirror to the frontend-owned segments dir when the wrapper passed an
    # explicit out path (e.g. ~/.../segments/upload_NNNNN.json next to the
    # jar). The CLI / standalone path-less invocation skips this.
    if segments_out_override is not None:
        segments_out_override.parent.mkdir(parents=True, exist_ok=True)
        segments_out_override.write_text(payload)
        print(f"  out:   {segments_out_override}")
    print(f"  total: {elapsed_ms / 1000:.1f}s")

    # Skip eval gracefully when the GT JSON is missing (frontend-uploaded
    # videos have no ground truth). Saves having to write a stub GT just
    # so eval doesn't crash.
    if not info.exists():
        print(f"  eval: skipped (no GT at {info})")
        return {"video_id": video_id, "by_type": {}, "chapter_count": 0,
                "pred_path": str(seg_path), "gt_path": str(info),
                "note": "no GT — eval skipped"}
    report = eval_mod.evaluate(seg_path, info)
    eval_mod.print_report(report)
    eval_path = out_dir / "eval.json"
    eval_path.write_text(json.dumps(report, indent=2))
    return report


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("video_ids", nargs="+")
    ap.add_argument("--skip-repetition", action="store_true")
    ap.add_argument("--skip-silence-black", action="store_true")
    ap.add_argument("--skip-intro-outro", action="store_true")
    ap.add_argument("--skip-ads", action="store_true")
    ap.add_argument("--skip-content", action="store_true",
                     help="skip chapter subdivision + titler")
    ap.add_argument("--force-ads", action="store_true",
                     help="re-run v2 ad pipeline even if cached output exists")
    # Frontend-injected paths (only valid with a single video_id). Let the
    # Spring Boot wrapper store uploads + segments wherever it likes (e.g.
    # next to the released jar) without us coupling to its layout.
    ap.add_argument("--video-path", default=None,
                     help="absolute path to the input mp4 (overrides VIDEOS_DIRS lookup)")
    ap.add_argument("--segments-out", default=None,
                     help="absolute path to ALSO write the final segments.json "
                          "(in addition to the analyzer's own output dir)")
    args = ap.parse_args()
    if (args.video_path or args.segments_out) and len(args.video_ids) != 1:
        sys.exit("--video-path / --segments-out only valid with a single video_id")
    segments_out_override = Path(args.segments_out).resolve() if args.segments_out else None
    if args.video_path:
        # Register the override BEFORE importing/calling any analyzer code so
        # every downstream `video_path(video_id)` call (including the ones
        # inside the v2 ad pipeline + signals.pipeline + content.subdivide)
        # picks it up automatically.
        set_video_path_override(args.video_ids[0],
                                 Path(args.video_path).resolve())
    reports = []
    for vid in args.video_ids:
        reports.append(run_one(
            vid,
            skip_repetition=args.skip_repetition,
            skip_silence_black=args.skip_silence_black,
            skip_intro_outro=args.skip_intro_outro,
            skip_ads=args.skip_ads,
            skip_content=args.skip_content,
            force_ads=args.force_ads,
            segments_out_override=segments_out_override,
        ))
    print(f"\n{'='*70}\nAGGREGATE")
    print(f"{'video':<14} {'sponsorship':>12} {'intro':>8} {'outro':>8} "
          f"{'silence':>8} {'rep':>6} {'#chapters':>10}")
    for r in reports:
        bt = r["by_type"]
        def _f1(t):
            return f"{bt[t]['F1']:.3f}" if t in bt else "  -  "
        print(f"{r['video_id']:<14} "
              f"{_f1('sponsorship'):>12} {_f1('intro'):>8} {_f1('outro'):>8} "
              f"{_f1('silence_black'):>8} {_f1('repetition'):>6} "
              f"{r['chapter_count']:>10}")


if __name__ == "__main__":
    main()
