"""M3 Pipeline Orchestrator: Layer 1 (a+b+c+d) -> Layer 2 (perception) -> Layer 3 (fusion) -> segments.json"""

import argparse
import json
import logging
import os
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from asr import transcribe
from scene_detector import detect_scenes
from audio_analyzer import analyze_audio
from ad_detector import flag_ad_candidates, extract_visual_ad_hints
from chunker import group_scenes_into_chunks, compute_scene_density_hotspots
from video_overview import generate_overview
from vl_analyzer import analyze_chunks
from candidates import generate_candidates
from adjudicator import adjudicate_candidates
from fusion import fuse

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
    datefmt="%H:%M:%S",
)
logger = logging.getLogger("pipeline")

VALID_CATEGORIES = {"core-content", "non-content"}
VALID_TYPES = {"chapter", "bumper", "sponsorship", "filler", "recap", "transition"}


def validate_segments(segments: list[dict], video_duration: float | None = None) -> dict:
    """Validate segments.json schema and coverage."""
    issues = []

    if not segments:
        issues.append("No segments produced")
        return {"valid": False, "issues": issues}

    for i, seg in enumerate(segments):
        for field in ("start", "end", "category", "type", "title", "confidence"):
            if field not in seg:
                issues.append(f"Segment {i}: missing field '{field}'")

        if seg.get("category") not in VALID_CATEGORIES:
            issues.append(f"Segment {i}: invalid category '{seg.get('category')}'")

        if seg.get("type") not in VALID_TYPES:
            issues.append(f"Segment {i}: invalid type '{seg.get('type')}'")

        conf = seg.get("confidence", -1)
        if not (0.0 <= conf <= 1.0):
            issues.append(f"Segment {i}: confidence {conf} out of [0, 1]")

        if seg.get("start", 0) >= seg.get("end", 0):
            issues.append(f"Segment {i}: start >= end ({seg.get('start')} >= {seg.get('end')})")

    for i in range(len(segments) - 1):
        if segments[i]["end"] > segments[i + 1]["start"] + 0.1:
            issues.append(
                f"Overlap between segment {i} (end={segments[i]['end']:.2f}) "
                f"and {i+1} (start={segments[i+1]['start']:.2f})"
            )

    total_covered = sum(s["end"] - s["start"] for s in segments)
    if video_duration and total_covered < video_duration * 0.8:
        issues.append(
            f"Low coverage: {total_covered:.1f}s of {video_duration:.1f}s "
            f"({total_covered/video_duration*100:.0f}%)"
        )

    core = [s for s in segments if s["category"] == "core-content"]
    non = [s for s in segments if s["category"] == "non-content"]

    stats = {
        "valid": len(issues) == 0,
        "issues": issues,
        "total_segments": len(segments),
        "core_content": len(core),
        "non_content": len(non),
        "total_duration": round(total_covered, 1),
    }
    return stats


def get_video_duration(video_path: str) -> float:
    import subprocess
    try:
        result = subprocess.run(
            ["ffprobe", "-v", "error", "-show_entries", "format=duration",
             "-of", "csv=p=0", video_path],
            capture_output=True, text=True, check=True, timeout=30,
        )
    except subprocess.CalledProcessError as e:
        raise RuntimeError(
            f"ffprobe failed on {video_path} (rc={e.returncode}): "
            f"{(e.stderr or '').strip()}"
        ) from e
    except subprocess.TimeoutExpired as e:
        raise RuntimeError(f"ffprobe timed out on {video_path}") from e
    out = (result.stdout or "").strip()
    if not out:
        raise RuntimeError(
            f"ffprobe returned empty duration for {video_path}; "
            f"stderr: {(result.stderr or '').strip()}"
        )
    try:
        return float(out)
    except ValueError as e:
        raise RuntimeError(
            f"ffprobe returned non-numeric duration {out!r} for {video_path}"
        ) from e


def main():
    parser = argparse.ArgumentParser(description="M3 Video Segmentation Pipeline")
    parser.add_argument("--input", required=True, help="Path to input video file")
    parser.add_argument("--output-dir", default="output", help="Output directory")
    parser.add_argument("--model", default="mlx-community/Qwen3-VL-8B-Instruct-4bit")
    parser.add_argument("--whisper-model", default="mlx-community/whisper-large-v3-turbo")
    parser.add_argument("--language", default=None, help="Force transcript language")
    parser.add_argument("--chunk-duration", type=float, default=180.0)
    parser.add_argument("--validate-only", action="store_true",
                        help="Only validate existing segments.json")
    parser.add_argument("--skip-layer1", action="store_true",
                        help="Skip Layer 1 (reuse existing outputs)")
    parser.add_argument("--skip-layer2", action="store_true",
                        help="Skip Layer 2 (reuse existing chunk_analyses.json)")
    parser.add_argument("--skip-adjudicator", action="store_true",
                        help="Skip adjudicator (reuse existing adjudications.json)")
    args = parser.parse_args()

    video_path = os.path.abspath(args.input)
    output_dir = os.path.abspath(args.output_dir)
    os.makedirs(output_dir, exist_ok=True)

    if args.validate_only:
        seg_path = os.path.join(output_dir, "segments.json")
        with open(seg_path) as f:
            segments = json.load(f)
        duration = get_video_duration(video_path)
        stats = validate_segments(segments, duration)
        print(json.dumps(stats, indent=2))
        return

    pipeline_start = time.time()
    logger.info(f"Pipeline start (M3): {video_path}")

    duration = get_video_duration(video_path)
    logger.info(f"Video duration: {duration:.1f}s ({duration/60:.1f} min)")

    # --- Layer 1: parallel ASR + Scene Detection + Audio Analysis ---
    transcript_path = os.path.join(output_dir, "transcript.json")
    scenes_path = os.path.join(output_dir, "scenes.json")
    audio_signals_path = os.path.join(output_dir, "audio_signals.json")
    ad_hints_path = os.path.join(output_dir, "ad_hints.json")

    if args.skip_layer1:
        logger.info("=== Layer 1: SKIPPED (reusing existing files) ===")
        with open(transcript_path) as f:
            transcript = json.load(f)

        # Re-run hallucination flagging + gap detection on the cached
        # transcript — the detection logic may have evolved since the
        # transcript was first produced. Re-flagging is pure-Python and
        # cheap; reusing stale flags silently corrupts every downstream
        # signal that checks `hallucination=True`.
        from asr import _flag_hallucinations, _detect_asr_gaps
        segs = transcript.get("segments", [])
        # Reset prior flags so the new rules get a clean pass
        for s in segs:
            s.pop("hallucination", None)
        _flag_hallucinations(segs)
        transcript["segments"] = segs
        transcript["asr_gaps"] = _detect_asr_gaps(segs, duration)
        # Atomic write-back: write tmp then rename, so a crash mid-dump
        # or a full disk won't leave a truncated transcript.json behind.
        tmp_path = transcript_path + ".tmp"
        try:
            with open(tmp_path, "w", encoding="utf-8") as f:
                json.dump(transcript, f, ensure_ascii=False, indent=2)
            os.replace(tmp_path, transcript_path)
        except Exception:
            # Best-effort cleanup of the temp file; re-raise so the caller
            # sees the real error.
            try:
                os.remove(tmp_path)
            except OSError:
                pass
            raise

        with open(scenes_path) as f:
            scenes = json.load(f)
        if os.path.exists(audio_signals_path):
            with open(audio_signals_path) as f:
                audio_signals = json.load(f)
        else:
            logger.warning("audio_signals.json not found, running audio analysis...")
            audio_signals = analyze_audio(video_path, audio_signals_path)
        # ad_hints depend on transcript segments, so re-run them after the
        # refresh above (cheap, keyword scan only).
        ad_hints = flag_ad_candidates(transcript, ad_hints_path)
    else:
        logger.info("=== Layer 1: Starting parallel ASR + Scene Detection + Audio Analysis ===")
        layer1_start = time.time()

        with ThreadPoolExecutor(max_workers=3) as pool:
            future_asr = pool.submit(
                transcribe, video_path, transcript_path, args.whisper_model,
                args.language, duration,
            )
            future_scenes = pool.submit(
                detect_scenes, video_path, scenes_path
            )
            future_audio = pool.submit(
                analyze_audio, video_path, audio_signals_path
            )
            transcript = future_asr.result()
            scenes = future_scenes.result()
            audio_signals = future_audio.result()

        # Layer 1d: keyword scan (depends on transcript, fast)
        ad_hints = flag_ad_candidates(transcript, ad_hints_path)

        logger.info(f"Layer 1 complete: {time.time() - layer1_start:.1f}s")

    logger.info(f"  Transcript: {len(transcript['segments'])} segments")
    logger.info(f"  Scenes: {len(scenes)} shot boundaries")
    logger.info(f"  Audio signals: {len(audio_signals)} intervals")
    logger.info(f"  Ad keyword hints: {len(ad_hints)} candidate windows")

    # --- Density hotspots: persist + use as chunker protect_ranges ---
    density_hotspots = compute_scene_density_hotspots(scenes)
    density_hotspots_path = os.path.join(output_dir, "density_hotspots.json")
    with open(density_hotspots_path, "w", encoding="utf-8") as f:
        json.dump(density_hotspots, f, indent=2)

    chunks = group_scenes_into_chunks(
        scenes, target_duration=args.chunk_duration, protect_ranges=density_hotspots,
    )

    logger.info(f"Chunks: {len(chunks)} (target {args.chunk_duration}s each)")
    for i, c in enumerate(chunks):
        logger.info(
            f"  Chunk {i}: [{c['start']:.1f}s - {c['end']:.1f}s] "
            f"({c['end']-c['start']:.1f}s, {c['scene_count']} scenes)"
        )
    if density_hotspots:
        logger.info(f"Density hotspots: {len(density_hotspots)}")
        for hs in density_hotspots:
            logger.info(f"  [{hs['start']:.1f}s - {hs['end']:.1f}s] {hs['cuts_in_window']} cuts")

    # --- Load VLM (shared between Layer 0 and Layer 2) ---
    need_vlm = not args.skip_layer2
    model, processor = (None, None)
    if need_vlm:
        logger.info(f"=== Loading VLM: {args.model} ===")
        vlm_load_start = time.time()
        from mlx_vlm import load
        model, processor = load(args.model)
        logger.info(f"VLM loaded: {time.time() - vlm_load_start:.1f}s")
    else:
        logger.info("=== VLM skipped (Layer 2 reused) ===")

    # --- Layer 0: Video Overview ---
    overview_path = os.path.join(output_dir, "video_overview.json")
    overview = None

    if args.skip_layer2 and os.path.exists(overview_path):
        logger.info("=== Layer 0: SKIPPED (reusing existing video_overview.json) ===")
        with open(overview_path) as f:
            overview = json.load(f)
    elif model is not None:
        logger.info("=== Layer 0: Generating video overview ===")
        overview = generate_overview(
            video_path=video_path,
            output_path=overview_path,
            model=model,
            processor=processor,
            transcript=transcript,
            video_duration=duration,
            audio_signals=audio_signals,
            scenes=scenes,
        )

    # --- Layer 2: VLM Perception ---
    chunk_analyses_path = os.path.join(output_dir, "chunk_analyses.json")

    if args.skip_layer2:
        logger.info("=== Layer 2: SKIPPED (reusing existing chunk_analyses.json) ===")
        with open(chunk_analyses_path) as f:
            chunk_analyses = json.load(f)
    else:
        logger.info("=== Layer 2: Starting VLM perception ===")
        layer2_start = time.time()

        chunk_analyses = analyze_chunks(
            video_path=video_path,
            chunks=chunks,
            transcript=transcript,
            output_path=chunk_analyses_path,
            model=model,
            processor=processor,
            chunk_video_dir=os.path.join(output_dir, "chunks"),
            scenes=scenes,
            overview=overview,
        )

        layer2_elapsed = time.time() - layer2_start
        total_intervals = sum(len(ca.get("intervals", [])) for ca in chunk_analyses)
        logger.info(f"Layer 2 complete: {layer2_elapsed:.1f}s, {total_intervals} intervals across {len(chunk_analyses)} chunks")

    # --- OCR-derived visual ad hints (depends on chunk_analyses) ---
    visual_ad_hints_path = os.path.join(output_dir, "visual_ad_hints.json")
    visual_ad_hints = extract_visual_ad_hints(chunk_analyses, visual_ad_hints_path)

    # --- Layer 3a: Candidate generation (low-threshold signal aggregation) ---
    candidates_path = os.path.join(output_dir, "candidates.json")
    logger.info("=== Layer 3a: Generating candidates ===")
    candidates = generate_candidates(
        transcript=transcript,
        scenes=scenes,
        audio_signals=audio_signals,
        chunk_analyses=chunk_analyses,
        visual_ad_hints=visual_ad_hints,
        ad_hints=ad_hints,
        video_duration=duration,
        output_path=candidates_path,
    )

    # --- Layer 3b: VLM adjudicator (per-candidate ad/type verdict) ---
    adjudications_path = os.path.join(output_dir, "adjudications.json")
    if args.skip_adjudicator and os.path.exists(adjudications_path):
        logger.info("=== Layer 3b: SKIPPED (reusing existing adjudications.json) ===")
        with open(adjudications_path) as f:
            verdicts = json.load(f)
    else:
        logger.info("=== Layer 3b: VLM adjudication ===")
        layer3b_start = time.time()
        if model is None:
            logger.info(f"Loading VLM for adjudicator: {args.model}")
            from mlx_vlm import load
            model, processor = load(args.model)
        verdicts = adjudicate_candidates(
            candidates=candidates,
            video_path=video_path,
            transcript=transcript,
            model=model,
            processor=processor,
            overview=overview,
            slice_dir=os.path.join(output_dir, "candidate_slices"),
            video_duration=duration,
            output_path=adjudications_path,
        )
        logger.info(f"Layer 3b complete: {time.time() - layer3b_start:.1f}s")

    # --- Layer 3c: Assemble segments ---
    segments_path = os.path.join(output_dir, "segments.json")
    logger.info("=== Layer 3c: Assembling segments ===")
    layer3c_start = time.time()
    segments = fuse(
        verdicts=verdicts,
        video_duration=duration,
        scenes=scenes,
        chunk_analyses=chunk_analyses,
        output_path=segments_path,
    )
    logger.info(f"Layer 3c complete: {time.time() - layer3c_start:.1f}s")

    # --- Validation ---
    stats = validate_segments(segments, duration)
    total_time = time.time() - pipeline_start

    logger.info("=== Pipeline Complete (M3) ===")
    logger.info(f"Total time: {total_time:.1f}s ({total_time/60:.1f} min)")
    logger.info(f"Segments: {stats['total_segments']} total")
    logger.info(f"  Core content: {stats['core_content']}")
    logger.info(f"  Non-content: {stats['non_content']}")
    logger.info(f"  Coverage: {stats['total_duration']:.1f}s / {duration:.1f}s")

    if stats["issues"]:
        logger.warning(f"Validation issues ({len(stats['issues'])}):")
        for issue in stats["issues"]:
            logger.warning(f"  - {issue}")
    else:
        logger.info("Validation: PASSED")


if __name__ == "__main__":
    main()
