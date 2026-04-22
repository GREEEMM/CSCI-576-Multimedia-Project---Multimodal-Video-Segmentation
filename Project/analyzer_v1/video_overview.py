"""Layer 0: Video overview — quick VLM scan to determine video type, topic, and structure.

Runs BEFORE Layer 2 chunk perception.  Samples the entire video at very low
frame rate (~1 frame / 20-30s) plus a transcript summary, and asks the VLM to
produce a structured overview.  This context is then injected into Layer 2 and
Layer 3 prompts so the model can distinguish "off-topic → likely non-content"
from "on-topic → core content" without relying on hard-coded genre heuristics.
"""

import json
import logging
import re
import subprocess
import time
from pathlib import Path

import mlx.core as mx
from mlx_vlm.generate import generate
from mlx_vlm.video_generate import process_vision_info

logger = logging.getLogger(__name__)

OVERVIEW_PROMPT = """\
You are a video analyst. You will see a sparsely-sampled preview of a full video \
together with a transcript summary and audio signal notes.

Your task: produce a structured overview so that a downstream segment classifier \
knows the video's genre, topic, and what "off-topic" content looks like.

Output ONLY valid JSON (no markdown fences):
{{
  "video_type": "<e.g. TED talk, Apple keynote, news broadcast, course lecture, nature documentary, gaming stream>",
  "main_topic": "<1-2 sentence summary of the video's central subject>",
  "main_speakers": "<brief description of who is presenting / appearing>",
  "visual_style": "<describe the dominant visual look of core content — e.g. speaker on stage with slides, classroom with whiteboard, news anchor desk>",
  "expected_non_content": [
    "<describe each type of non-content you anticipate, e.g. 'product advertisement with brand logos', 'opening bumper animation', 'transition cards between sections'>"
  ],
  "topic_keywords": ["<5-10 key terms that define core content>"]
}}"""

MAX_OVERVIEW_FRAMES = 60


def _choose_fps(duration: float) -> float:
    """Pick a frame rate that keeps total frames in [30, MAX_OVERVIEW_FRAMES]."""
    if duration <= 0:
        return 0.1
    target_frames = min(MAX_OVERVIEW_FRAMES, max(30, int(duration / 20)))
    return round(target_frames / duration, 4)


def _build_transcript_summary(
    transcript: dict,
    max_segments: int = 40,
) -> str:
    """Sample transcript segments for a compact overview."""
    segments = [s for s in transcript.get("segments", []) if not s.get("hallucination")]
    if not segments:
        return "(no speech detected)"

    if len(segments) <= max_segments:
        sampled = segments
    else:
        n_edge = min(8, max_segments // 4)
        n_mid = max_segments - 2 * n_edge
        head = segments[:n_edge]
        tail = segments[-n_edge:]
        mid_pool = segments[n_edge:-n_edge]
        step = max(1, len(mid_pool) // n_mid)
        mid = mid_pool[::step][:n_mid]
        sampled = head + mid + tail

    lines = [f"[{s['start']:.1f}s] {s['text']}" for s in sampled]

    asr_gaps = transcript.get("asr_gaps", [])
    if asr_gaps:
        gap_lines = [
            f"  [{g['start']:.1f}s - {g['end']:.1f}s] {g['duration']:.0f}s — {g['reason']}"
            for g in asr_gaps
        ]
        lines.append("\n⚠ ASR gaps (no real speech — likely music/silence):")
        lines.extend(gap_lines)

    return "\n".join(lines)


def _build_audio_summary(audio_signals: list[dict] | None) -> str:
    if not audio_signals:
        return ""
    silence = [s for s in audio_signals if s.get("type") == "silence"]
    music = [s for s in audio_signals if s.get("type") == "music"]
    parts = []
    if silence:
        total_sil = sum(s["end"] - s["start"] for s in silence)
        parts.append(f"{len(silence)} silent intervals ({total_sil:.0f}s total)")
    if music:
        total_mus = sum(s["end"] - s["start"] for s in music)
        parts.append(f"{len(music)} music-only intervals ({total_mus:.0f}s total)")
    return "; ".join(parts) if parts else ""


def _parse_json_response(text: str) -> dict | None:
    cleaned = re.sub(r"```(?:json)?\s*", "", text)
    cleaned = re.sub(r"```\s*$", "", cleaned)
    cleaned = cleaned.strip()
    try:
        result = json.loads(cleaned)
        if isinstance(result, dict):
            return result
    except json.JSONDecodeError:
        pass
    match = re.search(r"\{[\s\S]*\}", cleaned)
    if match:
        try:
            result = json.loads(match.group())
            if isinstance(result, dict):
                return result
        except json.JSONDecodeError:
            pass
    return None


def _extract_overview_clip(
    video_path: str,
    output_path: str,
    fps: float,
) -> str:
    """Create a low-fps clip of the entire video for the overview pass."""
    Path(output_path).parent.mkdir(parents=True, exist_ok=True)
    vf = (
        f"fps={fps},"
        "scale='min(360,iw)':'min(360,ih)':force_original_aspect_ratio=decrease,"
        "pad=ceil(iw/2)*2:ceil(ih/2)*2"
    )
    try:
        subprocess.run(
            [
                "ffmpeg", "-y", "-i", video_path,
                "-vf", vf,
                "-an", "-c:v", "libx264", "-preset", "ultrafast", "-crf", "35",
                output_path,
            ],
            capture_output=True, check=True, timeout=600,
        )
    except subprocess.CalledProcessError as e:
        logger.error(
            "ffmpeg overview clip failed (rc=%s): %s",
            e.returncode, (e.stderr or b"").decode(errors="replace")[:500],
        )
        raise
    return output_path


def generate_overview(
    video_path: str,
    output_path: str,
    model,
    processor,
    transcript: dict,
    video_duration: float,
    audio_signals: list[dict] | None = None,
    scenes: list[dict] | None = None,
) -> dict:
    """Run Layer 0: produce a video overview for downstream context injection."""
    logger.info("Layer 0: Generating video overview")
    t0 = time.time()

    fps = _choose_fps(video_duration)
    expected_frames = int(video_duration * fps)
    logger.info(f"  Sampling at {fps} fps → ~{expected_frames} frames")

    out_dir = str(Path(output_path).parent)
    overview_clip = str(Path(out_dir) / "overview_clip.mp4")
    _extract_overview_clip(video_path, overview_clip, fps)

    transcript_summary = _build_transcript_summary(transcript)
    audio_summary = _build_audio_summary(audio_signals)
    scene_count = len(scenes) if scenes else 0

    user_parts = [
        f"Video duration: {video_duration:.0f}s ({video_duration/60:.1f} min)",
        f"Shot boundaries detected: {scene_count}",
    ]
    if audio_summary:
        user_parts.append(f"Audio signals: {audio_summary}")
    user_parts.append(f"\nTranscript summary ({len(transcript.get('segments', []))} total segments):")
    user_parts.append(transcript_summary)
    user_parts.append("\nAnalyze this video and produce the overview JSON.")
    user_text = "\n".join(user_parts)

    messages = [
        {"role": "system", "content": [{"type": "text", "text": OVERVIEW_PROMPT}]},
        {
            "role": "user",
            "content": [
                {
                    "type": "video",
                    "video": overview_clip,
                    "max_pixels": 360 * 360,
                    "fps": 1.0,
                },
                {"type": "text", "text": user_text},
            ],
        },
    ]

    text = processor.apply_chat_template(
        messages, tokenize=False, add_generation_prompt=True,
    )
    image_inputs, video_inputs, _ = process_vision_info(
        messages, return_video_kwargs=True,
    )
    inputs = processor(
        text=[text], images=image_inputs, videos=video_inputs,
        padding=True, return_tensors="pt",
    )

    kwargs = {"input_ids": mx.array(inputs["input_ids"]),
              "mask": mx.array(inputs["attention_mask"])}
    pv = inputs.get("pixel_values_videos", inputs.get("pixel_values"))
    if pv is None:
        raise ValueError(
            "Overview processor returned no pixel_values / pixel_values_videos — "
            "the overview clip is likely corrupt or 0-frame. Falling back to "
            "text-only generation would produce a fabricated overview."
        )
    kwargs["pixel_values"] = mx.array(pv)
    vgthw = inputs.get("video_grid_thw")
    if vgthw is not None:
        kwargs["video_grid_thw"] = mx.array(vgthw)
    igthw = inputs.get("image_grid_thw")
    if igthw is not None:
        kwargs["image_grid_thw"] = mx.array(igthw)

    result = generate(
        model, processor, prompt=text, max_tokens=1024, verbose=False,
        **kwargs,
    )
    elapsed = time.time() - t0

    parsed = _parse_json_response(result.text)
    if parsed is None:
        logger.error(f"Failed to parse overview JSON: {result.text[:500]}")
        parsed = {
            "video_type": "unknown",
            "main_topic": "Could not determine",
            "main_speakers": "unknown",
            "visual_style": "unknown",
            "expected_non_content": [],
            "topic_keywords": [],
        }

    for key in ("video_type", "main_topic", "main_speakers", "visual_style",
                "expected_non_content", "topic_keywords"):
        parsed.setdefault(key, "unknown" if key not in ("expected_non_content", "topic_keywords") else [])

    Path(output_path).parent.mkdir(parents=True, exist_ok=True)
    with open(output_path, "w", encoding="utf-8") as f:
        json.dump(parsed, f, ensure_ascii=False, indent=2)

    logger.info(f"Layer 0 complete: {elapsed:.1f}s")
    logger.info(f"  Type: {parsed['video_type']}")
    logger.info(f"  Topic: {parsed['main_topic']}")
    logger.info(f"  Speakers: {parsed['main_speakers']}")
    logger.info(f"  Visual style: {parsed['visual_style']}")
    logger.info(f"  Expected non-content: {parsed['expected_non_content']}")
    logger.info(f"  Keywords: {parsed['topic_keywords']}")

    return parsed


def format_overview_context(overview: dict) -> str:
    """Format overview into a concise context block for injection into prompts."""
    lines = [
        "=== VIDEO OVERVIEW (Layer 0) ===",
        f"Type: {overview.get('video_type', 'unknown')}",
        f"Topic: {overview.get('main_topic', 'unknown')}",
        f"Speakers: {overview.get('main_speakers', 'unknown')}",
        f"Core visual style: {overview.get('visual_style', 'unknown')}",
    ]
    enc = overview.get("expected_non_content", [])
    if enc:
        lines.append("Expected non-content patterns:")
        for item in enc:
            lines.append(f"  - {item}")
    kw = overview.get("topic_keywords", [])
    if kw:
        lines.append(f"Topic keywords: {', '.join(kw)}")
    lines.append(
        "\nUse this overview to decide: content MATCHING the topic/style above is "
        "core-content; content that DEVIATES (different brand, product, style, "
        "unrelated topic) is likely non-content."
    )
    return "\n".join(lines)


if __name__ == "__main__":
    import argparse
    from mlx_vlm import load

    logging.basicConfig(level=logging.INFO)

    parser = argparse.ArgumentParser(description="Layer 0: Video overview generation")
    parser.add_argument("--input", required=True, help="Path to video file")
    parser.add_argument("--transcript", required=True, help="Path to transcript.json")
    parser.add_argument("--scenes", default=None, help="Path to scenes.json")
    parser.add_argument("--audio-signals", default=None, help="Path to audio_signals.json")
    parser.add_argument("--duration", type=float, required=True, help="Video duration in seconds")
    parser.add_argument("--output", default="output/video_overview.json")
    parser.add_argument("--model", default="mlx-community/Qwen3-VL-8B-Instruct-4bit")
    args = parser.parse_args()

    with open(args.transcript) as f:
        transcript = json.load(f)

    scenes = None
    if args.scenes and Path(args.scenes).exists():
        with open(args.scenes) as f:
            scenes = json.load(f)

    audio_signals = None
    if args.audio_signals and Path(args.audio_signals).exists():
        with open(args.audio_signals) as f:
            audio_signals = json.load(f)

    model, processor = load(args.model)
    generate_overview(
        args.input, args.output, model, processor,
        transcript, args.duration,
        audio_signals=audio_signals,
        scenes=scenes,
    )
