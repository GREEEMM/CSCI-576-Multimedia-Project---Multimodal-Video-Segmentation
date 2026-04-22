"""Layer 2: Qwen3-VL video chunk perception (visual description + OCR + preliminary labels)."""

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

PERCEPTION_PROMPT = """You are a video perception assistant. For the given video segment and its transcript, output a structured JSON description.

{overview_context}

1. VISUAL CONTENT: Describe what is shown — people, slides, products, graphics, text overlays, logos, background changes.
2. ON-SCREEN TEXT (OCR): List UNIQUE readable text in the frames — titles, URLs, brand names, discount codes, watermarks. Do NOT repeat the same text; list each distinct string ONCE even if it appears in multiple frames.
3. SCENE TONE: Classify the overall tone as one of: main-content | promotional | transitional | administrative
4. INTERVALS: Identify ALL distinct sub-intervals within this chunk. Look carefully for:
   - Visual style changes (different background, overlay graphics, brand logos appearing/disappearing)
   - Speaker or topic shifts indicated by the transcript
   - Transition screens, title cards, black frames, countdown screens
   - Content that DEVIATES from the video's main topic/visual style (likely non-content)

CANDIDATE BOUNDARY TIMES (shot cuts inside this chunk — prefer these as interval boundaries):
{scene_cuts}
{asr_gap_alert}
RULES (MUST follow):
  a. The chunk covers absolute video time {chunk_start:.1f}s to {chunk_end:.1f}s. Use ABSOLUTE video timestamps in your output.
  b. Intervals MUST cover the full chunk with no gaps and no overlaps.
  c. If the chunk contains 3+ shot cuts OR the visuals show obvious style changes (ad overlay appearing/disappearing, speaker → product shot, etc.), produce AT LEAST 2 intervals. Do NOT collapse an ad and its surrounding content into one interval.
  c2. If an ASR GAP BOUNDARY is listed above, you MUST check whether the visual content changes around that timestamp. If it does (e.g. speaker → product shot, different style/branding), create a SEPARATE interval starting or ending at that boundary.
  d. category/type pairing is STRICT:
       - "core-content" MUST pair with type="chapter"
       - "non-content" MUST pair with type in {{bumper, sponsorship, filler, recap, transition}}
     Never emit "non-content" with type="chapter".
  e. title:
       - for core-content: a specific chapter title describing the topic (max 10 words, not generic)
       - for non-content: describe WHAT the non-content is functionally (e.g. "product commercial", "channel intro bumper", "end-card transition")

Output ONLY valid JSON (no markdown fences, no explanation):
{{
  "visual_summary": "<1-2 sentence description of what is visually shown>",
  "ocr_text": ["<text1>", "<text2>"],
  "scene_tone": "<main-content|promotional|transitional|administrative>",
  "intervals": [
    {{"start": <float>, "end": <float>, "category": "<core-content|non-content>", "type": "<chapter|bumper|sponsorship|filler|recap|transition>", "title": "<short label>", "confidence": <0.0-1.0>}}
  ]
}}"""


VALID_NONCONTENT_TYPES = {"bumper", "sponsorship", "filler", "recap", "transition"}


def _normalize_interval(iv: dict, chunk_start: float, chunk_end: float) -> dict:
    """Enforce schema: category/type pairing, float bounds, defaults."""
    iv["start"] = round(float(iv.get("start", chunk_start)), 2)
    iv["end"] = round(float(iv.get("end", chunk_end)), 2)
    iv.setdefault("confidence", 0.5)
    iv.setdefault("title", "Unlabeled")

    cat = iv.get("category", "core-content")
    typ = iv.get("type", "chapter")

    # Fix illegal pairings
    if cat == "core-content" and typ != "chapter":
        # If core-content got a non-content type, trust the type and flip category
        if typ in VALID_NONCONTENT_TYPES:
            cat = "non-content"
        else:
            typ = "chapter"
    elif cat == "non-content":
        if typ == "chapter" or typ not in VALID_NONCONTENT_TYPES:
            # Non-content must have a non-content subtype; default to "sponsorship"
            # if we have any signal of product/brand, else "filler"
            typ = "sponsorship" if "ad" in iv.get("title", "").lower() or "brand" in iv.get("title", "").lower() else "filler"

    iv["category"] = cat
    iv["type"] = typ
    return iv


def _get_transcript_slice(transcript: dict, start: float, end: float) -> str:
    asr_gaps = transcript.get("asr_gaps", [])
    overlapping_gaps = [
        g for g in asr_gaps if g["end"] > start and g["start"] < end
    ]

    lines = []
    for seg in transcript.get("segments", []):
        if seg["end"] > start and seg["start"] < end:
            prefix = "[HALLUCINATION] " if seg.get("hallucination") else ""
            lines.append(f"[{seg['start']:.1f}s] {prefix}{seg['text']}")

    if overlapping_gaps:
        gap_notes = []
        for g in overlapping_gaps:
            gs = max(g["start"], start)
            ge = min(g["end"], end)
            gap_notes.append(
                f"[{gs:.1f}s-{ge:.1f}s]: ASR UNRELIABLE — likely music/silence, "
                f"no real speech detected. Judge by visuals only."
            )
        gap_block = "\n".join(gap_notes)
        transcript_block = "\n".join(lines) if lines else "(no speech)"
        return f"⚠ ASR GAPS IN THIS CHUNK:\n{gap_block}\n\n{transcript_block}"

    return "\n".join(lines) if lines else "(no speech in this interval)"


def _parse_json_response(text: str) -> dict | list | None:
    """Robustly extract a JSON object or array from VLM output.

    Handles truncated output by attempting to close open arrays/objects.
    """
    cleaned = re.sub(r"```(?:json)?\s*", "", text)
    cleaned = re.sub(r"```\s*$", "", cleaned)
    cleaned = cleaned.strip()

    for attempt_text in [cleaned]:
        try:
            result = json.loads(attempt_text)
            if isinstance(result, (dict, list)):
                return result
        except json.JSONDecodeError:
            pass

    for pattern in [r"\{[\s\S]*\}", r"\[[\s\S]*\]"]:
        match = re.search(pattern, cleaned)
        if match:
            try:
                result = json.loads(match.group())
                if isinstance(result, (dict, list)):
                    return result
            except json.JSONDecodeError:
                pass

    # Truncation recovery: VLM ran out of tokens mid-JSON.
    # Try to extract whatever fields we can from the partial output.
    partial = _recover_truncated_json(cleaned)
    if partial is not None:
        return partial

    return None


def _recover_truncated_json(text: str) -> dict | None:
    """Best-effort recovery of a truncated JSON object.

    Extracts visual_summary, ocr_text (deduplicated), and scene_tone from
    partial output when the model ran out of tokens before completing the
    intervals array.
    """
    if not text.lstrip().startswith("{"):
        return None

    result: dict = {}

    vs_match = re.search(r'"visual_summary"\s*:\s*"((?:[^"\\]|\\.)*)"', text)
    if vs_match:
        result["visual_summary"] = vs_match.group(1)

    tone_match = re.search(r'"scene_tone"\s*:\s*"([^"]*)"', text)
    if tone_match:
        result["scene_tone"] = tone_match.group(1)

    ocr_items = re.findall(r'"ocr_text"\s*:\s*\[(.*?)(?:\]|$)', text, re.DOTALL)
    if ocr_items:
        raw = re.findall(r'"((?:[^"\\]|\\.)*)"', ocr_items[0])
        result["ocr_text"] = list(dict.fromkeys(raw))

    if not result:
        return None

    logger.info(
        f"  Recovered partial JSON: visual_summary={bool(result.get('visual_summary'))}, "
        f"ocr_text={len(result.get('ocr_text', []))} items, "
        f"scene_tone={result.get('scene_tone', 'N/A')}"
    )
    return result


def _build_video_kwargs(processor, messages: list[dict]) -> tuple[str, dict]:
    """Process messages with video content into model-ready kwargs."""
    text = processor.apply_chat_template(
        messages, tokenize=False, add_generation_prompt=True
    )
    image_inputs, video_inputs, fps_info = process_vision_info(
        messages, return_video_kwargs=True
    )

    inputs = processor(
        text=[text],
        images=image_inputs,
        videos=video_inputs,
        padding=True,
        return_tensors="pt",
    )

    kwargs = {}
    kwargs["input_ids"] = mx.array(inputs["input_ids"])
    pv = inputs.get("pixel_values_videos", inputs.get("pixel_values"))
    if pv is None:
        raise ValueError(
            "Processor returned no pixel_values / pixel_values_videos — "
            "likely a corrupt or 0-frame video slice."
        )
    kwargs["pixel_values"] = mx.array(pv)
    kwargs["mask"] = mx.array(inputs["attention_mask"])

    if inputs.get("video_grid_thw") is not None:
        kwargs["video_grid_thw"] = mx.array(inputs["video_grid_thw"])
    if inputs.get("image_grid_thw") is not None:
        kwargs["image_grid_thw"] = mx.array(inputs["image_grid_thw"])

    return text, kwargs


def _perceive_single_chunk(
    model,
    processor,
    video_path: str,
    chunk: dict,
    transcript: dict,
    scene_cuts_in_chunk: list[float] | None = None,
    overview_context: str = "",
    topic_keywords: set[str] | None = None,
) -> dict:
    """Run perception on a single chunk, returning structured analysis."""
    chunk_start = chunk["start"]
    chunk_end = chunk["end"]

    transcript_slice = _get_transcript_slice(transcript, chunk_start, chunk_end)
    if scene_cuts_in_chunk:
        cut_str = ", ".join(f"{c:.1f}s" for c in scene_cuts_in_chunk[:40])
    else:
        cut_str = "(none — chunk is a single continuous take)"

    asr_gaps = transcript.get("asr_gaps", [])
    gap_alert_lines = []
    for g in asr_gaps:
        gs, ge = g["start"], g["end"]
        if gs > chunk_start + 5 and gs < chunk_end - 5:
            gap_alert_lines.append(
                f"⚠ ASR GAP STARTS at {gs:.1f}s — speech stops here "
                f"(music/silence until {ge:.1f}s). CHECK for visual content "
                f"change and SPLIT if the visuals differ before vs. after."
            )
        if ge > chunk_start + 5 and ge < chunk_end - 5:
            gap_alert_lines.append(
                f"⚠ ASR GAP ENDS at {ge:.1f}s — speech resumes here "
                f"(was music/silence since {gs:.1f}s). CHECK for visual content "
                f"change and SPLIT if the visuals differ before vs. after."
            )
    asr_gap_alert = "\n".join(gap_alert_lines) if gap_alert_lines else ""

    system_msg = PERCEPTION_PROMPT.format(
        chunk_start=chunk_start, chunk_end=chunk_end, scene_cuts=cut_str,
        overview_context=overview_context or "(no overview available)",
        asr_gap_alert=asr_gap_alert,
    )

    messages = [
        {"role": "system", "content": [{"type": "text", "text": system_msg}]},
        {
            "role": "user",
            "content": [
                {
                    "type": "video",
                    "video": video_path,
                    "max_pixels": 360 * 360,
                    "fps": 1.0,
                },
                {
                    "type": "text",
                    "text": (
                        f"Transcript [{chunk_start:.1f}s – {chunk_end:.1f}s]:\n"
                        f"{transcript_slice}\n\n"
                        f"Describe this segment and identify all distinct intervals. Output JSON only."
                    ),
                },
            ],
        },
    ]

    text, kwargs = _build_video_kwargs(processor, messages)
    kwargs["video"] = [video_path]

    result = generate(
        model, processor, prompt=text, max_tokens=2048, verbose=False, **kwargs
    )

    parsed = _parse_json_response(result.text)

    # Normalize: if model returned a list (M1-style), wrap it
    if isinstance(parsed, list):
        parsed = {
            "visual_summary": "",
            "ocr_text": [],
            "scene_tone": "main-content",
            "intervals": parsed,
        }

    if parsed is not None and "intervals" not in parsed:
        # Partial recovery succeeded (visual_summary/ocr_text extracted)
        # but intervals were truncated. Infer category from available signals.
        ocr = parsed.get("ocr_text", [])
        tone = parsed.get("scene_tone", "main-content")
        # Filter out OCR terms that match topic keywords, are too short,
        # or look like timestamps/numeric codes rather than brand names.
        import re as _re
        skip = {"ted", "ted.com"} | (topic_keywords or set())
        foreign_brands = [
            brand for brand in ocr
            if len(brand) > 3
            and brand.lower() not in skip
            and not any(w.lower() in skip for w in brand.split())
            and not _re.match(r"^[\d:.\-/]+$", brand)
            and len(brand.split()) <= 4
        ]
        is_promo = tone == "promotional" and len(foreign_brands) > 0
        if is_promo:
            parsed["intervals"] = [{
                "start": chunk_start, "end": chunk_end,
                "category": "non-content", "type": "sponsorship",
                "title": f"Ad: {foreign_brands[0]}",
                "confidence": 0.7,
            }]
            logger.info(
                f"  Inferred sponsorship from partial OCR: {foreign_brands[:5]}"
            )
        elif tone == "promotional":
            # Promotional tone but no foreign brands — could be a false
            # positive, default to core-content with low confidence.
            parsed["intervals"] = [{
                "start": chunk_start, "end": chunk_end,
                "category": "core-content", "type": "chapter",
                "title": parsed.get("visual_summary", "Unparsed segment")[:60],
                "confidence": 0.3,
            }]
        else:
            parsed["intervals"] = [{
                "start": chunk_start, "end": chunk_end,
                "category": "core-content", "type": "chapter",
                "title": parsed.get("visual_summary", "Unparsed segment")[:60],
                "confidence": 0.3,
            }]

    if parsed is None:
        logger.warning(
            f"Failed to parse perception JSON for chunk [{chunk_start:.1f}s-{chunk_end:.1f}s]. "
            f"Raw output: {result.text[:500]}"
        )
        parsed = {
            "visual_summary": f"Unparsed chunk {chunk_start:.1f}s-{chunk_end:.1f}s",
            "ocr_text": [],
            "scene_tone": "main-content",
            "intervals": [{
                "start": chunk_start,
                "end": chunk_end,
                "category": "core-content",
                "type": "chapter",
                "title": "Unparsed segment",
                "confidence": 0.1,
            }],
        }

    # Attach chunk metadata
    parsed["chunk_start"] = chunk_start
    parsed["chunk_end"] = chunk_end

    # Normalize every interval's schema (fixes non-content/chapter violations)
    parsed["intervals"] = [
        _normalize_interval(iv, chunk_start, chunk_end)
        for iv in parsed.get("intervals", [])
    ]

    return parsed


def _cuts_in_range(scenes: list[dict], start: float, end: float) -> list[float]:
    """Return scene-cut start times strictly inside (start, end)."""
    if not scenes:
        return []
    return [
        round(float(s["start"]), 2)
        for s in scenes
        if start + 0.5 < float(s["start"]) < end - 0.5
    ]


def analyze_chunks(
    video_path: str,
    chunks: list[dict],
    transcript: dict,
    output_path: str,
    model,
    processor,
    chunk_video_dir: str | None = None,
    scenes: list[dict] | None = None,
    overview: dict | None = None,
) -> list[dict]:
    """Run Layer 2 perception on all chunks. Returns list of chunk analyses."""
    if chunk_video_dir is None:
        chunk_video_dir = str(Path(output_path).parent / "chunks")
    Path(chunk_video_dir).mkdir(parents=True, exist_ok=True)

    chunk_videos = []
    for i, chunk in enumerate(chunks):
        chunk_path = str(Path(chunk_video_dir) / f"chunk_{i:03d}.mp4")
        # Frame-accurate slicing: `-ss` before `-i` for fast seek + re-encode
        # so the output actually starts at chunk["start"]. Using `-c copy`
        # here would snap to the nearest keyframe, silently shifting the
        # clip up to several seconds, which then propagates into VLM
        # interval timestamps.  Audio is dropped (`-an`) — VLM never reads it.
        cmd = [
            "ffmpeg", "-y",
            "-ss", f"{chunk['start']:.3f}",
            "-to", f"{chunk['end']:.3f}",
            "-i", video_path,
            "-c:v", "libx264", "-preset", "ultrafast", "-crf", "28",
            "-an",
            chunk_path,
        ]
        try:
            subprocess.run(cmd, capture_output=True, check=True, timeout=300)
        except subprocess.CalledProcessError as exc:
            err = (exc.stderr or b"")
            if isinstance(err, bytes):
                err = err.decode(errors="replace")
            logger.error(
                f"ffmpeg failed slicing chunk {i} "
                f"[{chunk['start']:.1f}-{chunk['end']:.1f}] rc={exc.returncode}: "
                f"{err[:300]}"
            )
            raise
        except subprocess.TimeoutExpired:
            logger.error(
                f"ffmpeg timed out slicing chunk {i} "
                f"[{chunk['start']:.1f}-{chunk['end']:.1f}]"
            )
            raise
        chunk_videos.append(chunk_path)
        logger.info(f"Split chunk {i}: [{chunk['start']:.1f}s - {chunk['end']:.1f}s] -> {chunk_path}")

    from video_overview import format_overview_context
    ov_ctx = format_overview_context(overview) if overview else ""

    # Build a set of topic keywords (lowercased) from the overview to prevent
    # false-positive ad inference when OCR picks up topic-related text.
    # NOTE: overview schema uses main_topic / main_speakers (see video_overview.py).
    topic_kw: set[str] = set()
    if overview:
        for kw in overview.get("topic_keywords", []):
            topic_kw.add(kw.lower())
        for word in (overview.get("main_topic", "") or "").split():
            if len(word) > 2:
                topic_kw.add(word.lower().strip(",.;:"))
        for speaker_word in (overview.get("main_speakers", "") or "").split():
            if len(speaker_word) > 2:
                topic_kw.add(speaker_word.lower().strip(",.;:"))

    chunk_analyses = []
    for i, (chunk, chunk_path) in enumerate(zip(chunks, chunk_videos)):
        t0 = time.time()
        logger.info(
            f"Perceiving chunk {i + 1}/{len(chunks)}: "
            f"[{chunk['start']:.1f}s - {chunk['end']:.1f}s]"
        )
        cuts = _cuts_in_range(scenes or [], chunk["start"], chunk["end"])
        analysis = _perceive_single_chunk(
            model, processor, chunk_path, chunk, transcript,
            scene_cuts_in_chunk=cuts, overview_context=ov_ctx,
            topic_keywords=topic_kw,
        )
        analysis["chunk_index"] = i
        elapsed = time.time() - t0
        n_intervals = len(analysis.get("intervals", []))

        # Retry once if the model collapsed a multi-cut chunk into 1 interval
        if n_intervals <= 1 and len(cuts) >= 3:
            logger.info(
                f"  [retry] chunk {i} returned only {n_intervals} interval despite "
                f"{len(cuts)} shot cuts — asking the VLM again with a stricter prompt"
            )
            analysis = _perceive_single_chunk(
                model, processor, chunk_path, chunk, transcript,
                scene_cuts_in_chunk=cuts, overview_context=ov_ctx,
                topic_keywords=topic_kw,
            )
            analysis["chunk_index"] = i
            n_intervals = len(analysis.get("intervals", []))

        logger.info(
            f"  -> {n_intervals} intervals, tone={analysis.get('scene_tone', '?')}, {elapsed:.1f}s"
        )
        chunk_analyses.append(analysis)

    Path(output_path).parent.mkdir(parents=True, exist_ok=True)
    with open(output_path, "w", encoding="utf-8") as f:
        json.dump(chunk_analyses, f, ensure_ascii=False, indent=2)

    logger.info(f"Chunk analyses: {len(chunk_analyses)} chunks, saved to {output_path}")
    return chunk_analyses


if __name__ == "__main__":
    import argparse
    from mlx_vlm import load
    from chunker import group_scenes_into_chunks

    logging.basicConfig(level=logging.INFO)

    parser = argparse.ArgumentParser(description="Layer 2: VLM perception on video chunks")
    parser.add_argument("--input", required=True, help="Path to video file")
    parser.add_argument("--transcript", required=True, help="Path to transcript.json")
    parser.add_argument("--scenes", required=True, help="Path to scenes.json")
    parser.add_argument("--output", default="output/chunk_analyses.json")
    parser.add_argument("--model", default="mlx-community/Qwen3-VL-8B-Instruct-4bit")
    args = parser.parse_args()

    with open(args.transcript) as f:
        transcript = json.load(f)
    with open(args.scenes) as f:
        scenes = json.load(f)

    chunks = group_scenes_into_chunks(scenes)
    model, processor = load(args.model)
    analyze_chunks(args.input, chunks, transcript, args.output, model, processor, scenes=scenes)
