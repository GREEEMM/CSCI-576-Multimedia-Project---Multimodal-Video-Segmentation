"""Layer 1a: Speech transcription using faster-whisper on Windows/CUDA.

Post-processing:
  1. Flag "island" hallucinations — short segments isolated by large gaps on
     both sides (Whisper decoding music-only / silent intervals).
  2. Detect ASR gaps — contiguous time spans where no real speech exists
     (only silence, music, or hallucinations). These are exported as
     ``asr_gaps`` so downstream layers know the transcript is unreliable
     and should rely on visual signals instead.
"""

from __future__ import annotations

import json
import logging
import time
from functools import lru_cache
from pathlib import Path

from faster_whisper import WhisperModel

logger = logging.getLogger(__name__)

# faster-whisper model name.
# Good choices:
#   "large-v3"       -> better quality, slower, more VRAM
#   "large-v3-turbo" -> faster, usually enough for demo/analyzer
#   "medium"         -> fallback if VRAM or speed is a problem
DEFAULT_MODEL = "large-v3"


@lru_cache(maxsize=2)
def get_whisper_model(model_name: str = DEFAULT_MODEL) -> WhisperModel:
    """Load faster-whisper model once per process."""
    t0 = time.time()
    logger.info(f"[asr] loading faster-whisper model: {model_name}")

    try:
        model = WhisperModel(
            model_name,
            device="cuda",
            compute_type="float16",
        )
        logger.info(f"[asr] loaded CUDA fp16 model in {time.time() - t0:.1f}s")
        return model
    except Exception as e:
        logger.warning(
            f"[asr] CUDA fp16 load failed: {e}. Falling back to CPU int8."
        )
        model = WhisperModel(
            model_name,
            device="cpu",
            compute_type="int8",
        )
        logger.info(f"[asr] loaded CPU int8 model in {time.time() - t0:.1f}s")
        return model


def _is_decoder_loop(text: str, min_repeats: int = 4) -> bool:
    """Detect Whisper decoder-loop hallucinations.

    Three sub-patterns all return True:
      (a) Single word >= 60% of tokens with >= min_repeats occurrences
      (b) Top bigram >= 50% of bigrams with >= 3 occurrences
      (c) Top trigram >= 40% of trigrams with >= 2 occurrences
    """
    words = text.strip().lower().split()
    if len(words) < min_repeats:
        return False

    from collections import Counter

    counts = Counter(words)
    _, top_count = counts.most_common(1)[0]
    if top_count >= min_repeats and top_count / len(words) >= 0.6:
        return True

    if len(words) >= 4:
        bigrams = list(zip(words, words[1:]))
        bc = Counter(bigrams)
        _, top_bg_count = bc.most_common(1)[0]
        if top_bg_count >= 3 and top_bg_count / len(bigrams) >= 0.5:
            return True

    if len(words) >= 6:
        trigrams = list(zip(words, words[1:], words[2:]))
        tc = Counter(trigrams)
        _, top_tg_count = tc.most_common(1)[0]
        if top_tg_count >= 2 and top_tg_count / len(trigrams) >= 0.4:
            return True

    return False


def _flag_identical_chains(
    segments: list[dict],
    min_chain_len: int = 5,
    identity_ratio: float = 0.8,
) -> int:
    """Flag runs of consecutive segments whose normalized text is mostly identical."""
    if len(segments) < min_chain_len:
        return 0

    def _norm(t: str) -> str:
        return " ".join(t.strip().lower().split())

    from collections import Counter

    flagged = 0
    i = 0

    while i < len(segments):
        if segments[i].get("hallucination"):
            i += 1
            continue

        j = i
        while j < len(segments) and not segments[j].get("hallucination"):
            j += 1

        chain = segments[i:j]

        if len(chain) >= min_chain_len:
            texts = [_norm(s.get("text", "")) for s in chain]
            top_text, top_count = Counter(texts).most_common(1)[0]

            if top_text and top_count / len(chain) >= identity_ratio:
                for s in chain:
                    if _norm(s.get("text", "")) == top_text:
                        if not s.get("hallucination"):
                            s["hallucination"] = True
                            flagged += 1

                logger.info(
                    f"  Flagged identical-phrase chain "
                    f"[{chain[0]['start']:.2f}s - {chain[-1]['end']:.2f}s] "
                    f"\"{top_text[:40]}\" x{top_count}/{len(chain)}"
                )

        i = j

    return flagged


def _flag_hallucinations(segments: list[dict]) -> list[dict]:
    """Mark hallucination segments.

    Patterns detected:
      1. Island hallucinations
      2. Decoder-loop hallucinations
      3. Empty / ultra-short segments
      4. Identical-phrase chains
    """
    if len(segments) < 2:
        return segments

    flagged = 0

    for i, seg in enumerate(segments):
        if seg.get("hallucination"):
            continue

        text = seg.get("text", "")

        if not text.strip():
            seg["hallucination"] = True
            flagged += 1
            continue

        if seg["end"] - seg["start"] < 0.15:
            seg["hallucination"] = True
            flagged += 1
            continue

        if _is_decoder_loop(text):
            seg["hallucination"] = True
            flagged += 1

            words = text.strip().split()
            preview = " ".join(words[:5]) + "..." if len(words) > 5 else text.strip()

            logger.info(
                f"  Flagged decoder-loop hallucination: "
                f"[{seg['start']:.2f}s - {seg['end']:.2f}s] "
                f"\"{preview}\" ({len(words)} words)"
            )
            continue

        duration = seg["end"] - seg["start"]
        if duration > 3.0:
            continue

        prev_real_end: float | None = None
        for k in range(i - 1, -1, -1):
            if not segments[k].get("hallucination"):
                prev_real_end = segments[k]["end"]
                break

        next_real_start: float | None = None
        for k in range(i + 1, len(segments)):
            if not segments[k].get("hallucination"):
                next_real_start = segments[k]["start"]
                break

        gap_before = seg["start"] - prev_real_end if prev_real_end is not None else seg["start"]
        gap_after = (
            next_real_start - seg["end"]
            if next_real_start is not None
            else float("inf")
        )

        if gap_before >= 8.0 and gap_after >= 8.0:
            seg["hallucination"] = True
            flagged += 1

            logger.info(
                f"  Flagged island hallucination: "
                f"[{seg['start']:.2f}s - {seg['end']:.2f}s] "
                f"\"{seg['text']}\" "
                f"(gaps: {gap_before:.1f}s / {gap_after:.1f}s)"
            )

    flagged += _flag_identical_chains(segments)

    if flagged:
        logger.info(f"  Flagged {flagged} hallucination(s)")

    return segments


def _detect_asr_gaps(
    segments: list[dict],
    video_duration: float,
    min_gap: float = 15.0,
) -> list[dict]:
    """Find time spans with no real speech, ignoring hallucination segments."""
    real = [s for s in segments if not s.get("hallucination")]
    gaps: list[dict] = []

    if not real:
        if video_duration and video_duration >= min_gap:
            return [
                {
                    "start": 0.0,
                    "end": round(video_duration, 2),
                    "duration": round(video_duration, 2),
                    "hallucination_count": sum(1 for s in segments if s.get("hallucination")),
                    "reason": "hallucination_only" if segments else "no_speech",
                }
            ]
        return []

    # Gap from video start to first real speech.
    first_start = real[0]["start"]
    if first_start >= min_gap:
        gaps.append(
            {
                "start": 0.0,
                "end": round(first_start, 2),
                "duration": round(first_start, 2),
                "hallucination_count": 0,
                "reason": "no_speech",
            }
        )

    # Gaps between real speech segments.
    for prev, nxt in zip(real, real[1:]):
        gap_start = prev["end"]
        gap_end = nxt["start"]
        gap_len = gap_end - gap_start

        if gap_len >= min_gap:
            hallucinations_inside = [
                s
                for s in segments
                if s.get("hallucination")
                and s["start"] >= gap_start
                and s["end"] <= gap_end
            ]

            gaps.append(
                {
                    "start": round(gap_start, 2),
                    "end": round(gap_end, 2),
                    "duration": round(gap_len, 2),
                    "hallucination_count": len(hallucinations_inside),
                    "reason": "hallucination_only"
                    if hallucinations_inside
                    else "no_speech",
                }
            )

    # Gap from last real speech to video end.
    last_end = real[-1]["end"]
    tail_len = video_duration - last_end
    if tail_len >= min_gap:
        hallucinations_inside = [
            s
            for s in segments
            if s.get("hallucination")
            and s["start"] >= last_end
            and s["end"] <= video_duration
        ]

        gaps.append(
            {
                "start": round(last_end, 2),
                "end": round(video_duration, 2),
                "duration": round(tail_len, 2),
                "hallucination_count": len(hallucinations_inside),
                "reason": "hallucination_only" if hallucinations_inside else "no_speech",
            }
        )

    if gaps:
        logger.info(f"  Detected {len(gaps)} ASR gap(s):")
        for g in gaps:
            logger.info(
                f"    [{g['start']:.1f}s - {g['end']:.1f}s] "
                f"{g['duration']:.1f}s "
                f"({g['reason']}, {g['hallucination_count']} hallucinations)"
            )

    return gaps


def transcribe(
    video_path: str,
    output_path: str,
    model_repo: str = DEFAULT_MODEL,
    language: str | None = None,
    video_duration: float | None = None,
) -> dict:
    """Transcribe a video/audio file and write transcript JSON.

    Output schema:
      {
        "text": str,
        "language": str,
        "segments": [
          {"start": float, "end": float, "text": str, "hallucination": bool?}
        ],
        "asr_gaps": [...]
      }
    """
    logger.info(f"Transcribing: {video_path}")
    t0 = time.time()

    model = get_whisper_model(model_repo)

    transcribe_kwargs = {
        "beam_size": 5,
        "word_timestamps": True,
        "condition_on_previous_text": False,
        "compression_ratio_threshold": 1.8,
        "no_speech_threshold": 0.5,
        "vad_filter": True,
    }

    if language:
        transcribe_kwargs["language"] = language

    fw_segments, info = model.transcribe(video_path, **transcribe_kwargs)

    segments: list[dict] = []
    for seg in fw_segments:
        text = (seg.text or "").strip()
        segments.append(
            {
                "start": round(float(seg.start), 2),
                "end": round(float(seg.end), 2),
                "text": text,
            }
        )

    elapsed = time.time() - t0

    segments = _flag_hallucinations(segments)

    if video_duration is None:
        video_duration = segments[-1]["end"] if segments else 0.0

    asr_gaps = _detect_asr_gaps(segments, float(video_duration))

    full_text = " ".join(
        seg["text"] for seg in segments if not seg.get("hallucination")
    ).strip()

    output = {
        "text": full_text,
        "language": getattr(info, "language", "unknown") or "unknown",
        "segments": segments,
        "asr_gaps": asr_gaps,
    }

    out = Path(output_path)
    out.parent.mkdir(parents=True, exist_ok=True)

    with out.open("w", encoding="utf-8") as f:
        json.dump(output, f, ensure_ascii=False, indent=2)

    logger.info(
        f"Transcription complete: {len(segments)} segments "
        f"({sum(1 for s in segments if s.get('hallucination'))} hallucinations), "
        f"{len(asr_gaps)} ASR gap(s), "
        f"{elapsed:.1f}s elapsed, saved to {output_path}"
    )

    return output


def get_transcript(video_id: str, video_duration: float | None = None) -> dict:
    """Cache-or-compute wrapper.

    Returns the transcript dict matching the schema used by overview.py /
    adjudicator.py.
    """
    from .config import TRANSCRIPT_CACHE_DIR, video_path

    cache = TRANSCRIPT_CACHE_DIR / f"{video_id}.json"

    if cache.exists():
        return json.loads(cache.read_text(encoding="utf-8"))

    v = video_path(video_id)

    if not v.exists():
        logger.warning(f"[asr] video not found: {v} — returning empty transcript")

        empty = {
            "text": "",
            "language": "unknown",
            "segments": [],
            "asr_gaps": [],
        }

        TRANSCRIPT_CACHE_DIR.mkdir(parents=True, exist_ok=True)
        cache.write_text(json.dumps(empty, ensure_ascii=False, indent=2), encoding="utf-8")
        return empty

    return transcribe(
        str(v),
        str(cache),
        model_repo=DEFAULT_MODEL,
        language=None,
        video_duration=video_duration,
    )


if __name__ == "__main__":
    import argparse

    logging.basicConfig(level=logging.INFO)

    parser = argparse.ArgumentParser(
        description="Transcribe video audio with faster-whisper"
    )
    parser.add_argument("--input", required=True, help="Path to video file")
    parser.add_argument("--output", default="output/transcript.json")
    parser.add_argument("--model", default=DEFAULT_MODEL)
    parser.add_argument("--language", default=None)
    parser.add_argument("--duration", type=float, default=None)
    args = parser.parse_args()

    result = transcribe(
        args.input,
        args.output,
        model_repo=args.model,
        language=args.language,
        video_duration=args.duration,
    )

    print(f"Full text: {result['text'][:200]}...")
    print(f"Language: {result['language']}")
    print(f"Segments: {len(result['segments'])}")
    print(f"ASR gaps: {len(result['asr_gaps'])}")
