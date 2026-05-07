"""Layer 1a: Speech transcription using mlx-whisper.

Post-processing:
  1. Flag "island" hallucinations — short segments isolated by large gaps on
     both sides (Whisper decoding music-only / silent intervals).
  2. Detect ASR gaps — contiguous time spans where no real speech exists
     (only silence, music, or hallucinations).  These are exported as
     ``asr_gaps`` so downstream layers know the transcript is unreliable
     and should rely on visual signals instead.
"""

import json
import logging
import time
from pathlib import Path

from faster_whisper import WhisperModel

logger = logging.getLogger(__name__)

DEFAULT_MODEL = "mlx-community/whisper-large-v3-turbo"


def _is_decoder_loop(text: str, min_repeats: int = 4) -> bool:
    """Detect Whisper decoder-loop hallucinations.

    Three sub-patterns all return True:
      (a) Single word ≥ 60% of tokens with ≥ min_repeats occurrences
          (e.g. "mixing mixing mixing ...")
      (b) Top bigram ≥ 50% of bigrams with ≥ 3 occurrences
          (e.g. "Shh. Shh. Shh. ..." after punctuation strip,
          or repeated "no no" pairs)
      (c) Top trigram ≥ 40% of trigrams with ≥ 2 occurrences
          (e.g. "u don't upset me  u don't upset me  u don't upset me")
    """
    words = text.strip().lower().split()
    if len(words) < min_repeats:
        return False
    from collections import Counter
    counts = Counter(words)
    top_word, top_count = counts.most_common(1)[0]
    if top_count >= min_repeats and top_count / len(words) >= 0.6:
        return True

    # Bigram loop — catches "shh. shh. shh." and "no no no no"
    if len(words) >= 4:
        bigrams = list(zip(words, words[1:]))
        bc = Counter(bigrams)
        top_bg, top_bg_count = bc.most_common(1)[0]
        if top_bg_count >= 3 and top_bg_count / len(bigrams) >= 0.5:
            return True

    # Trigram loop — catches "u don't upset me" style multi-word phrase loops
    if len(words) >= 6:
        trigrams = list(zip(words, words[1:], words[2:]))
        tc = Counter(trigrams)
        top_tg, top_tg_count = tc.most_common(1)[0]
        if top_tg_count >= 2 and top_tg_count / len(trigrams) >= 0.4:
            return True

    return False


def _flag_identical_chains(
    segments: list[dict],
    min_chain_len: int = 5,
    identity_ratio: float = 0.8,
) -> int:
    """Flag runs of ≥ min_chain_len consecutive segments whose normalized text
    is mostly identical (≥ identity_ratio share a common value).

    Catches the case where Whisper emits the same short phrase as many
    back-to-back segments — each individual segment is too short / not a
    decoder-loop on its own, but the chain is clearly hallucinated.
    """
    if len(segments) < min_chain_len:
        return 0

    def _norm(t: str) -> str:
        return " ".join(t.strip().lower().split())

    flagged = 0
    i = 0
    while i < len(segments):
        if segments[i].get("hallucination"):
            i += 1
            continue
        j = i
        # extend chain while not crossing a hallucination-flagged segment.
        # (segments[i] is guaranteed not hallucinated because of the guard
        # above, so j advances at least once.)
        while j < len(segments) and not segments[j].get("hallucination"):
            j += 1
        chain = segments[i:j]
        if len(chain) >= min_chain_len:
            from collections import Counter
            texts = [_norm(s.get("text", "")) for s in chain]
            top_text, top_count = Counter(texts).most_common(1)[0]
            if top_text and top_count / len(chain) >= identity_ratio:
                for s in chain:
                    if _norm(s.get("text", "")) == top_text:
                        s["hallucination"] = True
                        flagged += 1
                logger.info(
                    f"  Flagged identical-phrase chain [{chain[0]['start']:.2f}s - "
                    f"{chain[-1]['end']:.2f}s] \"{top_text[:40]}\" "
                    f"×{top_count}/{len(chain)}"
                )
        # j > i always (guaranteed by the guard), so just advance to j.
        i = j
    return flagged


def _flag_hallucinations(segments: list[dict]) -> list[dict]:
    """Mark hallucination segments.

    Patterns detected:
      1. **Island hallucinations** — short segments (≤3s) isolated by large
         gaps (≥8s) on both sides.
      2. **Decoder-loop hallucinations** — word / bigram / trigram repeats
         dominating a single segment.
      3. **Empty / ultra-short segments** — text empty after strip, OR
         duration < 0.15s (Whisper degenerate output during music/noise).
      4. **Identical-phrase chains** — ≥5 consecutive segments whose text
         is mostly the same short phrase (catches multi-segment loops that
         pattern 2 misses because each individual segment is only 1–2 reps).
    """
    if len(segments) < 2:
        return segments

    flagged = 0
    for i, seg in enumerate(segments):
        if seg.get("hallucination"):
            continue

        # Pattern 3a: empty text
        if not (seg.get("text", "") or "").strip():
            seg["hallucination"] = True
            flagged += 1
            continue

        # Pattern 3b: ultra-short duration (Whisper degenerate output)
        if seg["end"] - seg["start"] < 0.15:
            seg["hallucination"] = True
            flagged += 1
            continue

        # Pattern 2: decoder loop (any length)
        if _is_decoder_loop(seg.get("text", "")):
            seg["hallucination"] = True
            flagged += 1
            words = seg["text"].strip().split()
            preview = " ".join(words[:5]) + "..." if len(words) > 5 else seg["text"].strip()
            logger.info(
                f"  Flagged decoder-loop hallucination: [{seg['start']:.2f}s - {seg['end']:.2f}s] "
                f"\"{preview}\" ({len(words)} words)"
            )
            continue

        # Pattern 1: isolated short segment.
        # Gaps are measured to the nearest NON-hallucinated neighbor so that
        # clusters of successive hallucinations are still detected — otherwise
        # only the first of a cluster gets flagged and the rest look "adjacent
        # to real speech".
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
        gap_after = next_real_start - seg["end"] if next_real_start is not None else float("inf")
        if gap_before >= 8.0 and gap_after >= 8.0:
            seg["hallucination"] = True
            flagged += 1
            logger.info(
                f"  Flagged island hallucination: [{seg['start']:.2f}s - {seg['end']:.2f}s] "
                f"\"{seg['text']}\" (gaps: {gap_before:.1f}s / {gap_after:.1f}s)"
            )

    # Pattern 4: identical-phrase chains (run AFTER per-segment passes so that
    # already-flagged degenerates don't disrupt chain detection)
    flagged += _flag_identical_chains(segments)

    if flagged:
        logger.info(f"  Flagged {flagged} hallucination(s)")
    return segments


def _detect_asr_gaps(
    segments: list[dict],
    video_duration: float,
    min_gap: float = 15.0,
) -> list[dict]:
    """Find time spans with no real speech (ignoring hallucination segments).

    A gap is a contiguous region longer than *min_gap* seconds between two
    non-hallucination segments.  Hallucination segments inside a gap do NOT
    break it — they reinforce the gap's existence.
    """
    real = [s for s in segments if not s.get("hallucination")]
    gaps: list[dict] = []

    checkpoints = [(0.0, "video_start")]
    for s in real:
        checkpoints.append((s["end"], "speech_end"))
    checkpoints.sort()

    for i, (t, _) in enumerate(checkpoints):
        next_real_start = None
        for s in real:
            if s["start"] > t + 0.01:
                next_real_start = s["start"]
                break
        if next_real_start is None:
            next_real_start = video_duration

        gap_len = next_real_start - t
        if gap_len >= min_gap:
            hallucinations_inside = [
                s for s in segments
                if s.get("hallucination") and s["start"] >= t and s["end"] <= next_real_start
            ]
            gaps.append({
                "start": round(t, 2),
                "end": round(next_real_start, 2),
                "duration": round(gap_len, 2),
                "hallucination_count": len(hallucinations_inside),
                "reason": "no_speech" if not hallucinations_inside else "hallucination_only",
            })

    merged: list[dict] = []
    for g in sorted(gaps, key=lambda x: x["start"]):
        if merged and g["start"] <= merged[-1]["end"] + 1.0:
            merged[-1]["end"] = max(merged[-1]["end"], g["end"])
            merged[-1]["duration"] = round(merged[-1]["end"] - merged[-1]["start"], 2)
        else:
            merged.append(dict(g))

    for g in merged:
        h_inside = [
            s for s in segments
            if s.get("hallucination") and s["start"] >= g["start"] and s["end"] <= g["end"]
        ]
        g["hallucination_count"] = len(h_inside)
        g["reason"] = "hallucination_only" if h_inside else "no_speech"

    if merged:
        logger.info(f"  Detected {len(merged)} ASR gap(s):")
        for g in merged:
            logger.info(
                f"    [{g['start']:.1f}s - {g['end']:.1f}s] "
                f"{g['duration']:.1f}s ({g['reason']}, {g['hallucination_count']} hallucinations)"
            )
    return merged


def transcribe(
    video_path: str,
    output_path: str,
    model_repo: str = DEFAULT_MODEL,
    language: str | None = None,
    video_duration: float | None = None,
) -> dict:
    logger.info(f"Transcribing: {video_path}")
    t0 = time.time()

    kwargs = {
        "path_or_hf_repo": model_repo,
        "word_timestamps": True,
        "condition_on_previous_text": False,
        "compression_ratio_threshold": 1.8,
        "no_speech_threshold": 0.5,
    }
    if language:
        kwargs["language"] = language

    result = faster_whisper.transcribe(video_path, **kwargs)
    elapsed = time.time() - t0

    segments = [
        {
            "start": round(seg["start"], 2),
            "end": round(seg["end"], 2),
            "text": seg["text"].strip(),
        }
        for seg in result["segments"]
    ]

    segments = _flag_hallucinations(segments)

    if video_duration is None:
        video_duration = segments[-1]["end"] if segments else 0.0
    asr_gaps = _detect_asr_gaps(segments, video_duration)

    full_text = " ".join(
        seg["text"] for seg in segments if not seg.get("hallucination")
    )
    output = {
        "text": full_text,
        "language": result.get("language", "unknown"),
        "segments": segments,
        "asr_gaps": asr_gaps,
    }

    Path(output_path).parent.mkdir(parents=True, exist_ok=True)
    with open(output_path, "w", encoding="utf-8") as f:
        json.dump(output, f, ensure_ascii=False, indent=2)

    logger.info(
        f"Transcription complete: {len(segments)} segments "
        f"({sum(1 for s in segments if s.get('hallucination'))} hallucinations), "
        f"{len(asr_gaps)} ASR gap(s), {elapsed:.1f}s elapsed, saved to {output_path}"
    )
    return output


def get_transcript(video_id: str, video_duration: float | None = None) -> dict:
    """Cache-or-compute wrapper. Returns the transcript dict matching the
    schema used by overview.py / adjudicator.py."""
    from .config import TRANSCRIPT_CACHE_DIR, video_path

    cache = TRANSCRIPT_CACHE_DIR / f"{video_id}.json"
    if cache.exists():
        return json.loads(cache.read_text())
    v = video_path(video_id)
    if not v.exists():
        logger.warning(f"[asr] video not found: {v} — returning empty transcript")
        empty = {"text": "", "language": "unknown", "segments": [], "asr_gaps": []}
        TRANSCRIPT_CACHE_DIR.mkdir(parents=True, exist_ok=True)
        cache.write_text(json.dumps(empty))
        return empty
    return transcribe(str(v), str(cache), video_duration=video_duration)


if __name__ == "__main__":
    import argparse

    logging.basicConfig(level=logging.INFO)

    parser = argparse.ArgumentParser(description="Transcribe video audio with mlx-whisper")
    parser.add_argument("--input", required=True, help="Path to video file")
    parser.add_argument("--output", default="output/transcript.json")
    parser.add_argument("--model", default=DEFAULT_MODEL)
    parser.add_argument("--language", default=None)
    args = parser.parse_args()

    result = transcribe(args.input, args.output, args.model, args.language)
    print(f"Full text: {result['text'][:200]}...")
    print(f"Language: {result['language']}")
    print(f"Segments: {len(result['segments'])}")
