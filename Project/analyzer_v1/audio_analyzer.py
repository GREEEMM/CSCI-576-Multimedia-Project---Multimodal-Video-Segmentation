"""Layer 1b: Audio signal analysis using librosa.

Detects two ad-relevant acoustic signals:
  - silence intervals (dead air between segments)
  - music-only intervals (jingles / background music with no speech)

The speech-vs-music discriminator uses a two-feature rule:
  - zero-crossing rate (ZCR) is elevated for voiced speech (fricatives/sibilants)
    and lower & steadier for music
  - spectral flatness is higher for music/noise and lower for tonal speech

Silence threshold is relative (ratio of median RMS) so it adapts to the
loudness of the input instead of using a fixed absolute value that fails on
loud / dynamic-range-compressed content.
"""

import json
import logging
import time
from pathlib import Path

import librosa
import numpy as np

logger = logging.getLogger(__name__)


def _merge_intervals(intervals: list[dict], merge_gap: float = 1.0) -> list[dict]:
    if not intervals:
        return []
    intervals = sorted(intervals, key=lambda x: x["start"])
    merged = [intervals[0].copy()]
    for iv in intervals[1:]:
        if iv["type"] == merged[-1]["type"] and iv["start"] - merged[-1]["end"] <= merge_gap:
            merged[-1]["end"] = max(merged[-1]["end"], iv["end"])
        else:
            merged.append(iv.copy())
    return merged


def _detect_silence_intervals(
    rms: np.ndarray,
    times: np.ndarray,
    abs_threshold: float,
    rel_threshold: float,
    min_duration: float,
) -> list[dict]:
    """Silence = RMS below max(abs_threshold, median * rel_threshold)."""
    median_rms = float(np.median(rms))
    thresh = max(abs_threshold, median_rms * rel_threshold)
    logger.info(
        f"  silence threshold = {thresh:.4f} "
        f"(abs={abs_threshold}, median*{rel_threshold}={median_rms*rel_threshold:.4f})"
    )

    signals = []
    in_silence = False
    silence_start = 0.0
    for t, energy in zip(times, rms):
        if energy < thresh and not in_silence:
            in_silence = True
            silence_start = float(t)
        elif energy >= thresh and in_silence:
            in_silence = False
            if float(t) - silence_start >= min_duration:
                signals.append({
                    "start": round(silence_start, 2),
                    "end": round(float(t), 2),
                    "type": "silence",
                })
    if in_silence and float(times[-1]) - silence_start >= min_duration:
        signals.append({
            "start": round(silence_start, 2),
            "end": round(float(times[-1]), 2),
            "type": "silence",
        })
    return signals


def _detect_music_only_intervals(
    y: np.ndarray,
    sr: int,
    hop_length: int,
    frame_length: int,
    min_duration: float,
) -> list[dict]:
    """Flag music-only segments.

    Music-only frames are voiced (rms not silent) but have low zero-crossing
    rate variance and high spectral flatness — the opposite of speech.
    """
    rms = librosa.feature.rms(y=y, frame_length=frame_length, hop_length=hop_length)[0]
    zcr = librosa.feature.zero_crossing_rate(y=y, frame_length=frame_length, hop_length=hop_length)[0]
    flat = librosa.feature.spectral_flatness(y=y, n_fft=frame_length, hop_length=hop_length)[0]
    times = librosa.frames_to_time(np.arange(len(rms)), sr=sr, hop_length=hop_length)

    median_rms = float(np.median(rms))
    rms_mask = rms > max(0.005, median_rms * 0.3)  # voiced-ish frames only
    # music heuristic: flatness > 0.25 AND zcr < 0.12 AND voiced
    is_music = rms_mask & (flat > 0.25) & (zcr < 0.12)

    # smooth with a 2s majority vote
    win_frames = max(1, int(2.0 * sr / hop_length))
    kernel = np.ones(win_frames) / win_frames
    smooth = np.convolve(is_music.astype(float), kernel, mode="same")
    is_music_smooth = smooth > 0.5

    intervals = []
    i = 0
    n = len(is_music_smooth)
    while i < n:
        if is_music_smooth[i]:
            j = i
            while j < n and is_music_smooth[j]:
                j += 1
            start_t = float(times[i])
            end_t = float(times[min(j, n - 1)])
            if end_t - start_t >= min_duration:
                intervals.append({
                    "start": round(start_t, 2),
                    "end": round(end_t, 2),
                    "type": "music",
                })
            i = j
        else:
            i += 1

    return _merge_intervals(intervals, merge_gap=2.0)


def analyze_audio(
    video_path: str,
    output_path: str,
    silence_abs_threshold: float = 0.005,
    silence_rel_threshold: float = 0.3,
    min_silence_duration: float = 1.5,
    min_music_duration: float = 5.0,
    detect_music: bool = True,
) -> list[dict]:
    """Compute RMS energy and detect silent + music-only intervals."""
    logger.info(f"Analyzing audio: {video_path}")
    t0 = time.time()

    y, sr = librosa.load(video_path, sr=22050, mono=True)
    hop_length = 512
    frame_length = 2048
    rms = librosa.feature.rms(y=y, frame_length=frame_length, hop_length=hop_length)[0]
    times = librosa.frames_to_time(np.arange(len(rms)), sr=sr, hop_length=hop_length)

    signals = _detect_silence_intervals(
        rms, times,
        abs_threshold=silence_abs_threshold,
        rel_threshold=silence_rel_threshold,
        min_duration=min_silence_duration,
    )

    if detect_music:
        music = _detect_music_only_intervals(y, sr, hop_length, frame_length, min_music_duration)
        signals.extend(music)
        signals.sort(key=lambda x: x["start"])

    elapsed = time.time() - t0

    Path(output_path).parent.mkdir(parents=True, exist_ok=True)
    with open(output_path, "w", encoding="utf-8") as f:
        json.dump(signals, f, indent=2)

    silence_count = sum(1 for s in signals if s["type"] == "silence")
    music_count = sum(1 for s in signals if s["type"] == "music")
    logger.info(
        f"Audio analysis complete: {silence_count} silence + {music_count} music intervals, "
        f"{elapsed:.1f}s elapsed, saved to {output_path}"
    )
    return signals


if __name__ == "__main__":
    import argparse

    logging.basicConfig(level=logging.INFO)

    parser = argparse.ArgumentParser(description="Analyze audio signals with librosa")
    parser.add_argument("--input", required=True, help="Path to video file")
    parser.add_argument("--output", default="output/audio_signals.json")
    parser.add_argument("--silence-abs-threshold", type=float, default=0.005)
    parser.add_argument("--silence-rel-threshold", type=float, default=0.3)
    parser.add_argument("--min-silence", type=float, default=1.5)
    parser.add_argument("--min-music", type=float, default=5.0)
    parser.add_argument("--no-music", action="store_true")
    args = parser.parse_args()

    signals = analyze_audio(
        args.input, args.output,
        silence_abs_threshold=args.silence_abs_threshold,
        silence_rel_threshold=args.silence_rel_threshold,
        min_silence_duration=args.min_silence,
        min_music_duration=args.min_music,
        detect_music=not args.no_music,
    )
    print(f"Detected {len(signals)} intervals")
    for s in signals:
        print(f"  [{s['start']:.1f}s - {s['end']:.1f}s] {s['type']}")
