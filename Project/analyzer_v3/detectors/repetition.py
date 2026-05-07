"""repetition detector — finds visual duplicates within a single video.

Algorithm:
  1. Sample frames at `fps` (default 1 fps), extract via ffmpeg pipe to numpy
  2. Compute pHash per frame (imagehash.phash, 64-bit)
  3. For each pair (i, j>i): compute Hamming distance, keep matches ≤ thresh
  4. Group matches by offset d=j-i; consecutive (i, i+d) matches → a run
  5. Each run of length ≥ min_dur seconds is a repetition.
     - First occurrence (i .. i+L) = ref (the "original")
     - Second occurrence (i+d .. i+d+L) = copy = the predicted segment

Returns: list of {start, end, type='repetition', ref_start, ref_end, confidence}.

Note: the FIRST occurrence is treated as reference (not non-content); the
SECOND occurrence is the inserted copy reported as non-content. This matches
the synth_v3 GT semantics.
"""
from __future__ import annotations

import io
import json
import subprocess
import time
from dataclasses import dataclass
from pathlib import Path

import imagehash
import numpy as np
from PIL import Image


@dataclass
class FramePack:
    timestamps: np.ndarray   # shape (N,)
    hashes: list             # list of imagehash.ImageHash, length N


def _ffprobe_dims(video: Path) -> tuple[int, int]:
    out = subprocess.run(
        ["ffprobe", "-v", "error", "-select_streams", "v:0",
         "-show_entries", "stream=width,height", "-of", "json", str(video)],
        check=True, capture_output=True, text=True,
    ).stdout
    info = json.loads(out)["streams"][0]
    return int(info["width"]), int(info["height"])


def _ffprobe_duration(video: Path) -> float:
    out = subprocess.run(
        ["ffprobe", "-v", "error", "-show_entries", "format=duration",
         "-of", "json", str(video)],
        check=True, capture_output=True, text=True,
    ).stdout
    return float(json.loads(out)["format"]["duration"])


def sample_frames(video: Path, *, fps: float = 1.0,
                   thumb_size: int = 64) -> FramePack:
    """Sample 1 frame per `1/fps` seconds, scaled to thumb_size×thumb_size."""
    w_orig, h_orig = _ffprobe_dims(video)
    duration = _ffprobe_duration(video)
    cmd = [
        "ffmpeg", "-i", str(video),
        "-vf", f"fps={fps},scale={thumb_size}:{thumb_size}",
        "-f", "rawvideo", "-pix_fmt", "rgb24",
        "-",
    ]
    proc = subprocess.run(cmd, capture_output=True, check=True)
    frame_size = thumb_size * thumb_size * 3
    n_frames = len(proc.stdout) // frame_size
    arr = np.frombuffer(proc.stdout, dtype=np.uint8)[:n_frames * frame_size]
    arr = arr.reshape(n_frames, thumb_size, thumb_size, 3)

    timestamps = np.arange(n_frames) / fps + (0.5 / fps)
    # Clamp to duration
    timestamps = np.clip(timestamps, 0.0, duration)
    hashes = [imagehash.phash(Image.fromarray(arr[i])) for i in range(n_frames)]
    return FramePack(timestamps=timestamps, hashes=hashes)


def find_repetitions(pack: FramePack, *,
                      hash_thresh: int = 6,
                      min_dur_s: float = 10.0,
                      min_gap_s: float = 30.0,
                      fps: float = 1.0) -> list[dict]:
    """Find repetition runs in the sampled frame pack.

    - hash_thresh: max Hamming distance between matching frames
    - min_dur_s: minimum length of repetition (filters spurious chains)
    - min_gap_s: minimum offset between ref and copy (avoids matching adjacent
      static-scene frames as a 'repetition')
    """
    n = len(pack.hashes)
    bits = np.array([np.unpackbits(np.array(h.hash, dtype=np.uint8))
                      for h in pack.hashes], dtype=np.uint8)  # (n, 64)

    min_offset = int(round(min_gap_s * fps))
    min_run_frames = int(round(min_dur_s * fps))

    # Compute pairwise distances. O(n^2 * 64) — for n=2000 that's 256M bit ops,
    # well under a second with numpy.
    by_offset: dict[int, list[int]] = {}
    for d in range(min_offset, n):
        # XOR rows i and i+d
        a = bits[:n - d]
        b = bits[d:]
        dist = (a ^ b).sum(axis=1)  # (n-d,)
        idx = np.flatnonzero(dist <= hash_thresh)
        if len(idx):
            by_offset[d] = idx.tolist()

    # For each offset, find maximal consecutive runs
    repetitions = []
    for d, indices in by_offset.items():
        if not indices:
            continue
        runs = []
        cur_s = cur_e = indices[0]
        for i in indices[1:]:
            if i == cur_e + 1:
                cur_e = i
            else:
                runs.append((cur_s, cur_e))
                cur_s = cur_e = i
        runs.append((cur_s, cur_e))
        for s, e in runs:
            run_len = e - s + 1
            if run_len < min_run_frames:
                continue
            ref_start = float(pack.timestamps[s]) - 0.5 / fps
            ref_end = float(pack.timestamps[e]) + 0.5 / fps
            copy_start = float(pack.timestamps[s + d]) - 0.5 / fps
            copy_end = float(pack.timestamps[e + d]) + 0.5 / fps
            # Reject ref/copy windows that overlap in time. min_gap_s only
            # guarantees a 30-frame START-to-START offset; for long matches
            # (e.g. 6-min runs at 30 s offset) the COPY window starts well
            # before the REF window ends, so they share most of the same
            # audio samples — audio_correlation() then trivially clears 0.85
            # purely from the overlap (auto-correlation), producing FPs on
            # any long continuous audio. Require the segments to be disjoint.
            if copy_start < ref_end:
                continue
            repetitions.append({
                "start": round(max(0.0, copy_start), 3),
                "end": round(copy_end, 3),
                "type": "repetition",
                "category": "non-content",
                "title": "duplicate of earlier segment",
                "confidence": round(1.0 - (run_len and 0.0), 3),
                "ref_start": round(max(0.0, ref_start), 3),
                "ref_end": round(ref_end, 3),
                "_offset_frames": int(d),
                "_run_frames": int(run_len),
            })
    return repetitions


def deduplicate_overlapping(reps: list[dict]) -> list[dict]:
    """If two repetitions cover overlapping copy ranges, keep the longer one."""
    reps_sorted = sorted(reps, key=lambda r: -(r["end"] - r["start"]))
    kept: list[dict] = []
    for r in reps_sorted:
        ok = True
        for k in kept:
            inter = max(0.0, min(r["end"], k["end"]) - max(r["start"], k["start"]))
            if inter > 0.5 * (r["end"] - r["start"]):
                ok = False
                break
        if ok:
            kept.append(r)
    return sorted(kept, key=lambda r: r["start"])


# --- audio match filter ---------------------------------------------------
# Lecture / news / animation footage is naturally repetitive visually
# (slides, talking head, anime cels). pHash alone is too generous.
# Synthesized repetition copies BOTH audio and video → audio cross-correlation
# is the strong discriminator (natural visual repeats have different audio).
#
# We use FFT-based cross-correlation on raw mono audio (8 kHz). The synth's
# ffmpeg cut+concat introduces ≈ 30-100ms of audio lag at clip boundaries
# (AAC priming, encoder delay). FFT cross-correlation finds the optimal lag
# automatically; identical-content audio gives peak correlation ≈ 0.95-0.99.
def _load_mono_audio(video: Path, sr: int = 8000) -> tuple[np.ndarray, int]:
    """Load whole-video mono audio at sr Hz. Cached on the function."""
    cache_key = str(video.resolve())
    cache = _load_mono_audio._cache
    if cache_key in cache:
        return cache[cache_key]
    out = subprocess.run(
        ["ffmpeg", "-i", str(video), "-ac", "1", "-ar", str(sr),
         "-f", "s16le", "-loglevel", "error", "-"],
        capture_output=True, check=True,
    ).stdout
    audio = np.frombuffer(out, dtype=np.int16).astype(np.float32)
    cache[cache_key] = (audio, sr)
    return audio, sr
_load_mono_audio._cache = {}


def audio_correlation(video: Path, ref_start: float, ref_end: float,
                       copy_start: float, copy_end: float) -> float:
    """Peak cross-correlation between two audio slices. ≈ 1.0 if identical
    content (modulo sub-second lag and re-encode noise)."""
    import scipy.signal
    audio, sr = _load_mono_audio(video)
    a0 = int(round(ref_start * sr))
    a1 = int(round(ref_end * sr))
    b0 = int(round(copy_start * sr))
    b1 = int(round(copy_end * sr))
    L = min(a1 - a0, b1 - b0)
    if L < sr:  # need ≥ 1 second
        return 0.0
    a = audio[a0:a0 + L].copy()
    b = audio[b0:b0 + L].copy()
    a -= a.mean(); b -= b.mean()
    xc = scipy.signal.correlate(a, b, mode="full", method="fft")
    denom = np.linalg.norm(a) * np.linalg.norm(b) + 1e-9
    return float(xc.max() / denom)


def filter_by_audio_match(video: Path, reps: list[dict],
                            min_corr: float = 0.85) -> list[dict]:
    """Keep only repetitions where audio also matches between ref and copy.

    Threshold rationale (M2 empirical):
      synthetic copy:        corr ≈ 0.95-0.99
      lecture coincidence:   corr ≈ 0.5-0.7  (same speaker on same slide,
                              two windows happen to have similar prosody)
      unrelated audio:       corr ≈ 0.01-0.05
    0.85 cleanly separates synthetic vs lecture coincidence.
    """
    out = []
    for r in reps:
        corr = audio_correlation(video, r["ref_start"], r["ref_end"],
                                   r["start"], r["end"])
        r["_audio_corr"] = round(corr, 3)
        if corr >= min_corr:
            out.append(r)
    return out


def detect(video: Path, *,
            fps: float = 1.0,
            thumb_size: int = 64,
            hash_thresh: int = 6,
            min_dur_s: float = 10.0,
            min_gap_s: float = 30.0,
            audio_corr_min: float = 0.85) -> list[dict]:
    t0 = time.time()
    pack = sample_frames(video, fps=fps, thumb_size=thumb_size)
    t1 = time.time()
    print(f"  [repetition] sampled {len(pack.hashes)} frames in {t1-t0:.1f}s")
    reps = find_repetitions(pack, hash_thresh=hash_thresh,
                              min_dur_s=min_dur_s, min_gap_s=min_gap_s, fps=fps)
    t2 = time.time()
    print(f"  [repetition] found {len(reps)} raw runs in {t2-t1:.1f}s")
    # Audio filter BEFORE dedup: each visual candidate may have a wrong-offset
    # twin (one with right ref, one with wrong ref pointing to a coincidentally
    # similar lecture frame). Audio correlation kills the wrong-ref version.
    # If we dedup first, we may keep the wrong-ref version and lose the right
    # one entirely.
    reps = filter_by_audio_match(video, reps, min_corr=audio_corr_min)
    t3 = time.time()
    print(f"  [repetition] {len(reps)} after audio match (threshold "
          f"{audio_corr_min}, +{t3-t2:.1f}s)")
    reps = deduplicate_overlapping(reps)
    print(f"  [repetition] {len(reps)} after visual dedup")
    # Strip internal debug fields before returning
    for r in reps:
        r.pop("_offset_frames", None)
        r.pop("_run_frames", None)
        r.pop("_audio_corr", None)
    return reps


if __name__ == "__main__":
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("video", type=Path)
    ap.add_argument("--fps", type=float, default=1.0)
    ap.add_argument("--hash-thresh", type=int, default=6)
    ap.add_argument("--min-dur", type=float, default=10.0)
    args = ap.parse_args()
    segs = detect(args.video, fps=args.fps,
                   hash_thresh=args.hash_thresh, min_dur_s=args.min_dur)
    print(json.dumps(segs, indent=2))
