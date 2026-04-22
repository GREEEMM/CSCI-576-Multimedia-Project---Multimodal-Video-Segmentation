"""Standalone probe: how well does PANNs separate ad vs non-ad on our 5 test videos?

Runs SoundEventDetection (frame-level) over each video's audio, aggregates
per-hop probabilities for a handful of ad-relevant AudioSet classes, then
reports per-GT-ad vs non-ad mean for each class.

Usage:
    python -m experiments.traditional_signals.probe_panns
"""
from __future__ import annotations
import json
import subprocess
import time
from pathlib import Path
import numpy as np
import torch

from panns_inference import SoundEventDetection, labels
from .config import VIDEOS_DIR, GT_DIR

SR = 32000  # PANNs requirement
HOP_S = 1.0

# Candidate ad-indicator classes and their index in AudioSet.
AD_CLASSES = {
    "Music": 137,
    "Background music": 267,
    "Theme music": 268,
    "Jingle (music)": 269,
    "Jingle, tinkle": 495,
    "Sound effect": 504,
}
SPEECH_CLASSES = {
    "Speech": 0,
    "Narration, monologue": 5,
}


def load_audio(video: Path) -> np.ndarray:
    cmd = ["ffmpeg", "-v", "error", "-i", str(video),
           "-ac", "1", "-ar", str(SR), "-f", "s16le", "-"]
    raw = subprocess.check_output(cmd)
    return np.frombuffer(raw, dtype=np.int16).astype(np.float32) / 32768.0


def load_gt(video_id: str) -> list[tuple[float, float]]:
    data = json.loads((GT_DIR / f"{video_id}.json").read_text())
    return [(s["final_video_start_seconds"], s["final_video_end_seconds"])
            for s in data["timeline_segments"] if s["type"] == "ad"]


def run_sed(sed, audio: np.ndarray) -> np.ndarray:
    """Returns (T, 527) framewise probs. PANNs internal frame hop is 10 ms."""
    batch = audio[None, :]
    out = sed.inference(batch)          # (1, T, 527)
    return out[0]


def aggregate_to_hop(frame_probs: np.ndarray, audio_seconds: float,
                     hop_s: float) -> np.ndarray:
    """Average framewise output into fixed hop_s bins aligned to wall clock."""
    T, C = frame_probs.shape
    frame_dt = audio_seconds / T
    N = int(np.ceil(audio_seconds / hop_s))
    out = np.zeros((N, C), dtype=np.float32)
    counts = np.zeros(N, dtype=np.int32)
    for i in range(T):
        t = i * frame_dt
        b = min(int(t / hop_s), N - 1)
        out[b] += frame_probs[i]
        counts[b] += 1
    out /= np.maximum(counts, 1)[:, None]
    return out


def separation(track: np.ndarray, gts: list[tuple[float, float]],
               hop_s: float) -> tuple[list[float], float]:
    N = len(track)
    mask = np.ones(N, dtype=bool)
    per_ad = []
    for s, e in gts:
        a = max(0, int(s / hop_s)); b = min(N, int(np.ceil(e / hop_s)))
        per_ad.append(float(track[a:b].mean()))
        mask[a:b] = False
    non_ad = float(track[mask].mean())
    return per_ad, non_ad


def main():
    device = "mps" if torch.backends.mps.is_available() else \
             ("cuda" if torch.cuda.is_available() else "cpu")
    print(f"device={device}")
    # panns_inference only supports cuda/cpu; force cpu if no cuda.
    sed_device = "cuda" if device == "cuda" else "cpu"
    sed = SoundEventDetection(checkpoint_path=None, device=sed_device)

    video_ids = sorted(p.stem for p in VIDEOS_DIR.glob("test_*.mp4"))

    # Build a fused "ad-ness" proxy: mean(ad classes) - mean(speech classes).
    print("\n=== Per-class separation (ad mean / non-ad mean) ===")
    print(f"{'video':10s} {'class':22s} "
          f"{'ad1':>6s} {'ad2':>6s} {'ad3':>6s} {'nonad':>6s} {'gap':>6s}")

    for vid in video_ids:
        video = VIDEOS_DIR / f"{vid}.mp4"
        t0 = time.time()
        audio = load_audio(video)
        frame_probs = run_sed(sed, audio)
        dur = len(audio) / SR
        track = aggregate_to_hop(frame_probs, dur, HOP_S)
        gts = load_gt(vid)
        print(f"  [{vid}] audio={dur:.1f}s frames={frame_probs.shape[0]} "
              f"elapsed={time.time()-t0:.1f}s")

        rows = []
        for name, idx in {**AD_CLASSES, **SPEECH_CLASSES}.items():
            c = track[:, idx]
            per_ad, nonad = separation(c, gts, HOP_S)
            gap = np.mean(per_ad) - nonad
            rows.append((name, per_ad, nonad, gap))
        for name, per_ad, nonad, gap in rows:
            pa = "  ".join(f"{x:.2f}" for x in per_ad)
            print(f"{vid:10s} {name:22s} {pa}  {nonad:.2f}  {gap:+.2f}")

        # Combined proxy: mean of ad classes minus mean of speech classes.
        ad_mix = np.mean([track[:, i] for i in AD_CLASSES.values()], axis=0)
        sp_mix = np.mean([track[:, i] for i in SPEECH_CLASSES.values()], axis=0)
        proxy = ad_mix - sp_mix
        per_ad, nonad = separation(proxy, gts, HOP_S)
        pa = "  ".join(f"{x:+.2f}" for x in per_ad)
        print(f"{vid:10s} {'[ad-speech proxy]':22s} {pa}  {nonad:+.2f}  "
              f"{np.mean(per_ad)-nonad:+.2f}")
        print()


if __name__ == "__main__":
    main()
