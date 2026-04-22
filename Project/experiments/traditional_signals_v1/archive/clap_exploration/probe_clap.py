"""Standalone probe: zero-shot CLAP for ad detection.

Slides 10s windows (CLAP's native clip length) at 2s hop over each video's
audio, computes cosine similarity to a fixed set of ad / program prompts,
and reports per-GT-ad vs non-ad separation.

Usage:
    python -m experiments.traditional_signals.probe_clap
"""
from __future__ import annotations
import json
import subprocess
import time
from pathlib import Path
import numpy as np
import torch
from transformers import ClapModel, ClapProcessor

from .config import VIDEOS_DIR, GT_DIR

MODEL_ID = "laion/larger_clap_general"
SR = 48000
WINDOW_S = 10.0
HOP_S = 2.0
TRACK_HOP_S = 1.0        # output resolution aligned to other signals

AD_PROMPTS = [
    "a television commercial advertising a product",
    "a radio or TV advertisement",
    "a voice-over announcer selling a product",
    "a commercial break with upbeat music and narration",
    "a jingle promoting a brand",
]
PROGRAM_PROMPTS = [
    "a scene from a movie or TV drama",
    "people having a casual conversation",
    "a news anchor reporting",
    "a dialogue between characters in a show",
    "background score of a film",
]


def load_audio(video: Path, sr: int = SR) -> np.ndarray:
    raw = subprocess.check_output([
        "ffmpeg", "-v", "error", "-i", str(video),
        "-ac", "1", "-ar", str(sr), "-f", "s16le", "-"
    ])
    return np.frombuffer(raw, dtype=np.int16).astype(np.float32) / 32768.0


def load_gt(video_id: str) -> list[tuple[float, float]]:
    data = json.loads((GT_DIR / f"{video_id}.json").read_text())
    return [(s["final_video_start_seconds"], s["final_video_end_seconds"])
            for s in data["timeline_segments"] if s["type"] == "ad"]


def separation(track, gts, hop_s):
    N = len(track)
    mask = np.ones(N, dtype=bool)
    per_ad = []
    for s, e in gts:
        a = max(0, int(s / hop_s)); b = min(N, int(np.ceil(e / hop_s)))
        per_ad.append(float(track[a:b].mean()))
        mask[a:b] = False
    return per_ad, float(track[mask].mean())


def main():
    device = "mps" if torch.backends.mps.is_available() else (
        "cuda" if torch.cuda.is_available() else "cpu")
    print(f"device={device}  model={MODEL_ID}")
    proc = ClapProcessor.from_pretrained(MODEL_ID)
    model = ClapModel.from_pretrained(MODEL_ID).to(device).eval()

    with torch.no_grad():
        t_ad = proc(text=AD_PROMPTS, return_tensors="pt",
                    padding=True).to(device)
        t_pg = proc(text=PROGRAM_PROMPTS, return_tensors="pt",
                    padding=True).to(device)
        emb_ad = model.get_text_features(**t_ad)
        emb_pg = model.get_text_features(**t_pg)
        if hasattr(emb_ad, "pooler_output"):
            emb_ad = emb_ad.pooler_output
            emb_pg = emb_pg.pooler_output
        emb_ad = torch.nn.functional.normalize(emb_ad, dim=-1)
        emb_pg = torch.nn.functional.normalize(emb_pg, dim=-1)

    video_ids = sorted(p.stem for p in VIDEOS_DIR.glob("test_*.mp4"))
    print(f"{'video':10s} {'ad1':>6s} {'ad2':>6s} {'ad3':>6s} "
          f"{'nonad':>6s} {'gap':>6s} {'time':>6s}")

    for vid in video_ids:
        t0 = time.time()
        audio = load_audio(VIDEOS_DIR / f"{vid}.mp4")
        dur = len(audio) / SR
        N_track = int(np.ceil(dur / TRACK_HOP_S))

        # Build sliding windows.
        win_samp = int(WINDOW_S * SR)
        hop_samp = int(HOP_S * SR)
        starts = list(range(0, max(1, len(audio) - win_samp + 1), hop_samp))
        if starts[-1] + win_samp < len(audio):
            starts.append(max(0, len(audio) - win_samp))

        # Batch through CLAP.
        BATCH = 16
        scores = np.zeros(len(starts), dtype=np.float32)
        for i in range(0, len(starts), BATCH):
            batch_starts = starts[i:i + BATCH]
            clips = [audio[s:s + win_samp] for s in batch_starts]
            inputs = proc(audio=clips, sampling_rate=SR,
                          return_tensors="pt", padding=True).to(device)
            with torch.no_grad():
                emb = model.get_audio_features(**inputs)
                if hasattr(emb, "pooler_output"):
                    emb = emb.pooler_output
                emb = torch.nn.functional.normalize(emb, dim=-1)
                sim_ad = emb @ emb_ad.T       # (B, |AD|)
                sim_pg = emb @ emb_pg.T       # (B, |PG|)
                ad_mean = sim_ad.mean(dim=1)
                pg_mean = sim_pg.mean(dim=1)
                sc = (ad_mean - pg_mean).cpu().numpy()
            scores[i:i + len(batch_starts)] = sc

        # Scatter window-centered scores onto 1s-hop track.
        track = np.zeros(N_track, dtype=np.float32)
        counts = np.zeros(N_track, dtype=np.int32)
        for s, sc in zip(starts, scores):
            center = (s + win_samp / 2) / SR
            # Spread across the window's time span.
            a = max(0, int(s / SR / TRACK_HOP_S))
            b = min(N_track, int(np.ceil((s + win_samp) / SR / TRACK_HOP_S)))
            track[a:b] += sc
            counts[a:b] += 1
        track = track / np.maximum(counts, 1)

        gts = load_gt(vid)
        per_ad, nonad = separation(track, gts, TRACK_HOP_S)
        gap = float(np.mean(per_ad)) - nonad
        pa = "  ".join(f"{x:+.3f}" for x in per_ad)
        print(f"{vid:10s} {pa}  {nonad:+.3f}  {gap:+.3f}  "
              f"{time.time()-t0:.1f}s")

        # Save raw track for later integration.
        out_dir = Path(__file__).parent / "output"
        out_dir.mkdir(exist_ok=True)
        np.save(out_dir / f"clap_track_{vid}.npy", track)


if __name__ == "__main__":
    main()
