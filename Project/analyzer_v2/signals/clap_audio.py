"""Zero-shot CLAP audio-text similarity.

Uses the v1_acoustic prompt set + max aggregation found via probe_clap_prompts:
    score(window) = max(cos(audio, ad_prompts)) - max(cos(audio, neg_prompts))

Loads cached audio embeddings from output/clap_emb_<id>.npz if present,
otherwise computes + caches them. Text embeddings are also cached so we
don't reload CLAP on every call within a run.
"""
from __future__ import annotations
import subprocess
from functools import lru_cache
from pathlib import Path
import numpy as np
from .base import SignalTrack
from ._util import ffprobe_duration, make_bins, minmax_norm
from ..config import CLAP_EMB_CACHE_DIR as _OUT

MODEL_ID = "laion/larger_clap_general"
SR = 48000
WINDOW_S = 10.0
WIN_HOP_S = 2.0

AD_PROMPTS = [
    "energetic voice-over announcer with upbeat background music",
    "fast-paced promotional narration with music and sound effects",
    "a catchy jingle with a brand name being repeated",
    "a loud enthusiastic narrator promoting a product with music",
    "an urgent sales pitch with upbeat music and a phone number",
    "a thirty-second ad spot with music bed and announcer voice",
]
NEG_PROMPTS = [
    "natural dialogue between people without overt music",
    "documentary narration with ambient sound",
    "quiet conversation with occasional ambient noise",
    "news broadcast with anchor speaking clearly",
    "movie scene with atmospheric background sound",
    "television drama dialogue with subtle soundtrack",
]

_CACHE_DIR = _OUT


@lru_cache(maxsize=1)
def _load_model():
    import torch
    from transformers import ClapModel, ClapProcessor
    device = "mps" if torch.backends.mps.is_available() else (
        "cuda" if torch.cuda.is_available() else "cpu")
    proc = ClapProcessor.from_pretrained(MODEL_ID)
    model = ClapModel.from_pretrained(MODEL_ID).to(device).eval()
    return proc, model, device


@lru_cache(maxsize=1)
def _prompt_embeddings():
    import torch
    proc, model, device = _load_model()

    def embed(texts):
        t = proc(text=texts, return_tensors="pt", padding=True).to(device)
        with torch.no_grad():
            e = model.get_text_features(**t)
            if hasattr(e, "pooler_output"):
                e = e.pooler_output
            e = torch.nn.functional.normalize(e, dim=-1)
        return e.cpu().numpy()

    return embed(AD_PROMPTS), embed(NEG_PROMPTS)


def _compute_audio_embeddings(video: Path) -> tuple[np.ndarray, np.ndarray]:
    import torch
    proc, model, device = _load_model()

    raw = subprocess.check_output([
        "ffmpeg", "-v", "error", "-i", str(video),
        "-ac", "1", "-ar", str(SR), "-f", "s16le", "-"
    ])
    audio = np.frombuffer(raw, dtype=np.int16).astype(np.float32) / 32768.0

    win_samp = int(WINDOW_S * SR)
    hop_samp = int(WIN_HOP_S * SR)
    starts = list(range(0, max(1, len(audio) - win_samp + 1), hop_samp))
    if starts and starts[-1] + win_samp < len(audio):
        starts.append(max(0, len(audio) - win_samp))

    BATCH = 16
    embs = []
    for i in range(0, len(starts), BATCH):
        batch_starts = starts[i:i + BATCH]
        clips = [audio[s:s + win_samp] for s in batch_starts]
        inputs = proc(audio=clips, sampling_rate=SR,
                      return_tensors="pt", padding=True).to(device)
        with torch.no_grad():
            e = model.get_audio_features(**inputs)
            if hasattr(e, "pooler_output"):
                e = e.pooler_output
            e = torch.nn.functional.normalize(e, dim=-1)
        embs.append(e.cpu().numpy())
    emb = np.concatenate(embs, axis=0)
    starts_s = np.array([s / SR for s in starts], dtype=np.float32)
    return emb, starts_s


def extract(video_path: Path, cfg) -> SignalTrack:
    duration = ffprobe_duration(video_path)
    N = make_bins(duration, cfg.hop_seconds)
    vid = video_path.stem

    # Load or compute audio embeddings.
    cache = _CACHE_DIR / f"clap_emb_{vid}.npz"
    if cache.exists():
        data = np.load(cache)
        emb, starts_s = data["emb"], data["starts_s"]
    else:
        emb, starts_s = _compute_audio_embeddings(video_path)
        _CACHE_DIR.mkdir(exist_ok=True)
        np.savez(cache, emb=emb, starts_s=starts_s,
                 window_s=np.float32(WINDOW_S), hop_s=np.float32(WIN_HOP_S))

    pa_emb, pn_emb = _prompt_embeddings()
    sim_ad = emb @ pa_emb.T       # (W, Na)
    sim_pg = emb @ pn_emb.T       # (W, Nn)
    window_scores = sim_ad.max(axis=1) - sim_pg.max(axis=1)   # (W,)

    # Scatter window scores onto cfg.hop_seconds bins.
    track = np.zeros(N, dtype=np.float32)
    counts = np.zeros(N, dtype=np.int32)
    for s, sc in zip(starts_s, window_scores):
        a = max(0, int(s / cfg.hop_seconds))
        b = min(N, int(np.ceil((s + WINDOW_S) / cfg.hop_seconds)))
        track[a:b] += sc
        counts[a:b] += 1
    track = track / np.maximum(counts, 1)

    # Normalize to [0,1]: anchor zero at the per-video median so non-ad
    # baseline maps to 0; top-tail (ad-like windows) maps to 1. This avoids
    # pushing confident non-ad baselines into fusion when the whole video
    # has high CLAP scores (e.g. variety shows with continuous music).
    p50 = float(np.median(track))
    p95 = float(np.percentile(track, 95))
    denom = max(p95 - p50, 1e-6)
    conf = np.clip((track - p50) / denom, 0.0, 1.0).astype(np.float32)

    return SignalTrack(
        name="clap_audio", hop_seconds=cfg.hop_seconds,
        confidence=conf, events=[],
        meta={"num_windows": int(emb.shape[0]),
              "raw_min": float(track.min()),
              "raw_max": float(track.max()),
              "raw_median": float(np.median(track))},
    )
