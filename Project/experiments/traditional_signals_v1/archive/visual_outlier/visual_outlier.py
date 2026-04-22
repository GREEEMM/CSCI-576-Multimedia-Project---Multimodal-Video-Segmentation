"""Visual-style outlier detection via CLIP image embeddings.

The program content within a single video has a consistent visual style
(palette, character design, set). Inserted ads deviate from that style.
This signal is content-agnostic: works equally on animation, drama, and
talk shows.

For each sampled frame:
    outlier = 1 - cos(frame_embedding, robust_program_centroid)

The centroid is estimated via iterative trimmed mean (drop top-20% farthest
frames, recompute, 3 iterations) so the ad frames themselves don't pull
the centroid toward themselves.
"""
from __future__ import annotations
import subprocess
from functools import lru_cache
from pathlib import Path
import numpy as np
import cv2
from PIL import Image
from .base import SignalTrack
from ._util import ffprobe_duration, make_bins

MODEL_ID = "openai/clip-vit-base-patch32"
SAMPLE_HOP_S = 2.0
TRIM_FRAC = 0.20
TRIM_ITERS = 3

_CACHE_DIR = Path(__file__).parent.parent / "output"


@lru_cache(maxsize=1)
def _load_model():
    import torch
    from transformers import CLIPModel, CLIPProcessor
    device = "mps" if torch.backends.mps.is_available() else (
        "cuda" if torch.cuda.is_available() else "cpu")
    proc = CLIPProcessor.from_pretrained(MODEL_ID)
    model = CLIPModel.from_pretrained(MODEL_ID).to(device).eval()
    return proc, model, device


def _sample_and_embed(video: Path) -> tuple[np.ndarray, np.ndarray]:
    import torch
    proc, model, device = _load_model()

    cap = cv2.VideoCapture(str(video))
    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    step = max(1, int(round(fps * SAMPLE_HOP_S)))
    frames, ts = [], []
    i = 0
    while True:
        ok, f = cap.read()
        if not ok: break
        if i % step == 0:
            frames.append(f); ts.append(i / fps)
        i += 1
    cap.release()
    ts = np.array(ts, dtype=np.float32)

    embs = []
    BATCH = 32
    for k in range(0, len(frames), BATCH):
        pil = [Image.fromarray(cv2.cvtColor(f, cv2.COLOR_BGR2RGB))
               for f in frames[k:k + BATCH]]
        inputs = proc(images=pil, return_tensors="pt").to(device)
        with torch.no_grad():
            e = model.get_image_features(**inputs)
            if hasattr(e, "pooler_output"):
                e = e.pooler_output
            e = torch.nn.functional.normalize(e, dim=-1)
        embs.append(e.cpu().numpy())
    emb = np.concatenate(embs, axis=0) if embs else np.zeros((0, 512))
    return emb, ts


def _robust_centroid(emb: np.ndarray) -> np.ndarray:
    c = emb.mean(axis=0)
    c = c / (np.linalg.norm(c) + 1e-9)
    for _ in range(TRIM_ITERS):
        sims = emb @ c
        keep_k = max(1, int(len(emb) * (1 - TRIM_FRAC)))
        keep = np.argsort(-sims)[:keep_k]
        c = emb[keep].mean(axis=0)
        c = c / (np.linalg.norm(c) + 1e-9)
    return c


def extract(video_path: Path, cfg) -> SignalTrack:
    duration = ffprobe_duration(video_path)
    N = make_bins(duration, cfg.hop_seconds)
    vid = video_path.stem

    cache = _CACHE_DIR / f"clip_img_emb_{vid}.npz"
    if cache.exists():
        data = np.load(cache)
        emb, ts = data["emb"], data["ts"]
    else:
        emb, ts = _sample_and_embed(video_path)
        _CACHE_DIR.mkdir(exist_ok=True)
        np.savez(cache, emb=emb, ts=ts)

    if len(emb) == 0:
        return SignalTrack(name="visual_outlier", hop_seconds=cfg.hop_seconds,
                           confidence=np.zeros(N, dtype=np.float32),
                           events=[], meta={"num_frames": 0})

    centroid = _robust_centroid(emb)
    outlier = 1.0 - (emb @ centroid)

    # Scatter onto cfg.hop_seconds bins (each sample covers [t, t+SAMPLE_HOP_S]).
    track = np.zeros(N, dtype=np.float32)
    counts = np.zeros(N, dtype=np.int32)
    for t, s in zip(ts, outlier):
        a = max(0, int(t / cfg.hop_seconds))
        b = min(N, int(np.ceil((t + SAMPLE_HOP_S) / cfg.hop_seconds)))
        track[a:b] += s
        counts[a:b] += 1
    track = track / np.maximum(counts, 1)

    # Smooth over ~10s to kill isolated spikes from individual
    # outlier frames (scene changes, special shots). Real ad segments
    # are ≥5s so smoothing preserves them.
    w = max(1, int(round(10.0 / cfg.hop_seconds)))
    if w > 1:
        kernel = np.ones(w, dtype=np.float32) / w
        track = np.convolve(track, kernel, mode="same")

    # Anchor at p60 so mild-outlier ads (test_001 ad1) aren't zeroed,
    # and p97 as the saturation point.
    p60 = float(np.percentile(track, 60))
    p97 = float(np.percentile(track, 97))
    denom = max(p97 - p60, 1e-6)
    conf = np.clip((track - p60) / denom, 0.0, 1.0).astype(np.float32)

    return SignalTrack(
        name="visual_outlier", hop_seconds=cfg.hop_seconds,
        confidence=conf, events=[],
        meta={"num_frames": int(len(emb)),
              "raw_min": float(track.min()),
              "raw_max": float(track.max()),
              "raw_p60": p60, "raw_p97": p97},
    )
