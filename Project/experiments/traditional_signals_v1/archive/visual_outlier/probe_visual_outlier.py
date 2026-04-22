"""Visual-style outlier detection using CLIP image embeddings.

Hypothesis: within one video, the program has a consistent visual style
(animation palette, live actors, set design). Inserted ads have different
styles. Measuring each frame's distance to the video's dominant-style
centroid should isolate ad segments — regardless of whether the show is
animation, drama, or talk.

Strategy:
    1. Sample 1 frame every SAMPLE_HOP_S seconds.
    2. CLIP ViT-B/32 image embedding per frame, L2-normalized.
    3. Estimate a *robust* program centroid via iterative trimmed mean
       (drop top 20% farthest frames, recompute, repeat).
    4. Score per frame = 1 - cos(frame, centroid). Higher => more ad-like.
"""
from __future__ import annotations
import json
import time
from pathlib import Path
import numpy as np
import cv2
import torch
from PIL import Image
from transformers import CLIPModel, CLIPProcessor

from .config import VIDEOS_DIR, GT_DIR

MODEL_ID = "openai/clip-vit-base-patch32"
SAMPLE_HOP_S = 2.0
TRIM_FRAC = 0.20
TRIM_ITERS = 3
TRACK_HOP_S = 1.0


def sample_frames(video: Path, hop_s: float):
    cap = cv2.VideoCapture(str(video))
    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    step = max(1, int(round(fps * hop_s)))
    frames, ts = [], []
    i = 0
    while True:
        ok, f = cap.read()
        if not ok: break
        if i % step == 0:
            frames.append(f)
            ts.append(i / fps)
        i += 1
    cap.release()
    return frames, np.array(ts, dtype=np.float32)


def embed_frames(frames, proc, model, device, batch=32):
    embs = []
    for i in range(0, len(frames), batch):
        pil = [Image.fromarray(cv2.cvtColor(f, cv2.COLOR_BGR2RGB))
               for f in frames[i:i + batch]]
        inputs = proc(images=pil, return_tensors="pt").to(device)
        with torch.no_grad():
            e = model.get_image_features(**inputs)
            if hasattr(e, "pooler_output"):
                e = e.pooler_output
            e = torch.nn.functional.normalize(e, dim=-1)
        embs.append(e.cpu().numpy())
    return np.concatenate(embs, axis=0)


def robust_centroid(emb, trim_frac=TRIM_FRAC, iters=TRIM_ITERS):
    centroid = emb.mean(axis=0)
    centroid /= np.linalg.norm(centroid) + 1e-9
    for _ in range(iters):
        sims = emb @ centroid
        keep_k = max(1, int(len(emb) * (1 - trim_frac)))
        keep_idx = np.argsort(-sims)[:keep_k]   # top similarity frames
        centroid = emb[keep_idx].mean(axis=0)
        centroid /= np.linalg.norm(centroid) + 1e-9
    return centroid


def load_gt(vid):
    data = json.loads((GT_DIR / f"{vid}.json").read_text())
    return [(s["final_video_start_seconds"], s["final_video_end_seconds"])
            for s in data["timeline_segments"] if s["type"] == "ad"]


def separation(track, gts, hop_s=TRACK_HOP_S):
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
    proc = CLIPProcessor.from_pretrained(MODEL_ID)
    model = CLIPModel.from_pretrained(MODEL_ID).to(device).eval()

    out_dir = Path(__file__).parent / "output"
    out_dir.mkdir(exist_ok=True)

    print(f"\n{'vid':10s} {'n_frames':>8s} {'elapsed':>7s} "
          f"{'ad1':>7s} {'ad2':>7s} {'ad3':>7s} {'nonad':>7s} {'gap':>7s}")

    for video in sorted(VIDEOS_DIR.glob("test_*.mp4")):
        vid = video.stem
        cache = out_dir / f"clip_img_emb_{vid}.npz"
        t0 = time.time()
        if cache.exists():
            data = np.load(cache)
            emb, ts = data["emb"], data["ts"]
        else:
            frames, ts = sample_frames(video, SAMPLE_HOP_S)
            emb = embed_frames(frames, proc, model, device)
            np.savez(cache, emb=emb, ts=ts)

        centroid = robust_centroid(emb)
        outlier = 1.0 - (emb @ centroid)              # per-sampled-frame score

        # Scatter onto 1s-hop track.
        if ts.size:
            duration = float(ts[-1] + SAMPLE_HOP_S)
        else:
            duration = 1.0
        N = int(np.ceil(duration / TRACK_HOP_S))
        track = np.zeros(N, dtype=np.float32)
        counts = np.zeros(N, dtype=np.int32)
        for t, s in zip(ts, outlier):
            a = max(0, int(t / TRACK_HOP_S))
            b = min(N, int(np.ceil((t + SAMPLE_HOP_S) / TRACK_HOP_S)))
            track[a:b] += s
            counts[a:b] += 1
        track = track / np.maximum(counts, 1)

        gts = load_gt(vid)
        per_ad, nonad = separation(track, gts)
        gap = float(np.mean(per_ad)) - nonad
        pa = "  ".join(f"{x:+.3f}" for x in per_ad)
        print(f"{vid:10s} {len(ts):>8d} {time.time()-t0:>6.1f}s "
              f"{pa}  {nonad:+.3f}  {gap:+.3f}")


if __name__ == "__main__":
    main()
