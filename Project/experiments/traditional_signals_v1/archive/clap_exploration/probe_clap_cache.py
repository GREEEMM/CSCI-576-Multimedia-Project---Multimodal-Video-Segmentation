"""Cache CLAP audio embeddings for each test video.
Produces output/clap_emb_<id>.npz with:
    emb: (num_windows, D) L2-normalized audio embeddings
    starts_s: (num_windows,) window start times in seconds
    window_s, hop_s: scalars

Run this once; then prompt experiments use these cached embeddings.
"""
from __future__ import annotations
import subprocess
import time
from pathlib import Path
import numpy as np
import torch
from transformers import ClapModel, ClapProcessor

from .config import VIDEOS_DIR

MODEL_ID = "laion/larger_clap_general"
SR = 48000
WINDOW_S = 10.0
HOP_S = 2.0


def load_audio(video: Path, sr: int = SR) -> np.ndarray:
    raw = subprocess.check_output([
        "ffmpeg", "-v", "error", "-i", str(video),
        "-ac", "1", "-ar", str(sr), "-f", "s16le", "-"
    ])
    return np.frombuffer(raw, dtype=np.int16).astype(np.float32) / 32768.0


def main():
    device = "mps" if torch.backends.mps.is_available() else (
        "cuda" if torch.cuda.is_available() else "cpu")
    print(f"device={device}  model={MODEL_ID}")
    proc = ClapProcessor.from_pretrained(MODEL_ID)
    model = ClapModel.from_pretrained(MODEL_ID).to(device).eval()

    out_dir = Path(__file__).parent / "output"
    out_dir.mkdir(exist_ok=True)

    for video in sorted(VIDEOS_DIR.glob("test_*.mp4")):
        vid = video.stem
        cache = out_dir / f"clap_emb_{vid}.npz"
        if cache.exists():
            print(f"  [{vid}] cached, skip")
            continue
        t0 = time.time()
        audio = load_audio(video)
        win_samp = int(WINDOW_S * SR)
        hop_samp = int(HOP_S * SR)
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
        np.savez(cache, emb=emb, starts_s=starts_s,
                 window_s=np.float32(WINDOW_S), hop_s=np.float32(HOP_S))
        print(f"  [{vid}] {emb.shape} saved in {time.time()-t0:.1f}s")


if __name__ == "__main__":
    main()
