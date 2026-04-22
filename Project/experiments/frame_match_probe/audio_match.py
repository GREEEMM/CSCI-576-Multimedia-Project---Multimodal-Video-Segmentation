"""Pure audio-level self-match ad detector.

Same principle as `frame_match.py` but on audio features instead of pixels.

Hypothesis: splicing is frame-exact in the audio stream too (ffmpeg
`concat -c copy` preserves audio packets), so the program audio frame just
before t_start and just after t_end were originally adjacent in the source
— near-identical spectra. Inside-the-ad audio is a completely different
soundscape (ad music/voiceover), so there's an audio "step" pattern at
every true splice.

Pipeline:
  1. Extract mono 22.05 kHz audio with ffmpeg.
  2. Compute log-mel spectrogram, average into per-window embeddings
     at AUDIO_STEP seconds (e.g., 0.5 s). Each embedding ≈ 128-d.
     Also L2-normalize so dot product = cosine.
  3. Pairwise cosine similarity S (NxN).
  4. For each pair (i, j) with gap in [MIN_DUR, MAX_DUR] and
     S[i,j] >= sim_min, compute:
        inside_sim = mean(S[i,inner]) + mean(S[inner,j])  halves
        contrast   = S[i,j] - inside_mean
  5. Sweep (sim_min, contrast_min) thresholds. Greedy NMS.

All outputs in output/audio_match/. Self-contained.
"""
from __future__ import annotations

import json
import subprocess
import time
from dataclasses import dataclass
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
REPO_ROOT = HERE.parents[2]
MATERIAL = REPO_ROOT / "Project Material"
VIDEOS_DIR = MATERIAL / "videos_with_ads"
GT_DIR = MATERIAL / "video_info"
OUT_DIR = HERE / "output" / "audio_match"
OUT_DIR.mkdir(parents=True, exist_ok=True)

# --- audio feature config ---
SR = 22050                       # audio sample rate
N_MELS = 64                      # mel bands
AUDIO_STEP = 0.5                 # seconds per pooled window
N_FFT = 1024
HOP_LENGTH = 512                 # librosa STFT hop (~23 ms at 22050 Hz)

# --- detection ---
MIN_DUR = 5.0
MAX_DUR = 300.0
IOU_DEDUP = 0.3
MATCH_IOU = 0.3


# =====================================================================
# Audio extraction + feature pooling
# =====================================================================

def _extract_wav(video: Path, out_wav: Path):
    subprocess.run(
        ["ffmpeg", "-y", "-v", "error", "-i", str(video),
         "-vn", "-ac", "1", "-ar", str(SR), str(out_wav)],
        check=True,
    )


def sample_audio_emb(video: Path, step_s: float = AUDIO_STEP
                     ) -> tuple[np.ndarray, np.ndarray]:
    """Return (emb [N, N_MELS] L2-normalized, ts [N] seconds)."""
    cache = OUT_DIR / f"aemb_{video.stem}_step{step_s:.2f}_mels{N_MELS}.npz"
    if cache.exists():
        d = np.load(cache)
        return d["emb"], d["ts"]

    import librosa
    tmp_wav = OUT_DIR / f"_tmp_{video.stem}.wav"
    _extract_wav(video, tmp_wav)
    try:
        y, sr = librosa.load(str(tmp_wav), sr=SR, mono=True)
    finally:
        tmp_wav.unlink(missing_ok=True)

    # Log-mel spectrogram at HOP_LENGTH (~23 ms)
    t0 = time.time()
    mel = librosa.feature.melspectrogram(
        y=y, sr=sr, n_fft=N_FFT, hop_length=HOP_LENGTH, n_mels=N_MELS)
    logmel = np.log1p(mel)                     # (N_MELS, T_frames)

    # Pool every `step_s` seconds into one embedding (mean log-mel).
    frames_per_window = max(1, int(round(step_s * sr / HOP_LENGTH)))
    n_windows = logmel.shape[1] // frames_per_window
    logmel = logmel[:, : n_windows * frames_per_window]
    emb = logmel.reshape(N_MELS, n_windows, frames_per_window).mean(axis=2).T
    emb = emb.astype(np.float32)

    # L2-normalize so dot = cosine.
    norms = np.linalg.norm(emb, axis=1, keepdims=True)
    emb = emb / np.clip(norms, 1e-8, None)

    ts = (np.arange(n_windows) * frames_per_window * HOP_LENGTH / sr).astype(np.float32)
    print(f"    audio emb: {n_windows} windows in {time.time()-t0:.1f}s  -> {cache.name}")
    np.savez(cache, emb=emb, ts=ts)
    return emb, ts


# =====================================================================
# Candidate enumeration (audio version; same shape as frame_match)
# =====================================================================

@dataclass
class Candidate:
    i: int
    j: int
    t_start: float
    t_end: float
    sim: float            # S[i, j]
    inside_sim: float     # mean of S[i, inner] and S[inner, j]
    contrast: float       # sim - inside_sim

    @property
    def dur(self) -> float:
        return self.t_end - self.t_start


def _iou(a, b):
    inter = max(0.0, min(a[1], b[1]) - max(a[0], b[0]))
    union = max(a[1], b[1]) - min(a[0], b[0])
    return inter / union if union > 0 else 0.0


def detect(emb: np.ndarray, ts: np.ndarray,
           sim_min: float, top_k: int = 5) -> list[Candidate]:
    """For each start index i, keep top_k best (highest sim) partners j
    with sim ≥ sim_min and gap in [MIN_DUR, MAX_DUR]."""
    N = emb.shape[0]
    S = emb @ emb.T
    gap = ts[None, :] - ts[:, None]
    valid = (gap >= MIN_DUR) & (gap <= MAX_DUR) & (S >= sim_min)
    # Mask invalid to -inf
    S_masked = np.where(valid, S, -np.inf)

    cands = []
    for i in range(N):
        row = S_masked[i]
        if not np.isfinite(row.max()):
            continue
        K = min(top_k, N - 1)
        # argpartition for largest-K
        part = np.argpartition(-row, K)[:K]
        for j in part:
            if not np.isfinite(row[j]) or j <= i + 1:
                continue
            inner = slice(i + 1, j)
            if inner.stop <= inner.start:
                continue
            s_inner_i = float(S[i, inner].mean())
            s_inner_j = float(S[inner, j].mean())
            inside = 0.5 * (s_inner_i + s_inner_j)
            cands.append(Candidate(
                i=int(i), j=int(j),
                t_start=float(ts[i]), t_end=float(ts[j]),
                sim=float(S[i, j]),
                inside_sim=inside,
                contrast=float(S[i, j]) - inside,
            ))
    return cands


def dedup(cands, iou_thresh: float = IOU_DEDUP):
    kept = []
    for c in sorted(cands, key=lambda x: (-x.contrast, -x.sim)):
        if all(_iou((c.t_start, c.t_end), (k.t_start, k.t_end)) <= iou_thresh
               for k in kept):
            kept.append(c)
    kept.sort(key=lambda x: x.t_start)
    return kept


def apply_filters(cands, sim_min: float, contrast_min: float):
    return [c for c in cands
            if c.sim >= sim_min and c.contrast >= contrast_min]


# =====================================================================
# Evaluation
# =====================================================================

def load_gt(video_id: str):
    d = json.loads((GT_DIR / f"{video_id}.json").read_text())
    return [(a["final_video_ad_start_seconds"], a["final_video_ad_end_seconds"])
            for a in d["inserted_ads"]]


def evaluate(preds, gt):
    matched = set()
    tp, fp = [], []
    for p in preds:
        best_gi, best_iou = -1, 0.0
        for gi, g in enumerate(gt):
            if gi in matched:
                continue
            i_ = _iou((p.t_start, p.t_end), g)
            if i_ > best_iou:
                best_iou, best_gi = i_, gi
        if best_gi >= 0 and best_iou >= MATCH_IOU:
            matched.add(best_gi)
            tp.append(p)
        else:
            fp.append(p)
    fn = [g for gi, g in enumerate(gt) if gi not in matched]
    return tp, fp, fn


def prf(tp, fp, fn):
    p = tp / (tp + fp) if (tp + fp) else 0.0
    r = tp / (tp + fn) if (tp + fn) else 0.0
    f1 = 2 * p * r / (p + r) if (p + r) else 0.0
    return p, r, f1


# =====================================================================
# Main
# =====================================================================

def main():
    videos = sorted(p.stem for p in VIDEOS_DIR.glob("test_*.mp4"))
    per_v = {}
    for v in videos:
        print(f"  {v}: extracting audio features ...", flush=True)
        emb, ts = sample_audio_emb(VIDEOS_DIR / f"{v}.mp4")
        per_v[v] = (emb, ts)
        print(f"    {len(ts)} audio windows.")

    # Loose candidate pool (low sim_min) for later filtering.
    LOOSE_SIM = 0.80
    print(f"  Generating candidate pool at sim_min={LOOSE_SIM} ...", flush=True)
    pool = {}
    for v in videos:
        emb, ts = per_v[v]
        cands = detect(emb, ts, sim_min=LOOSE_SIM, top_k=5)
        pool[v] = cands
        print(f"    {v}: {len(cands)} raw candidates", flush=True)

    # Characterize TP vs FP at the loose pool.
    tp_sim, fp_sim, tp_con, fp_con = [], [], [], []
    for v in videos:
        kept = dedup(pool[v])
        tp, fp, fn = evaluate(kept, load_gt(v))
        tp_ids = {id(x) for x in tp}
        for c in kept:
            (tp_sim if id(c) in tp_ids else fp_sim).append(c.sim)
            (tp_con if id(c) in tp_ids else fp_con).append(c.contrast)

    def qstr(xs):
        if not xs: return "n=0"
        a = np.array(xs)
        return (f"n={len(xs)} min={a.min():.3f} 5%={np.quantile(a,0.05):.3f} "
                f"med={np.quantile(a,0.5):.3f} 95%={np.quantile(a,0.95):.3f} "
                f"max={a.max():.3f}")

    pool_stats = [
        f"pool sim_min={LOOSE_SIM} top_k=5",
        f"TP sim:      {qstr(tp_sim)}",
        f"FP sim:      {qstr(fp_sim)}",
        f"TP contrast: {qstr(tp_con)}",
        f"FP contrast: {qstr(fp_con)}",
    ]
    print("  Pool distribution:")
    for line in pool_stats:
        print("   ", line)

    # 2D sweep
    sweep_rows = ["| sim_min | contrast_min | kept | TP | FP | FN | P | R | F1 |",
                  "|---|---|---|---|---|---|---|---|---|"]
    best_f1 = (0.0, None)
    r1_best = (999, None)
    detail_for_best = None
    for sm in (0.80, 0.85, 0.90, 0.93, 0.96):
        for cm in (0.0, 0.02, 0.05, 0.10, 0.15, 0.20):
            agg_tp = agg_fp = agg_fn = 0
            agg_kept = 0
            per_vd = []
            for v in videos:
                filt = apply_filters(pool[v], sm, cm)
                kept = dedup(filt)
                agg_kept += len(kept)
                tp, fp, fn = evaluate(kept, load_gt(v))
                agg_tp += len(tp); agg_fp += len(fp); agg_fn += len(fn)
                per_vd.append((v, kept, tp, fp, fn))
            p, r, f1 = prf(agg_tp, agg_fp, agg_fn)
            sweep_rows.append(f"| {sm} | {cm} | {agg_kept} | {agg_tp} | "
                              f"{agg_fp} | {agg_fn} | {p:.2f} | {r:.2f} | {f1:.2f} |")
            if f1 > best_f1[0]:
                best_f1 = (f1, (sm, cm, agg_tp, agg_fp, agg_fn, p, r, f1))
                detail_for_best = per_vd
            if agg_fn == 0 and agg_fp < r1_best[0]:
                r1_best = (agg_fp, (sm, cm, agg_tp, agg_fp, agg_fn, p, r, f1))

    lines = [f"# Pure audio-level self-match detector\n\n",
             f"step_s={AUDIO_STEP}s  n_mels={N_MELS}  "
             f"dur∈[{MIN_DUR},{MAX_DUR}]s  match_iou={MATCH_IOU}\n\n",
             "## Pool distribution\n", "```",
             *pool_stats, "```\n",
             "## Threshold sweep on (sim_min, contrast_min)\n"]
    lines.extend(sweep_rows)
    if best_f1[1]:
        sm, cm, tp, fp, fn, p, r, f1 = best_f1[1]
        lines.append(f"\n**Best F1**: sim_min={sm} contrast_min={cm}  "
                     f"TP={tp} FP={fp} FN={fn}  P={p:.2f} R={r:.2f} F1={f1:.2f}")
    if r1_best[1]:
        sm, cm, tp, fp, fn, p, r, f1 = r1_best[1]
        lines.append(f"\n**Best at R=1.0**: sim_min={sm} contrast_min={cm}  "
                     f"TP={tp} FP={fp} FN={fn}  P={p:.2f} R={r:.2f} F1={f1:.2f}")

    if detail_for_best:
        lines.append(f"\n\n## Per-video at best F1\n")
        lines.append("| video | #GT | kept | TP | FP | FN | P | R | F1 |")
        lines.append("|---|---|---|---|---|---|---|---|---|")
        for v, kept, tp, fp, fn in detail_for_best:
            p, r, f1 = prf(len(tp), len(fp), len(fn))
            lines.append(f"| {v} | {len(tp)+len(fn)} | {len(kept)} | {len(tp)} | "
                         f"{len(fp)} | {len(fn)} | {p:.2f} | {r:.2f} | {f1:.2f} |")

    md = "\n".join(lines) + "\n"
    (OUT_DIR / "summary.md").write_text(md)
    print("\n" + md[:4000])
    print(f"\nSaved to {OUT_DIR / 'summary.md'}")


if __name__ == "__main__":
    main()
