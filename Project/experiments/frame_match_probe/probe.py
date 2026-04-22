"""Boundary-match probe.

Hypothesis: ads are spliced into program content, so the program frame
*just before* an ad start and the program frame *just after* an ad end
were originally adjacent frames in the source video. They should be
near-identical.

This script measures that on every GT ad across all 9 test videos, using
three similarity metrics (dHash Hamming distance, grayscale MSE, cosine)
and compares against two negative controls:

  neg1: two frames from the same program content, separated by the ad's
        duration (a "program bridges a gap of same size" control).
  neg2: the pre-ad frame vs the middle of the ad (should be very different).

Outputs:
  output/results.json        raw per-ad measurements
  output/summary.md          human-readable table + statistics
  output/hist_dhash.png      distribution of dHash distances (pos vs neg)
  output/hist_mse.png        distribution of MSE
"""
from __future__ import annotations

import json
import subprocess
from dataclasses import dataclass, asdict
from pathlib import Path
from typing import Optional

import numpy as np
from PIL import Image
import io

HERE = Path(__file__).resolve().parent
REPO_ROOT = HERE.parents[2]
MATERIAL = REPO_ROOT / "Project Material"
VIDEOS_DIR = MATERIAL / "videos_with_ads"
GT_DIR = MATERIAL / "video_info"
OUT_DIR = HERE / "output"
OUT_DIR.mkdir(exist_ok=True)

# Offsets (seconds) to sample *away* from the ad boundary on each side.
# Small = strict (adjacent-frame claim); larger = scene-level claim.
DELTAS = [0.04, 0.2, 0.5, 1.0]  # ~1/25 fps, 200ms, 500ms, 1s
SCAN_WIDTH = 3.0   # ±seconds around GT boundary to scan for true match
SCAN_STEP = 0.2    # granularity of scan (s); 3s/0.2s = 31 pts per side
HASH_SIZE = 16  # dHash grid => (HASH_SIZE * (HASH_SIZE+1)) bits? we'll use HASH_SIZE+1 cols
# We use a simple dHash: resize to (HASH_SIZE, HASH_SIZE+1) grayscale, compare
# adjacent columns. That gives HASH_SIZE * HASH_SIZE bits.
MSE_SIZE = 64  # downscale for MSE


def ffprobe_fps(video: Path) -> float:
    out = subprocess.run(
        [
            "ffprobe", "-v", "error", "-select_streams", "v:0",
            "-show_entries", "stream=r_frame_rate",
            "-of", "default=noprint_wrappers=1:nokey=1",
            str(video),
        ],
        capture_output=True, text=True, check=True,
    ).stdout.strip()
    num, den = out.split("/")
    return float(num) / float(den)


def extract_frame(video: Path, t: float) -> Optional[np.ndarray]:
    """Return RGB ndarray (H, W, 3) of the frame at timestamp t, or None.

    Uses a two-step seek: fast seek to (t - 2s) before -i, then accurate
    seek of the remaining 2s after -i. This is frame-accurate but ~5x
    faster than pure post-input seek on long videos.
    """
    t = max(0.0, t)
    pre = max(0.0, t - 2.0)
    fine = t - pre
    proc = subprocess.run(
        [
            "ffmpeg", "-v", "error",
            "-ss", f"{pre:.3f}",
            "-i", str(video),
            "-ss", f"{fine:.3f}",
            "-vframes", "1",
            "-f", "image2pipe",
            "-vcodec", "png",
            "-",
        ],
        capture_output=True,
    )
    if proc.returncode != 0 or not proc.stdout:
        return None
    try:
        img = Image.open(io.BytesIO(proc.stdout)).convert("RGB")
        return np.array(img)
    except Exception:
        return None


def dhash_bits(img: np.ndarray) -> np.ndarray:
    """dHash: resize to HxW+1 grayscale, compare neighbors. Returns bool array."""
    pil = Image.fromarray(img).convert("L").resize(
        (HASH_SIZE + 1, HASH_SIZE), Image.BILINEAR
    )
    a = np.asarray(pil, dtype=np.int16)
    return (a[:, 1:] > a[:, :-1]).flatten()


def hamming(a: np.ndarray, b: np.ndarray) -> int:
    return int(np.count_nonzero(a != b))


def mse_small(img1: np.ndarray, img2: np.ndarray) -> float:
    a = np.asarray(Image.fromarray(img1).convert("L").resize((MSE_SIZE, MSE_SIZE), Image.BILINEAR), dtype=np.float32)
    b = np.asarray(Image.fromarray(img2).convert("L").resize((MSE_SIZE, MSE_SIZE), Image.BILINEAR), dtype=np.float32)
    return float(((a - b) ** 2).mean())


def cosine(img1: np.ndarray, img2: np.ndarray) -> float:
    a = np.asarray(Image.fromarray(img1).convert("L").resize((MSE_SIZE, MSE_SIZE), Image.BILINEAR), dtype=np.float32).flatten()
    b = np.asarray(Image.fromarray(img2).convert("L").resize((MSE_SIZE, MSE_SIZE), Image.BILINEAR), dtype=np.float32).flatten()
    na = np.linalg.norm(a); nb = np.linalg.norm(b)
    if na == 0 or nb == 0:
        return 0.0
    return float(np.dot(a, b) / (na * nb))


def compare(img1: np.ndarray, img2: np.ndarray) -> dict:
    return {
        "dhash": hamming(dhash_bits(img1), dhash_bits(img2)),
        "mse": mse_small(img1, img2),
        "cos": cosine(img1, img2),
    }


@dataclass
class PairResult:
    video: str
    kind: str         # "pos" | "neg_program_bridge" | "neg_pre_vs_mid"
    ad_index: Optional[int]
    delta: Optional[float]
    t1: float
    t2: float
    dhash: Optional[int]
    mse: Optional[float]
    cos: Optional[float]


def load_gt(video_id: str) -> dict:
    with (GT_DIR / f"{video_id}.json").open() as f:
        return json.load(f)


def program_segments(gt: dict) -> list[tuple[float, float]]:
    segs = []
    for s in gt["timeline_segments"]:
        if s["type"] == "video_content":
            segs.append((s["final_video_start_seconds"], s["final_video_end_seconds"]))
    return segs


def run_video(video_id: str) -> list[PairResult]:
    video = VIDEOS_DIR / f"{video_id}.mp4"
    gt = load_gt(video_id)
    results: list[PairResult] = []
    rng = np.random.default_rng(hash(video_id) & 0xFFFF)

    # Positive pairs: for each GT ad, sample (start-δ, end+δ)
    for ad in gt["inserted_ads"]:
        s = ad["final_video_ad_start_seconds"]
        e = ad["final_video_ad_end_seconds"]
        for delta in DELTAS:
            f1 = extract_frame(video, s - delta)
            f2 = extract_frame(video, e + delta)
            if f1 is None or f2 is None:
                continue
            m = compare(f1, f2)
            results.append(PairResult(video_id, "pos", ad["ad_index"], delta,
                                      s - delta, e + delta, m["dhash"], m["mse"], m["cos"]))

        # Scan mode: allow GT boundaries to drift by ±SCAN_WIDTH seconds
        # in SCAN_STEP steps. Extract each candidate frame once, then do a
        # cross product on cached frames. Reports best (pre, post) by cos
        # AND the implied drift (true boundary - GT boundary).
        pre_ts = [s + d for d in np.arange(-SCAN_WIDTH, SCAN_WIDTH + 1e-9, SCAN_STEP) if s + d >= 0]
        post_ts = [e + d for d in np.arange(-SCAN_WIDTH, SCAN_WIDTH + 1e-9, SCAN_STEP)]
        pre_frames = [(t, extract_frame(video, t)) for t in pre_ts]
        post_frames = [(t, extract_frame(video, t)) for t in post_ts]
        pre_frames = [(t, f) for t, f in pre_frames if f is not None]
        post_frames = [(t, f) for t, f in post_frames if f is not None]

        best = None
        for t1, f1 in pre_frames:
            for t2, f2 in post_frames:
                if t2 <= t1 + 2:
                    continue
                c = cosine(f1, f2)
                if best is None or c > best[0]:
                    best = (c, t1, t2, f1, f2)
        if best is not None:
            c, t1, t2, f1, f2 = best
            m = compare(f1, f2)
            results.append(PairResult(video_id, "pos_scan", ad["ad_index"],
                                      float(round(t1 - s, 2)),  # stash pre-drift in delta
                                      t1, t2, m["dhash"], m["mse"], m["cos"]))

        # Neg control 2: pre-ad frame vs middle of ad
        mid = (s + e) / 2
        f1 = extract_frame(video, s - 0.04)
        f2 = extract_frame(video, mid)
        if f1 is not None and f2 is not None:
            m = compare(f1, f2)
            results.append(PairResult(video_id, "neg_pre_vs_mid", ad["ad_index"], None,
                                      s - 0.04, mid, m["dhash"], m["mse"], m["cos"]))

    # Neg control 1: two program frames separated by median ad duration.
    # For each program segment long enough, sample up to 4 pairs.
    ad_durs = [a["ad_duration_seconds"] for a in gt["inserted_ads"]]
    gap = float(np.median(ad_durs)) if ad_durs else 30.0
    for (ps, pe) in program_segments(gt):
        if (pe - ps) <= gap + 2:
            continue
        n_pairs = min(4, int((pe - ps) // (gap + 2)))
        for _ in range(n_pairs):
            t1 = rng.uniform(ps + 1, pe - gap - 1)
            t2 = t1 + gap
            f1 = extract_frame(video, t1)
            f2 = extract_frame(video, t2)
            if f1 is None or f2 is None:
                continue
            m = compare(f1, f2)
            results.append(PairResult(video_id, "neg_program_bridge", None, None,
                                      t1, t2, m["dhash"], m["mse"], m["cos"]))

    return results


def summarize(all_results: list[PairResult]) -> str:
    import statistics as st
    lines = ["# Boundary-match probe results\n"]

    # Per-video, per-kind, per-delta aggregates
    by = {}
    for r in all_results:
        key = (r.video, r.kind, r.delta if r.kind == "pos" else None)
        by.setdefault(key, []).append(r)

    # Overall separation: positive δ=0.04 vs neg_program_bridge
    pos_small = [r for r in all_results if r.kind == "pos" and r.delta == DELTAS[0]]
    neg_bridge = [r for r in all_results if r.kind == "neg_program_bridge"]
    neg_mid = [r for r in all_results if r.kind == "neg_pre_vs_mid"]

    def stats(xs, field):
        vals = [getattr(r, field) for r in xs if getattr(r, field) is not None]
        if not vals:
            return "n=0"
        return (f"n={len(vals)} "
                f"mean={st.mean(vals):.3f} "
                f"median={st.median(vals):.3f} "
                f"min={min(vals):.3f} max={max(vals):.3f}")

    lines.append("## Overall (all 9 videos)\n")
    lines.append(f"Pairs:  pos(δ={DELTAS[0]}s) → frame just before ad vs just after ad")
    lines.append(f"        neg_program_bridge → two program frames {int(np.median([p.t2-p.t1 for p in neg_bridge])) if neg_bridge else '?'}s apart")
    lines.append(f"        neg_pre_vs_mid    → pre-ad frame vs middle-of-ad frame\n")

    lines.append("| metric | pos(δ=0.04s) | neg_program_bridge | neg_pre_vs_mid |")
    lines.append("|---|---|---|---|")
    for f in ("dhash", "mse", "cos"):
        lines.append(f"| {f} | {stats(pos_small, f)} | {stats(neg_bridge, f)} | {stats(neg_mid, f)} |")

    # Per-video pos breakdown across deltas
    lines.append("\n## Positive pairs per video (dHash distance by δ)\n")
    lines.append("| video | n_ads | " + " | ".join(f"δ={d}s" for d in DELTAS) + " |")
    lines.append("|" + "---|" * (2 + len(DELTAS)))
    videos = sorted({r.video for r in all_results})
    for v in videos:
        row = [v]
        ads = {r.ad_index for r in all_results if r.video == v and r.kind == "pos"}
        row.append(str(len(ads)))
        for d in DELTAS:
            xs = [r.dhash for r in all_results if r.video == v and r.kind == "pos" and r.delta == d and r.dhash is not None]
            row.append(f"{np.median(xs):.1f}" if xs else "—")
        lines.append("| " + " | ".join(row) + " |")

    # Per-ad detail
    lines.append("\n## Per-ad detail (δ=0.04s)\n")
    lines.append("| video | ad# | dHash | MSE | cos | verdict |")
    lines.append("|---|---|---|---|---|---|")
    for r in sorted(pos_small, key=lambda x: (x.video, x.ad_index or 0)):
        verdict = "✓ near-identical" if r.dhash is not None and r.dhash <= 8 else "✗ differs"
        lines.append(f"| {r.video} | {r.ad_index} | {r.dhash} | {r.mse:.2f} | {r.cos:.4f} | {verdict} |")

    # Scan-mode results: best cos in ±SCAN_WIDTH window, with implied drift
    pos_scan = [r for r in all_results if r.kind == "pos_scan"]
    lines.append(f"\n## Per-ad scan (±{SCAN_WIDTH}s, {SCAN_STEP}s step) — best cos over boundary drift\n")
    lines.append(f"`delta` column = best pre_t − GT_start (seconds). Negative = true ad starts earlier than GT.\n")
    lines.append("| video | ad# | best cos | best dHash | pre_t | post_t | pre_drift | post_drift (derived) |")
    lines.append("|---|---|---|---|---|---|---|---|")
    for r in sorted(pos_scan, key=lambda x: (x.video, x.ad_index or 0)):
        # Recover post drift: post_t - GT_end; need GT. Approximate from pairs.
        gt_r = next((p for p in pos_small if p.video == r.video and p.ad_index == r.ad_index), None)
        if gt_r is not None:
            gt_s = gt_r.t1 + 0.04  # pre was s-0.04
            gt_e = gt_r.t2 - 0.04  # post was e+0.04
            post_drift = r.t2 - gt_e
            pre_drift = r.t1 - gt_s
        else:
            post_drift = pre_drift = float("nan")
        lines.append(f"| {r.video} | {r.ad_index} | {r.cos:.4f} | {r.dhash} | {r.t1:.2f} | {r.t2:.2f} | {pre_drift:+.2f} | {post_drift:+.2f} |")

    # Scan threshold sweep
    scan_cos = [r.cos for r in pos_scan if r.cos is not None]
    neg_cos = [r.cos for r in neg_bridge if r.cos is not None]
    lines.append("\n## Classifier potential (best-scan cos threshold)\n")
    lines.append("| threshold | TPR (pos_scan cos ≥ t) | FPR (neg cos ≥ t) |")
    lines.append("|---|---|---|")
    for t in (0.995, 0.99, 0.98, 0.97, 0.95, 0.90):
        tpr = sum(1 for v in scan_cos if v >= t) / max(1, len(scan_cos))
        fpr = sum(1 for v in neg_cos if v >= t) / max(1, len(neg_cos))
        lines.append(f"| {t} | {tpr:.2f} | {fpr:.2f} |")

    # Decision threshold estimate
    lines.append("\n## Classifier potential (dHash threshold sweep)\n")
    pos_vals = [r.dhash for r in pos_small if r.dhash is not None]
    neg_vals = [r.dhash for r in neg_bridge if r.dhash is not None]
    if pos_vals and neg_vals:
        lines.append("| threshold | TPR (pos ≤ t) | FPR (neg ≤ t) |")
        lines.append("|---|---|---|")
        for t in (2, 4, 6, 8, 10, 15, 20, 30):
            tpr = sum(1 for v in pos_vals if v <= t) / len(pos_vals)
            fpr = sum(1 for v in neg_vals if v <= t) / len(neg_vals)
            lines.append(f"| {t} | {tpr:.2f} | {fpr:.2f} |")

    return "\n".join(lines) + "\n"


def plot_hist(all_results, field: str, outpath: Path, logx=False):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    pos = [getattr(r, field) for r in all_results if r.kind == "pos" and r.delta == DELTAS[0] and getattr(r, field) is not None]
    neg1 = [getattr(r, field) for r in all_results if r.kind == "neg_program_bridge" and getattr(r, field) is not None]
    neg2 = [getattr(r, field) for r in all_results if r.kind == "neg_pre_vs_mid" and getattr(r, field) is not None]

    fig, ax = plt.subplots(figsize=(8, 4.5))
    bins = 40
    ax.hist(pos, bins=bins, alpha=0.7, label=f"pos (pre-ad vs post-ad, δ={DELTAS[0]}s) n={len(pos)}", color="tab:green")
    ax.hist(neg1, bins=bins, alpha=0.5, label=f"neg: program bridge n={len(neg1)}", color="tab:blue")
    ax.hist(neg2, bins=bins, alpha=0.5, label=f"neg: pre-ad vs mid-ad n={len(neg2)}", color="tab:red")
    ax.set_xlabel(field)
    ax.set_ylabel("count")
    ax.set_title(f"Boundary-match probe: {field} distribution")
    if logx and min(pos + neg1 + neg2, default=1) > 0:
        ax.set_xscale("log")
    ax.legend()
    fig.tight_layout()
    fig.savefig(outpath, dpi=120)
    plt.close(fig)


def main():
    videos = sorted(p.stem for p in VIDEOS_DIR.glob("test_*.mp4"))
    print(f"Probing {len(videos)} videos: {videos}")
    all_results: list[PairResult] = []
    for v in videos:
        print(f"  -- {v} ...", flush=True)
        rs = run_video(v)
        all_results.extend(rs)
        print(f"     collected {len(rs)} pairs")

    # Save raw
    raw = [asdict(r) for r in all_results]
    (OUT_DIR / "results.json").write_text(json.dumps(raw, indent=2))

    # Summary markdown
    md = summarize(all_results)
    (OUT_DIR / "summary.md").write_text(md)

    # Histograms
    plot_hist(all_results, "dhash", OUT_DIR / "hist_dhash.png")
    plot_hist(all_results, "mse",   OUT_DIR / "hist_mse.png", logx=True)
    plot_hist(all_results, "cos",   OUT_DIR / "hist_cos.png")

    print("\n=== summary ===\n")
    print(md)
    print(f"\nSaved to {OUT_DIR}")


if __name__ == "__main__":
    main()
