"""
Build a videos-with-ads dataset matching the Project Material/videos_with_ads format.

Normalization target (same as original dataset):
  video: H.264 High, 640x360, 30 fps CFR, yuv420p, bt709
  audio: AAC LC, 44100 Hz, stereo, 128 kbps
  container: MP4

Pipeline:
  1. Normalize every main video and every ad once into a cache dir.
  2. For each main video, randomly pick 2-4 ads and insertion points on the
     ORIGINAL video timeline (avoiding first/last 30 s, min 60 s gap).
  3. Concat segments with ffmpeg concat demuxer (-c copy) since params match.
  4. Emit JSON per existing schema into video_info/.
"""

from __future__ import annotations

import json
import random
import subprocess
from pathlib import Path

ROOT = Path("/Users/mulin/Workspace/Projects/Multimedia Project/Project Material/video_dataset")
MAIN_DIR = ROOT / "main video"
ADS_DIR = ROOT / "ads"
CACHE_DIR = ROOT / "_normalized"
OUT_VIDEO_DIR = ROOT / "videos_with_ads"
OUT_JSON_DIR = ROOT / "video_info"

TARGET_W, TARGET_H, TARGET_FPS = 640, 360, 30
AUDIO_RATE, AUDIO_BR = 44100, "128k"
V_CODEC_ARGS = [
    "-c:v", "libx264", "-profile:v", "high", "-pix_fmt", "yuv420p",
    "-r", str(TARGET_FPS), "-vsync", "cfr",
    "-vf", f"scale={TARGET_W}:{TARGET_H}:force_original_aspect_ratio=decrease,"
           f"pad={TARGET_W}:{TARGET_H}:(ow-iw)/2:(oh-ih)/2,"
           f"setsar=1,format=yuv420p",
    "-color_primaries", "bt709", "-color_trc", "bt709", "-colorspace", "bt709",
    "-preset", "medium", "-crf", "23",
    "-g", str(TARGET_FPS * 2), "-keyint_min", str(TARGET_FPS * 2), "-sc_threshold", "0",
]
A_CODEC_ARGS = [
    "-c:a", "aac", "-ar", str(AUDIO_RATE), "-ac", "2", "-b:a", AUDIO_BR,
]

ADS_PER_VIDEO = (2, 4)        # inclusive range
EDGE_MARGIN_S = 30.0          # keep first/last 30 s ad-free
MIN_GAP_S = 60.0              # min spacing between insertion points (original timeline)
SEED = 20260418


def run(cmd: list[str]) -> None:
    subprocess.run(cmd, check=True)


def probe_duration(path: Path) -> float:
    out = subprocess.check_output([
        "ffprobe", "-v", "error", "-show_entries", "format=duration",
        "-of", "default=nw=1:nk=1", str(path),
    ])
    return float(out.strip())


def probe_resolution(path: Path) -> str:
    out = subprocess.check_output([
        "ffprobe", "-v", "error", "-select_streams", "v:0",
        "-show_entries", "stream=width,height",
        "-of", "csv=p=0:s=x", str(path),
    ])
    return out.decode().strip()


def normalize(src: Path, dst: Path) -> None:
    if dst.exists():
        return
    dst.parent.mkdir(parents=True, exist_ok=True)
    run([
        "ffmpeg", "-y", "-i", str(src),
        *V_CODEC_ARGS, *A_CODEC_ARGS,
        "-movflags", "+faststart",
        str(dst),
    ])


def fmt_ts(seconds: float) -> str:
    h = int(seconds // 3600)
    m = int((seconds % 3600) // 60)
    s = seconds - h * 3600 - m * 60
    return f"{h:02d}:{m:02d}:{s:06.3f}"


def pick_insert_points(duration: float, n: int, rng: random.Random) -> list[float]:
    """Pick n sorted insertion points on original timeline with constraints."""
    lo, hi = EDGE_MARGIN_S, duration - EDGE_MARGIN_S
    if hi - lo < MIN_GAP_S * (n - 1):
        raise ValueError(f"Video too short for {n} ads with gap {MIN_GAP_S}")
    for _ in range(1000):
        pts = sorted(rng.uniform(lo, hi) for _ in range(n))
        if all(pts[i + 1] - pts[i] >= MIN_GAP_S for i in range(n - 1)):
            return pts
    raise RuntimeError("Failed to sample insertion points")


def concat_with_demuxer(parts: list[Path], out: Path, expected_duration: float) -> None:
    listing = out.with_suffix(".concat.txt")
    # ffmpeg concat demuxer: single-quoted path; escape ' as '\'' and \ as \\.
    def esc(p: Path) -> str:
        return str(p).replace("\\", "\\\\").replace("'", "'\\''")
    listing.write_text("".join(f"file '{esc(p)}'\n" for p in parts))
    run([
        "ffmpeg", "-y", "-f", "concat", "-safe", "0",
        "-i", str(listing), "-c", "copy",
        "-movflags", "+faststart", str(out),
    ])
    listing.unlink()
    actual = probe_duration(out)
    if abs(actual - expected_duration) > 1.0:
        raise RuntimeError(
            f"Concat duration mismatch for {out.name}: "
            f"expected {expected_duration:.3f}s, got {actual:.3f}s"
        )


def cut_segment(src: Path, start: float, end: float, dst: Path) -> None:
    """Re-encode cut to preserve GOP alignment for clean concat."""
    run([
        "ffmpeg", "-y", "-i", str(src),
        "-ss", f"{start:.3f}", "-to", f"{end:.3f}",
        *V_CODEC_ARGS, *A_CODEC_ARGS,
        "-movflags", "+faststart", str(dst),
    ])


def build_one(
    main_src: Path, main_norm: Path, ads_norm: dict[str, Path],
    out_index: int, rng: random.Random,
) -> None:
    out_name = f"test_{out_index:03d}"
    out_video = OUT_VIDEO_DIR / f"{out_name}.mp4"
    out_json = OUT_JSON_DIR / f"{out_name}.json"
    work = CACHE_DIR / f"_work_{out_name}"
    work.mkdir(parents=True, exist_ok=True)

    orig_dur = probe_duration(main_norm)
    orig_res = probe_resolution(main_norm)

    n_ads = rng.randint(*ADS_PER_VIDEO)
    insert_pts = pick_insert_points(orig_dur, n_ads, rng)
    chosen = rng.sample(list(ads_norm.items()), n_ads)

    # Cut main video at insertion points.
    boundaries = [0.0] + insert_pts + [orig_dur]
    content_parts = []
    for i in range(len(boundaries) - 1):
        seg = work / f"content_{i}.mp4"
        cut_segment(main_norm, boundaries[i], boundaries[i + 1], seg)
        content_parts.append(seg)

    # Interleave content + ads and build metadata.
    concat_order: list[Path] = []
    inserted_ads_meta = []
    timeline = []
    final_t = 0.0
    content_seg_idx = 0
    for i in range(len(content_parts)):
        # content segment
        seg_dur = probe_duration(content_parts[i])
        orig_start = boundaries[i]
        orig_end = boundaries[i + 1]
        timeline.append({
            "type": "video_content",
            "segment_index": content_seg_idx,
            "final_video_start_seconds": round(final_t, 3),
            "final_video_start_formatted": fmt_ts(final_t),
            "final_video_end_seconds": round(final_t + seg_dur, 3),
            "final_video_end_formatted": fmt_ts(final_t + seg_dur),
            "duration_seconds": round(seg_dur, 3),
            "original_video_start_seconds": round(orig_start, 3),
            "original_video_end_seconds": round(orig_end, 3),
        })
        concat_order.append(content_parts[i])
        final_t += seg_dur
        content_seg_idx += 1

        if i < len(insert_pts):
            ad_name, ad_path = chosen[i]
            ad_dur = probe_duration(ad_path)
            inserted_ads_meta.append({
                "ad_index": i + 1,
                "ad_filename": ad_name,
                "ad_duration_seconds": round(ad_dur, 3),
                "original_video_insert_at_seconds": round(insert_pts[i], 3),
                "original_video_insert_at_formatted": fmt_ts(insert_pts[i]),
                "final_video_ad_start_seconds": round(final_t, 3),
                "final_video_ad_start_formatted": fmt_ts(final_t),
                "final_video_ad_end_seconds": round(final_t + ad_dur, 3),
                "final_video_ad_end_formatted": fmt_ts(final_t + ad_dur),
            })
            timeline.append({
                "type": "ad",
                "ad_index": i + 1,
                "ad_filename": ad_name,
                "final_video_start_seconds": round(final_t, 3),
                "final_video_start_formatted": fmt_ts(final_t),
                "final_video_end_seconds": round(final_t + ad_dur, 3),
                "final_video_end_formatted": fmt_ts(final_t + ad_dur),
                "duration_seconds": round(ad_dur, 3),
            })
            concat_order.append(ad_path)
            final_t += ad_dur

    OUT_VIDEO_DIR.mkdir(parents=True, exist_ok=True)
    OUT_JSON_DIR.mkdir(parents=True, exist_ok=True)
    concat_with_demuxer(concat_order, out_video, expected_duration=final_t)

    meta = {
        "video_filename": main_src.name,
        "original_video_duration_seconds": round(orig_dur, 3),
        "original_video_duration_formatted": fmt_ts(orig_dur),
        "original_video_resolution": orig_res,
        "output_filename": out_video.name,
        "output_duration_seconds": round(probe_duration(out_video), 3),
        "output_duration_formatted": fmt_ts(probe_duration(out_video)),
        "total_ads_duration_seconds": round(sum(a["ad_duration_seconds"] for a in inserted_ads_meta), 3),
        "num_ads_inserted": len(inserted_ads_meta),
        "inserted_ads": inserted_ads_meta,
        "timeline_segments": timeline,
    }
    out_json.write_text(json.dumps(meta, indent=2, ensure_ascii=False))

    # Cleanup work dir to save space (ads cache kept).
    for p in work.iterdir():
        p.unlink()
    work.rmdir()

    print(f"[done] {out_video.name}  ({n_ads} ads, {fmt_ts(final_t)})")


def main() -> None:
    rng = random.Random(SEED)
    CACHE_DIR.mkdir(parents=True, exist_ok=True)

    print("[1/3] Normalizing ads...")
    ads_norm: dict[str, Path] = {}
    for ad in sorted(ADS_DIR.glob("*.mp4")):
        dst = CACHE_DIR / "ads" / ad.name
        normalize(ad, dst)
        ads_norm[ad.name] = dst

    print("[2/3] Normalizing main videos...")
    mains: list[tuple[Path, Path]] = []
    for mv in sorted(MAIN_DIR.glob("*.mp4")):
        dst = CACHE_DIR / "main" / mv.name
        normalize(mv, dst)
        mains.append((mv, dst))

    print("[3/3] Building outputs...")
    for i, (src, norm) in enumerate(mains, start=1):
        build_one(src, norm, ads_norm, i, rng)

    print("All done.")


if __name__ == "__main__":
    main()
