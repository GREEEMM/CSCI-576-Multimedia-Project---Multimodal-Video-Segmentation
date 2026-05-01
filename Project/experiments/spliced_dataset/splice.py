"""Splice ad clips into host videos to make spliced-ad test set.

Pipeline (matches Project/dataset_builder/build_dataset.py pattern):
  1. Normalize all source clips (host + ads) to a common encoding profile so
     ffmpeg concat demuxer can use -c copy (fast, lossless).
  2. For each host video, pick K random insertion points and K random ad
     clips. Avoid existing SponsorBlock-annotated regions in the host so we
     don't accidentally have a host-read sponsor INSIDE a spliced ad.
  3. Build a concat list and run ffmpeg concat → spl_NNN.mp4.
  4. Emit GT JSON in our v1 schema with the *output* timeline ad timestamps.

Output:
  Project Material/videos_with_ads_spliced/spl_001.mp4 ... spl_005.mp4
  Project Material/video_info_spliced/spl_001.json    ...
"""
from __future__ import annotations

import json
import random
import subprocess
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
MATERIAL = REPO.parent / "Project Material"
HOST_DIR = MATERIAL / "videos_with_ads_external"      # source: ext_NNN.mp4
HOST_GT_DIR = MATERIAL / "video_info_external"
ADS_DIR = MATERIAL / "_sources" / "ad_clips"          # ad_NN.mp4
NORM_CACHE = MATERIAL / "_sources" / "_normalized"
OUT_VIDEO_DIR = MATERIAL / "videos_with_ads_spliced"
OUT_GT_DIR = MATERIAL / "video_info_spliced"

# Encoding target — must match dataset_builder/build_dataset.py for consistency
TARGET_W, TARGET_H, TARGET_FPS = 640, 360, 30
SEED = 20260501

# Splicing rules
ADS_PER_HOST = (1, 3)       # inclusive
EDGE_MARGIN_S = 60.0        # no insertion in first/last N seconds
MIN_GAP_S = 90.0            # min host-timeline spacing between insertions

# Pick host videos (curated for diversity + low SB sponsor density)
HOST_PICKS = [
    "ext_004",   # Wendover ICE Surveillance, 23.1m, 1 sponsor [1267,1383]
    "ext_005",   # Veritasium "shrinks when pulled", 23.1m, 1 sponsor [738,859]
    "ext_007",   # Johnny Harris 1955 vs 2025, 24.1m, 1 sponsor [609,711]
    "ext_008",   # ColdFusion NFTs, 18.6m, 1 sponsor [289,378]
    "ext_010",   # Mark Rober $5M space, 21.2m, 1 sponsor [1023,1062]
]


def normalize(src: Path, dst: Path) -> None:
    """Re-encode to common profile so concat -c copy works."""
    if dst.exists():
        return
    cmd = [
        "ffmpeg", "-y", "-loglevel", "error", "-i", str(src),
        "-c:v", "libx264", "-profile:v", "high", "-pix_fmt", "yuv420p",
        "-r", str(TARGET_FPS), "-vsync", "cfr",
        "-vf", f"scale={TARGET_W}:{TARGET_H}:force_original_aspect_ratio=decrease,"
               f"pad={TARGET_W}:{TARGET_H}:(ow-iw)/2:(oh-ih)/2,"
               f"setsar=1,format=yuv420p",
        "-color_primaries", "bt709", "-color_trc", "bt709", "-colorspace", "bt709",
        "-preset", "medium", "-crf", "23",
        "-g", str(TARGET_FPS * 2), "-keyint_min", str(TARGET_FPS * 2),
        "-sc_threshold", "0",
        "-c:a", "aac", "-ar", "44100", "-ac", "2", "-b:a", "128k",
        str(dst),
    ]
    subprocess.run(cmd, check=True)


def ffprobe_duration(p: Path) -> float:
    out = subprocess.run(
        ["ffprobe", "-v", "error", "-show_entries", "format=duration",
         "-of", "default=nw=1:nk=1", str(p)],
        check=True, capture_output=True, text=True,
    ).stdout.strip()
    return float(out)


def cut_segment(src: Path, t0: float, t1: float, dst: Path) -> None:
    """Cut [t0, t1] from src into dst (re-encoded for clean keyframe boundaries)."""
    if dst.exists():
        return
    cmd = [
        "ffmpeg", "-y", "-loglevel", "error",
        "-ss", f"{t0:.3f}", "-i", str(src), "-t", f"{t1-t0:.3f}",
        "-c:v", "libx264", "-profile:v", "high", "-pix_fmt", "yuv420p",
        "-r", str(TARGET_FPS), "-vsync", "cfr",
        "-preset", "medium", "-crf", "23",
        "-g", str(TARGET_FPS * 2), "-keyint_min", str(TARGET_FPS * 2),
        "-sc_threshold", "0",
        "-c:a", "aac", "-ar", "44100", "-ac", "2", "-b:a", "128k",
        str(dst),
    ]
    subprocess.run(cmd, check=True)


def host_sponsor_regions(host_id: str) -> list[tuple[float, float]]:
    """Existing SB-annotated regions to AVOID for splicing."""
    p = HOST_GT_DIR / f"{host_id}.json"
    if not p.exists():
        return []
    info = json.loads(p.read_text())
    regions = []
    for a in info.get("inserted_ads", []):
        regions.append((a["final_video_ad_start_seconds"],
                        a["final_video_ad_end_seconds"]))
    for nc in info.get("non_content_segments", []):
        regions.append((nc["start"], nc["end"]))
    return regions


def pick_insertions(host_dur: float, n: int, avoid: list[tuple[float, float]],
                     rng: random.Random) -> list[float]:
    """Choose n insertion times on host timeline that:
      - lie in [EDGE_MARGIN, host_dur - EDGE_MARGIN]
      - are >= MIN_GAP_S apart from each other
      - aren't inside any avoid region (with 30s padding)
    Returns sorted list of host-timeline insertion points."""
    avoid_padded = [(s - 30, e + 30) for s, e in avoid]
    candidates = []
    t = EDGE_MARGIN_S
    while t < host_dur - EDGE_MARGIN_S:
        if not any(a <= t <= b for a, b in avoid_padded):
            candidates.append(t)
        t += 5.0
    rng.shuffle(candidates)
    chosen: list[float] = []
    for c in candidates:
        if all(abs(c - x) >= MIN_GAP_S for x in chosen):
            chosen.append(c)
            if len(chosen) >= n:
                break
    return sorted(chosen)


def build_concat_file(parts: list[Path], dst: Path) -> None:
    with dst.open("w") as f:
        for p in parts:
            f.write(f"file '{p.resolve()}'\n")


def splice_one(host_id: str, target_id: str, ad_paths: list[Path],
                rng: random.Random) -> dict:
    """Build one spliced video. Returns GT info dict."""
    host_src = HOST_DIR / f"{host_id}.mp4"
    host_norm = NORM_CACHE / f"{host_id}.mp4"
    normalize(host_src, host_norm)
    host_dur = ffprobe_duration(host_norm)

    n_ads = rng.randint(*ADS_PER_HOST)
    picked_ads = rng.sample(ad_paths, k=min(n_ads, len(ad_paths)))
    insertion_points = pick_insertions(
        host_dur, len(picked_ads),
        host_sponsor_regions(host_id), rng)
    n_actual = min(len(picked_ads), len(insertion_points))
    picked_ads = picked_ads[:n_actual]
    insertion_points = insertion_points[:n_actual]

    if not insertion_points:
        return {"target": target_id, "ok": False, "reason": "no insertion points"}

    # Cut host into chunks at insertion points, normalize ads
    work = NORM_CACHE / f"_work_{target_id}"
    work.mkdir(exist_ok=True)
    parts: list[Path] = []

    cursor = 0.0
    output_t = 0.0   # running output timeline cursor
    inserted_ads_meta = []
    for i, ins_t in enumerate(insertion_points):
        # Host chunk [cursor, ins_t] → output [output_t, output_t + (ins_t - cursor)]
        chunk = work / f"host_chunk_{i:02d}.mp4"
        cut_segment(host_norm, cursor, ins_t, chunk)
        parts.append(chunk)
        output_t += (ins_t - cursor)
        cursor = ins_t

        # Ad chunk → at output_t..output_t+ad_dur
        ad_src = picked_ads[i]
        ad_norm_p = NORM_CACHE / f"_ad_{ad_src.stem}.mp4"
        normalize(ad_src, ad_norm_p)
        ad_dur = ffprobe_duration(ad_norm_p)
        parts.append(ad_norm_p)
        inserted_ads_meta.append({
            "ad_index": i + 1,
            "ad_filename": ad_src.name,
            "ad_duration_seconds": round(ad_dur, 3),
            "final_video_ad_start_seconds": round(output_t, 3),
            "final_video_ad_end_seconds": round(output_t + ad_dur, 3),
            "host_insertion_point_seconds": round(ins_t, 3),
        })
        output_t += ad_dur

    # Final host tail
    if cursor < host_dur:
        chunk = work / f"host_chunk_tail.mp4"
        cut_segment(host_norm, cursor, host_dur, chunk)
        parts.append(chunk)
        output_t += (host_dur - cursor)

    # Concat
    concat_list = work / "concat.txt"
    build_concat_file(parts, concat_list)
    out_mp4 = OUT_VIDEO_DIR / f"{target_id}.mp4"
    cmd = ["ffmpeg", "-y", "-loglevel", "error", "-f", "concat", "-safe", "0",
           "-i", str(concat_list), "-c", "copy", str(out_mp4)]
    subprocess.run(cmd, check=True)
    actual_out_dur = ffprobe_duration(out_mp4)

    return {
        "target": target_id, "ok": True,
        "host_id": host_id,
        "n_ads": len(inserted_ads_meta),
        "output_dur": round(actual_out_dur, 3),
        "inserted_ads": inserted_ads_meta,
    }


def main():
    rng = random.Random(SEED)
    OUT_VIDEO_DIR.mkdir(parents=True, exist_ok=True)
    OUT_GT_DIR.mkdir(parents=True, exist_ok=True)
    NORM_CACHE.mkdir(parents=True, exist_ok=True)

    ad_paths = sorted(ADS_DIR.glob("ad_*.mp4"))
    if not ad_paths:
        sys.exit(f"no ad clips in {ADS_DIR}")
    print(f"Found {len(ad_paths)} ad clips: {[p.name for p in ad_paths]}")
    print(f"Hosts: {HOST_PICKS}")

    for i, host_id in enumerate(HOST_PICKS, 1):
        target_id = f"spl_{i:03d}"
        print(f"\n=== {target_id}  ←  host={host_id}")
        result = splice_one(host_id, target_id, ad_paths, rng)
        if not result["ok"]:
            print(f"  ✗ {result['reason']}")
            continue
        print(f"  ✓ wrote {target_id}.mp4 (dur={result['output_dur']:.0f}s, "
              f"{result['n_ads']} ads)")
        for a in result["inserted_ads"]:
            print(f"    ad{a['ad_index']}: [{a['final_video_ad_start_seconds']:.0f}, "
                  f"{a['final_video_ad_end_seconds']:.0f}] from {a['ad_filename']}")
        # Write GT in v1 schema
        gt = {
            "video_filename": f"{target_id}.mp4",
            "output_duration_seconds": result["output_dur"],
            "total_ads_duration_seconds": round(
                sum(a["ad_duration_seconds"] for a in result["inserted_ads"]), 3),
            "num_ads_inserted": result["n_ads"],
            "inserted_ads": result["inserted_ads"],
            "source": {
                "host_video_id": host_id,
                "host_video_dir": str(HOST_DIR.relative_to(MATERIAL)),
                "splicer": "experiments/spliced_dataset/splice.py",
                "annotation_source": "deterministic from splicer (exact)",
            },
        }
        (OUT_GT_DIR / f"{target_id}.json").write_text(json.dumps(gt, indent=2))


if __name__ == "__main__":
    main()
