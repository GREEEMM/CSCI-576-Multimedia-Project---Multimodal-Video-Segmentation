"""Curate top-N candidates from find_candidates output for genre + sponsor-count
diversity, then yt-dlp them and convert SB segments to our video_info schema.

Output:
  Project Material/videos_with_ads_external/ext_001.mp4 ... ext_NNN.mp4
  Project Material/video_info_external/ext_NNN.json    (our v1 schema)

Usage: .venv/bin/python -m experiments.sponsorblock_dataset.curate_and_download [--n 10]
"""
from __future__ import annotations

import argparse
import json
import shutil
import subprocess
import sys
import time
import urllib.request
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]   # Project/
MATERIAL = REPO.parent / "Project Material"
OUT_VIDEO_DIR = MATERIAL / "videos_with_ads_external"
OUT_INFO_DIR = MATERIAL / "video_info_external"

CANDIDATES_PATH = Path(__file__).parent / "candidates.jsonl"
DOWNLOAD_LOG = Path(__file__).parent / "download_log.jsonl"


def load_candidates() -> list[dict]:
    return [json.loads(l) for l in CANDIDATES_PATH.read_text().splitlines() if l.strip()]


def curate(cands: list[dict], n: int) -> list[dict]:
    """Pick n candidates maximizing (genre_diversity, sponsor_count_diversity).
    Greedy: each pick maximizes coverage of genres + sponsor counts so far."""
    # Sort buckets by genre then by total votes (more confident annotations first)
    cands = sorted(cands, key=lambda c: (c["channel_genre"],
                                          -sum(s["votes"] for s in c["sponsors"])))
    chosen: list[dict] = []
    seen_genres = {}
    for c in cands:
        g = c["channel_genre"]
        seen_genres.setdefault(g, 0)
        # First pass: at most 1 per genre to maximize diversity
        if seen_genres[g] >= 1:
            continue
        chosen.append(c)
        seen_genres[g] += 1
        if len(chosen) >= n:
            break
    # Second pass: fill remaining slots up to 2 per genre
    if len(chosen) < n:
        for c in cands:
            if c in chosen:
                continue
            g = c["channel_genre"]
            if seen_genres[g] >= 2:
                continue
            chosen.append(c)
            seen_genres[g] += 1
            if len(chosen) >= n:
                break
    return chosen[:n]


def yt_download(video_id: str, out_path: Path) -> bool:
    """Download via yt-dlp at 720p max (balance quality vs size)."""
    cmd = [
        ".venv/bin/yt-dlp",
        "-f", "bv*[height<=720]+ba/b[height<=720]/best",
        "--merge-output-format", "mp4",
        "-o", str(out_path),
        f"https://www.youtube.com/watch?v={video_id}",
    ]
    try:
        subprocess.run(cmd, check=True, timeout=600,
                       stdout=subprocess.PIPE, stderr=subprocess.STDOUT)
        return out_path.exists()
    except (subprocess.CalledProcessError, subprocess.TimeoutExpired) as e:
        print(f"  [yt-dlp] FAILED: {video_id}: {e}", file=sys.stderr)
        return False


def ffprobe_duration(path: Path) -> float:
    out = subprocess.run(
        ["ffprobe", "-v", "error", "-show_entries", "format=duration",
         "-of", "default=nw=1:nk=1", str(path)],
        check=True, capture_output=True, text=True,
    ).stdout.strip()
    return float(out)


def convert_to_v1_schema(cand: dict, target_id: str, mp4_path: Path,
                          actual_duration: float) -> dict:
    """SponsorBlock segments → our video_info v1 schema (matches test_001.json)."""
    inserted_ads = []
    for i, s in enumerate(cand["sponsors"], 1):
        inserted_ads.append({
            "ad_index": i,
            "ad_filename": f"sponsor_segment_{i:02d}",
            "ad_duration_seconds": round(s["end"] - s["start"], 3),
            "final_video_ad_start_seconds": round(s["start"], 3),
            "final_video_ad_end_seconds": round(s["end"], 3),
            "annotation_source": "sponsorblock",
            "annotation_votes": s["votes"],
        })
    return {
        "video_filename": f"{target_id}.mp4",
        "output_duration_seconds": round(actual_duration, 3),
        "total_ads_duration_seconds": round(
            sum(a["ad_duration_seconds"] for a in inserted_ads), 3),
        "num_ads_inserted": len(inserted_ads),
        "inserted_ads": inserted_ads,
        "source": {
            "type": "youtube",
            "video_id": cand["video_id"],
            "url": cand["url"],
            "title": cand["title"],
            "channel_genre": cand["channel_genre"],
            "annotation_source": "sponsorblock",
            "annotation_license": "CC BY-NC-SA 4.0",
            "downloaded_at": time.strftime("%Y-%m-%d"),
        },
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=10)
    ap.add_argument("--start-idx", type=int, default=1,
                    help="ext_NNN starting index")
    ap.add_argument("--dry-run", action="store_true")
    args = ap.parse_args()

    cands = load_candidates()
    print(f"Loaded {len(cands)} candidates from {CANDIDATES_PATH.name}")
    chosen = curate(cands, args.n)

    print(f"\n=== Curated {len(chosen)} for download ===")
    for i, c in enumerate(chosen):
        target = f"ext_{args.start_idx + i:03d}"
        print(f"  {target}  genre={c['channel_genre']:<14} dur={c['duration']/60:.1f}m  "
              f"n_sponsor={c['n_sponsors']}  '{c['title'][:50]}'")

    if args.dry_run:
        print("\n[dry-run] no downloads")
        return

    OUT_VIDEO_DIR.mkdir(parents=True, exist_ok=True)
    OUT_INFO_DIR.mkdir(parents=True, exist_ok=True)
    DOWNLOAD_LOG.unlink(missing_ok=True)

    successes = 0
    for i, c in enumerate(chosen):
        target = f"ext_{args.start_idx + i:03d}"
        mp4_path = OUT_VIDEO_DIR / f"{target}.mp4"
        info_path = OUT_INFO_DIR / f"{target}.json"
        print(f"\n[{i+1}/{len(chosen)}] {target}  ←  {c['video_id']}  "
              f"'{c['title'][:55]}'", flush=True)

        if mp4_path.exists():
            print(f"  exists; skipping download")
        else:
            t0 = time.time()
            ok = yt_download(c["video_id"], mp4_path)
            if not ok:
                print(f"  ✗ download failed")
                with DOWNLOAD_LOG.open("a") as f:
                    f.write(json.dumps({"target": target,
                                          "youtube_id": c["video_id"],
                                          "ok": False}) + "\n")
                continue
            print(f"  ✓ downloaded in {time.time()-t0:.0f}s "
                  f"({mp4_path.stat().st_size/1e6:.1f} MB)")

        # Probe actual duration; then convert SB → v1 schema
        actual_dur = ffprobe_duration(mp4_path)
        info = convert_to_v1_schema(c, target, mp4_path, actual_dur)
        info_path.write_text(json.dumps(info, indent=2))
        print(f"  ✓ wrote {info_path.name}  ({info['num_ads_inserted']} ads, "
              f"{actual_dur/60:.1f}m)")

        successes += 1
        with DOWNLOAD_LOG.open("a") as f:
            f.write(json.dumps({"target": target, "youtube_id": c["video_id"],
                                  "ok": True, "duration_s": actual_dur,
                                  "n_ads": info["num_ads_inserted"]}) + "\n")

    print(f"\n\n{'='*70}\nDownloaded {successes}/{len(chosen)} videos")
    print(f"Videos: {OUT_VIDEO_DIR}")
    print(f"GT:     {OUT_INFO_DIR}")


if __name__ == "__main__":
    main()
