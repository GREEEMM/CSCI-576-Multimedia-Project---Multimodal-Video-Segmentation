"""dataset_builder_v3 — synthesize test_010+ with injected non-content patterns.

Reads a recipe YAML, takes a base video from Project Material/videos_with_ads/,
applies a list of insertions (silence_black or repetition), and writes:
  - the new mp4 to Project Material/videos_with_ads/<test_id>.mp4
  - a new video_info json to Project Material/video_info/<test_id>.json
    with shifted inserted_ads + a new non_content_segments field

Recipe schema (yaml):

    test_id: test_010
    base: test_001                  # reads Project Material/videos_with_ads/test_001.mp4
    insertions:                     # in BASE timeline coords; sorted ascending in code
      - {kind: silence_black, at: 50.0,  duration: 5.0}
      - {kind: silence_black, at: 700.0, duration: 5.0}
      - {kind: repetition,   at: 1300.0, src_start: 300.0, src_end: 330.0}

Important: `at` is the BASE-video timeline insertion point. Output-timeline
positions are derived by accumulating all prior insertion durations.

Usage:
    python -m dataset_builder_v3.synth recipes/test_010.yaml
"""
from __future__ import annotations

import argparse
import json
import shutil
import subprocess
import sys
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Literal

import yaml


# --- repo layout ----------------------------------------------------------
REPO = Path(__file__).resolve().parents[2]
SOURCE_VIDEO_DIR = REPO / "Project Material" / "videos_with_ads"
SOURCE_INFO_DIR = REPO / "Project Material" / "video_info"
TMP_DIR = Path(__file__).resolve().parent / ".tmp"
TMP_DIR.mkdir(exist_ok=True, parents=True)


# --- types ----------------------------------------------------------------
@dataclass
class Insertion:
    kind: Literal["silence_black", "repetition"]
    at: float                # BASE-video time to insert at
    duration: float | None = None       # silence_black only
    src_start: float | None = None      # repetition only
    src_end: float | None = None        # repetition only

    @property
    def length(self) -> float:
        if self.kind == "silence_black":
            return float(self.duration)
        return float(self.src_end) - float(self.src_start)


@dataclass
class VideoParams:
    width: int
    height: int
    fps: float
    sample_rate: int
    channels: int
    duration: float
    pix_fmt: str = "yuv420p"


# --- ffprobe / ffmpeg helpers --------------------------------------------
def ffprobe_params(video: Path) -> VideoParams:
    out = subprocess.run(
        ["ffprobe", "-v", "error", "-show_streams", "-of", "json", str(video)],
        check=True, capture_output=True, text=True,
    ).stdout
    info = json.loads(out)
    v = next(s for s in info["streams"] if s["codec_type"] == "video")
    a = next(s for s in info["streams"] if s["codec_type"] == "audio")
    num, den = v["r_frame_rate"].split("/")
    fps = float(num) / float(den) if float(den) else 30.0
    # Use container/format duration for accuracy
    fmt_out = subprocess.run(
        ["ffprobe", "-v", "error", "-show_entries", "format=duration",
         "-of", "json", str(video)],
        check=True, capture_output=True, text=True,
    ).stdout
    duration = float(json.loads(fmt_out)["format"]["duration"])
    return VideoParams(
        width=int(v["width"]),
        height=int(v["height"]),
        fps=fps,
        sample_rate=int(a["sample_rate"]),
        channels=int(a["channels"]),
        duration=duration,
        pix_fmt=v.get("pix_fmt", "yuv420p"),
    )


def _measure_black_ranges(video: Path, *,
                            pix_th: float = 0.02,
                            pic_th: float = 0.99,
                            min_dur: float = 1.0) -> list[tuple[float, float]]:
    """Run ffmpeg blackdetect on `video` to find pure black ranges.

    Used as a post-synthesis correction step: re-encoding shifts injected
    silence_black segments by 30-160ms vs the recipe `at` time. We measure
    actual positions and use them as GT, so analyzer_v3.eval can run at the
    PLAN-spec IoU≥0.95 instead of the relaxed 0.90.
    """
    import re
    out = subprocess.run(
        ["ffmpeg", "-i", str(video),
         "-vf", f"blackdetect=d={min_dur}:pix_th={pix_th}:pic_th={pic_th}",
         "-an", "-f", "null", "-"],
        capture_output=True, text=True,
    ).stderr
    ranges = []
    for line in out.splitlines():
        m = re.search(r"black_start:(\d+\.?\d*)\s+black_end:(\d+\.?\d*)", line)
        if m:
            ranges.append((float(m.group(1)), float(m.group(2))))
    return ranges


def _run(cmd: list[str], log_label: str = "") -> None:
    t0 = time.time()
    if log_label:
        print(f"  [{log_label}] ffmpeg ...", flush=True)
    try:
        subprocess.run(cmd, check=True, capture_output=True, text=True)
    except subprocess.CalledProcessError as e:
        print(f"\nffmpeg failed: {' '.join(cmd[:6])}...")
        print(f"stderr (last 30 lines):\n" + "\n".join(e.stderr.splitlines()[-30:]))
        raise
    if log_label:
        print(f"  [{log_label}] done in {time.time() - t0:.1f}s")


def make_silent_black_clip(out_path: Path, duration: float, p: VideoParams) -> None:
    """Generate a black + silent mp4 with params matching the base video."""
    _run([
        "ffmpeg", "-y",
        "-f", "lavfi", "-i",
        f"color=black:s={p.width}x{p.height}:r={p.fps}:d={duration}",
        "-f", "lavfi", "-i",
        f"anullsrc=cl={'stereo' if p.channels == 2 else 'mono'}:r={p.sample_rate}",
        "-t", f"{duration}",
        "-c:v", "libx264", "-preset", "medium", "-crf", "18",
        "-pix_fmt", p.pix_fmt,
        "-c:a", "aac", "-b:a", "192k",
        "-shortest",
        str(out_path),
    ], log_label=f"black {duration:.1f}s")


def cut_segment(src: Path, t0: float, t1: float, out_path: Path,
                p: VideoParams, force_reencode: bool = True) -> None:
    """Cut [t0, t1) from src. Always re-encode to ensure consistent params
    across all final concat inputs."""
    args = ["ffmpeg", "-y",
            "-ss", f"{t0:.3f}", "-to", f"{t1:.3f}",
            "-i", str(src)]
    if force_reencode:
        args += [
            "-c:v", "libx264", "-preset", "medium", "-crf", "18",
            "-pix_fmt", p.pix_fmt,
            "-c:a", "aac", "-b:a", "192k",
            "-r", f"{p.fps}",
            "-ar", f"{p.sample_rate}",
            "-ac", f"{p.channels}",
            # Force same SAR / color space to keep concat happy
            "-vf", "setsar=1",
        ]
    else:
        args += ["-c", "copy"]
    args.append(str(out_path))
    _run(args, log_label=f"cut [{t0:.1f},{t1:.1f}]")


def concat_segments(segments: list[Path], out_path: Path) -> None:
    """Demuxer-concat with -c copy (assumes all segments have identical codec
    params, which they do because we re-encoded them all the same way)."""
    list_file = TMP_DIR / "concat_list.txt"
    with open(list_file, "w") as f:
        for s in segments:
            f.write(f"file '{s.resolve()}'\n")
    _run([
        "ffmpeg", "-y", "-f", "concat", "-safe", "0",
        "-i", str(list_file),
        "-c", "copy",
        str(out_path),
    ], log_label=f"concat {len(segments)} segs")


# --- core synthesis -------------------------------------------------------
def synthesize(recipe_path: Path) -> tuple[Path, Path]:
    recipe = yaml.safe_load(recipe_path.read_text())
    test_id: str = recipe["test_id"]
    base_id: str = recipe["base"]
    insertions = [Insertion(**ins) for ins in recipe["insertions"]]

    base_video = SOURCE_VIDEO_DIR / f"{base_id}.mp4"
    base_info = SOURCE_INFO_DIR / f"{base_id}.json"
    if not base_video.exists():
        raise FileNotFoundError(f"base video missing: {base_video}")
    if not base_info.exists():
        raise FileNotFoundError(f"base info missing: {base_info}")

    print(f"\n=== synth {test_id} from {base_id} ===")
    print(f"  base: {base_video}  ({base_video.stat().st_size / 1e6:.1f} MB)")
    p = ffprobe_params(base_video)
    print(f"  params: {p.width}x{p.height} @ {p.fps:.2f}fps, "
          f"{p.sample_rate}Hz x{p.channels}, {p.duration:.1f}s")

    insertions.sort(key=lambda i: i.at)
    print(f"  insertions ({len(insertions)}):")
    for i, ins in enumerate(insertions):
        if ins.kind == "silence_black":
            print(f"    [{i}] silence_black at base={ins.at:.1f}s len={ins.length:.1f}s")
        else:
            print(f"    [{i}] repetition  at base={ins.at:.1f}s "
                  f"src=[{ins.src_start:.1f},{ins.src_end:.1f}] len={ins.length:.1f}s")

    # Validate: insertion points must not split an existing ad
    base_info_dict = json.loads(base_info.read_text())
    base_ads = base_info_dict.get("inserted_ads", [])
    for ad in base_ads:
        a0, a1 = ad["final_video_ad_start_seconds"], ad["final_video_ad_end_seconds"]
        for ins in insertions:
            if a0 < ins.at < a1:
                raise ValueError(
                    f"insertion at {ins.at:.1f}s falls INSIDE ad [{a0:.1f},{a1:.1f}]; "
                    f"choose a point outside all ads")

    # Stage 1: cut base video at insertion points + prepare insertion clips
    cut_points = [0.0] + [ins.at for ins in insertions] + [p.duration]
    base_pieces: list[Path] = []
    for k in range(len(cut_points) - 1):
        t0, t1 = cut_points[k], cut_points[k + 1]
        if t1 - t0 < 0.05:
            continue
        out_seg = TMP_DIR / f"{test_id}_base_{k:03d}.mp4"
        cut_segment(base_video, t0, t1, out_seg, p)
        base_pieces.append(out_seg)

    insertion_clips: list[Path] = []
    for j, ins in enumerate(insertions):
        out_clip = TMP_DIR / f"{test_id}_ins_{j:03d}_{ins.kind}.mp4"
        if ins.kind == "silence_black":
            make_silent_black_clip(out_clip, ins.duration, p)
        else:
            cut_segment(base_video, ins.src_start, ins.src_end, out_clip, p)
        insertion_clips.append(out_clip)

    # Stage 2: interleave base pieces and insertion clips
    # base_pieces[k] covers [cut_points[k], cut_points[k+1]] and is followed
    # by insertion_clips[k] (if k < n_insertions). Some base pieces may be
    # missing (zero-length), so we re-derive interleaving by tracking which
    # piece corresponds to which interval.
    interleaved: list[Path] = []
    piece_idx = 0
    for k in range(len(cut_points) - 1):
        t0, t1 = cut_points[k], cut_points[k + 1]
        if t1 - t0 >= 0.05:
            interleaved.append(base_pieces[piece_idx])
            piece_idx += 1
        if k < len(insertions):
            interleaved.append(insertion_clips[k])

    # Stage 3: final concat (re-encode-friendly demuxer concat)
    out_video = SOURCE_VIDEO_DIR / f"{test_id}.mp4"
    concat_segments(interleaved, out_video)
    new_dur = ffprobe_params(out_video).duration
    expected_dur = p.duration + sum(i.length for i in insertions)
    print(f"\n  output: {out_video}  ({out_video.stat().st_size / 1e6:.1f} MB)")
    print(f"  duration check: actual={new_dur:.2f}s  expected={expected_dur:.2f}s "
          f"(delta {new_dur - expected_dur:+.3f}s)")

    # Stage 4: write new video_info json with shifted ads + non_content_segments
    new_ads = []
    for ad in base_ads:
        a0_base = ad["final_video_ad_start_seconds"]
        shift = sum(i.length for i in insertions if i.at <= a0_base)
        a0_new = a0_base + shift
        a1_new = ad["final_video_ad_end_seconds"] + shift
        new_ad = dict(ad)
        new_ad["final_video_ad_start_seconds"] = round(a0_new, 3)
        new_ad["final_video_ad_end_seconds"] = round(a1_new, 3)
        new_ad["final_video_ad_start_formatted"] = _fmt_ts(a0_new)
        new_ad["final_video_ad_end_formatted"] = _fmt_ts(a1_new)
        new_ads.append(new_ad)

    # Compute expected silence_black/repetition positions (in OUTPUT timeline)
    # then for silence_black, snap to actual blackdetect-measured positions
    # to eliminate the 30-160ms re-encoding drift.
    expected_segments: list[dict] = []
    cumulative_shift = 0.0
    for ins in insertions:
        out_start = ins.at + cumulative_shift
        out_end = out_start + ins.length
        seg = {
            "type": ins.kind,
            "start": round(out_start, 3),
            "end": round(out_end, 3),
            "source": "synthetic",
        }
        if ins.kind == "repetition":
            ref_shift = sum(i.length for i in insertions
                            if i.at <= ins.src_start and i.at < ins.at)
            seg["ref_start"] = round(ins.src_start + ref_shift, 3)
            seg["ref_end"] = round(ins.src_end + ref_shift, 3)
        expected_segments.append(seg)
        cumulative_shift += ins.length

    n_expected_black = sum(1 for s in expected_segments
                            if s["type"] == "silence_black")
    if n_expected_black:
        measured_blacks = _measure_black_ranges(out_video)
        print(f"  [post-measure] blackdetect found {len(measured_blacks)} black "
              f"ranges (expected {n_expected_black})")
        # Greedy: for each expected silence_black, snap to nearest measured
        # range within ±1s. Avoid double-binding.
        used = set()
        for seg in expected_segments:
            if seg["type"] != "silence_black":
                continue
            best_idx = None
            best_dist = float("inf")
            for i, (ms, me) in enumerate(measured_blacks):
                if i in used:
                    continue
                d = abs(ms - seg["start"])
                if d < best_dist and d < 1.0:
                    best_dist = d
                    best_idx = i
            if best_idx is not None:
                ms, me = measured_blacks[best_idx]
                used.add(best_idx)
                old = (seg["start"], seg["end"])
                seg["start"] = round(ms, 3)
                seg["end"] = round(me, 3)
                if abs(ms - old[0]) > 0.01:
                    print(f"  [post-measure] silence_black "
                          f"recipe [{old[0]:.2f},{old[1]:.2f}] → "
                          f"measured [{seg['start']:.2f},{seg['end']:.2f}] "
                          f"(drift {ms - old[0]:+.3f}s)")

    non_content_segments = expected_segments

    # Inherit eyeball intro/outro labels from base (shifted by any insertions
    # that fall before them).
    base_eyeball = [s for s in base_info_dict.get("non_content_segments", [])
                     if s.get("source") == "eyeball"
                     and s.get("type") in ("intro", "outro")]
    for s in base_eyeball:
        shift = sum(i.length for i in insertions if i.at <= s["start"])
        non_content_segments.append({
            "type": s["type"],
            "start": round(s["start"] + shift, 3),
            "end": round(s["end"] + shift, 3),
            "source": "eyeball",
            "inherited_from": base_id,
        })

    out_info_path = SOURCE_INFO_DIR / f"{test_id}.json"
    # Preserve the rich base metadata; just update what changed and append the
    # new non_content_segments field. Drop timeline_segments (would need full
    # rewrite + analyzer_v2 doesn't use it).
    new_info = dict(base_info_dict)
    new_info["video_filename"] = f"{test_id}.mp4"
    new_info["output_filename"] = f"{test_id}.mp4"
    new_info["inserted_ads"] = new_ads
    new_info["output_duration_seconds"] = round(new_dur, 3)
    new_info["output_duration_formatted"] = _fmt_ts(new_dur)
    new_info["non_content_segments"] = non_content_segments
    new_info["synthesized_from"] = {
        "base": base_id,
        "recipe": str(recipe_path.name),
        "n_insertions": len(insertions),
    }
    if "timeline_segments" in new_info:
        # Stale after injection; leave a stub so consumers know not to trust it.
        new_info["timeline_segments"] = []
        new_info["timeline_segments_stale_note"] = (
            "removed by dataset_builder_v3.synth; reconstruct from "
            "inserted_ads + non_content_segments if needed"
        )
    out_info_path.write_text(json.dumps(new_info, indent=2))
    print(f"  info:   {out_info_path}")

    # Cleanup tmp pieces (keep recipe outputs only)
    for f in base_pieces + insertion_clips:
        f.unlink(missing_ok=True)
    (TMP_DIR / "concat_list.txt").unlink(missing_ok=True)

    return out_video, out_info_path


def _fmt_ts(s: float) -> str:
    h = int(s // 3600)
    m = int((s % 3600) // 60)
    sec = s - h * 3600 - m * 60
    return f"{h:02d}:{m:02d}:{sec:06.3f}"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("recipe", type=Path)
    args = ap.parse_args()
    if not args.recipe.exists():
        sys.exit(f"recipe not found: {args.recipe}")
    synthesize(args.recipe)


if __name__ == "__main__":
    main()
