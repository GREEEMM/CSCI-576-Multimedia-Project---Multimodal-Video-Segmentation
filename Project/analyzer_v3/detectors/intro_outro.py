"""intro/outro detector — Whisper-narrowed candidate + VLM confirm/title.

Algorithm:
  1. Whisper transcript → first/last sustained speech timestamps
  2. Intro candidate = [0, first_speech_start] if it spans ≥ MIN_INTRO_S
     Outro candidate = [last_speech_end, duration] if it spans ≥ MIN_OUTRO_S
  3. For each candidate: cut a temp clip, send to Qwen3-VL with a
     classification prompt (intro / outro / ad / content), keep iff VLM
     confirms intro|outro
  4. Title comes from VLM ("TED opening jingle", "Closing credits", etc.)

Returns: list of {start, end, type='intro'|'outro', title, confidence}.
"""
from __future__ import annotations

import json
import logging
import re
import subprocess
import sys
import tempfile
import time
from pathlib import Path
from typing import Literal

REPO = Path(__file__).resolve().parents[2]   # …/Project
sys.path.insert(0, str(REPO))

from analyzer_v3.vlm import call_vlm_video
from analyzer_v3.transcript import (
    first_sustained_speech, get_transcript, last_sustained_speech,
)

logger = logging.getLogger(__name__)


# Tunables
MIN_INTRO_S = 3.0          # candidate must be at least this long
MAX_INTRO_S = 90.0         # cap; intros beyond 90s are vanishingly rare
MIN_OUTRO_S = 4.0          # short outros (e.g. TED 5-8s applause+logo) need this
MAX_OUTRO_S = 180.0
SUB_WINDOW_S = 15.0        # binary scan resolution; clips shorter than this
                            # become a single sub-window
SUB_WINDOW_MIN_S = 4.0     # don't bother scanning sub-windows shorter than this

# Sub-window binary classifier prompts. VLM is asked one yes/no at a time.
# This is more robust than asking VLM to find a transition timestamp inside a
# longer window (tested in M3 v1: VLM gave nonsense intro_end_s=0 on test_005).
SUB_INTRO_SYSTEM = """\
You analyze a short clip from near the OPENING of a video.

Answer is_intro=TRUE iff this clip is program-OPENING material:
  - logos, title cards, theme music
  - opening credits, sponsor cards
  - branded show open

Answer is_intro=FALSE if this clip shows actual PROGRAM CONTENT — anything \
that is the show itself (the host, the subject, the scene) rather than a \
front-matter wrapper.

A mid-program title card (e.g. chapter title shown later) is NOT intro. \
Intro is specifically the SHOW OPENER at the very start.

Respond ONLY as JSON:
  {"is_intro": true|false,
   "description": "<≤8-word description of what's on screen>",
   "confidence": 0.0-1.0}
"""

SUB_OUTRO_SYSTEM = """\
You analyze a short clip from near the END of a video.

Answer is_outro=TRUE iff this clip is program-CLOSING material:
  - credits roll, closing logo
  - thank-you slate, sponsor / production cards
  - closing theme music over end card

Answer is_outro=FALSE if this clip shows actual PROGRAM CONTENT — anything \
that is the show itself rather than a back-matter wrapper.

Respond ONLY as JSON:
  {"is_outro": true|false,
   "description": "<≤8-word description of what's on screen>",
   "confidence": 0.0-1.0}
"""


def _ffprobe_duration(video: Path) -> float:
    out = subprocess.run(
        ["ffprobe", "-v", "error", "-show_entries", "format=duration",
         "-of", "json", str(video)],
        check=True, capture_output=True, text=True,
    ).stdout
    return float(json.loads(out)["format"]["duration"])


def _cut_clip(src: Path, t0: float, t1: float, out: Path) -> None:
    """Re-encode a sub-clip [t0, t1) — small clip, keep VLM-friendly h264."""
    subprocess.run([
        "ffmpeg", "-y", "-loglevel", "error",
        "-ss", f"{t0:.3f}", "-to", f"{t1:.3f}", "-i", str(src),
        "-c:v", "libx264", "-preset", "fast", "-crf", "23",
        "-pix_fmt", "yuv420p",
        "-c:a", "aac", "-b:a", "128k",
        "-vf", "setsar=1",
        str(out),
    ], check=True)


def _ask_vlm_sub(clip_path: Path,
                   role: Literal["intro", "outro"],
                   t0_global: float, t1_global: float) -> dict:
    """Binary classifier on a single sub-window clip."""
    system = SUB_INTRO_SYSTEM if role == "intro" else SUB_OUTRO_SYSTEM
    user_text = (
        f"This {t1_global - t0_global:.0f}-second clip is from seconds "
        f"{t0_global:.0f}–{t1_global:.0f} of the source video. Output JSON."
    )
    parsed, raw, dt, _ = call_vlm_video(
        system_prompt=system, user_text=user_text,
        video_path=clip_path,
        max_pixels=360 * 360, fps=1.0, max_tokens=128,
    )
    out = {
        "raw": raw, "elapsed_s": round(dt, 2),
        "is_match": None, "description": "", "confidence": 0.0,
    }
    if parsed:
        key = "is_intro" if role == "intro" else "is_outro"
        v = parsed.get(key)
        if isinstance(v, bool):
            out["is_match"] = v
        elif isinstance(v, str):
            out["is_match"] = v.lower() in ("true", "yes", "1")
        out["description"] = str(parsed.get("description", "")).strip()
        try:
            out["confidence"] = float(parsed.get("confidence", 0.0))
        except (TypeError, ValueError):
            out["confidence"] = 0.0
    return out


def _scan_sub_windows(video: Path, role: Literal["intro", "outro"],
                       w_start: float, w_end: float,
                       *, sub_size: float = SUB_WINDOW_S,
                       verbose: bool = True) -> list[dict]:
    """Scan candidate window with binary VLM, return per-sub-window verdicts
    in chronological order (left → right)."""
    verdicts: list[dict] = []
    t = w_start
    with tempfile.TemporaryDirectory() as tmpdir:
        idx = 0
        while t < w_end - 0.5:
            t1 = min(t + sub_size, w_end)
            clip = Path(tmpdir) / f"{role}_sub_{idx:02d}.mp4"
            _cut_clip(video, t, t1, clip)
            v = _ask_vlm_sub(clip, role, t, t1)
            v["t0"] = t
            v["t1"] = t1
            verdicts.append(v)
            if verbose:
                print(f"  [intro_outro] {role} sub [{t:.0f},{t1:.0f}] "
                      f"is_match={v['is_match']} conf={v['confidence']:.2f} "
                      f"desc={v['description']!r}  ({v['elapsed_s']}s)")
            t = t1
            idx += 1
    return verdicts


def _build_intro_from_verdicts(verdicts: list[dict]) -> tuple[float, float, str, float] | None:
    """For intro: keep first contiguous block of is_match=True starting from
    the first sub-window. Returns (start, end, title, confidence) or None."""
    if not verdicts or not verdicts[0]["is_match"]:
        return None
    block_end_idx = 0
    for i, v in enumerate(verdicts):
        if v["is_match"]:
            block_end_idx = i
        else:
            break
    start = verdicts[0]["t0"]
    end = verdicts[block_end_idx]["t1"]
    title = verdicts[0]["description"]
    confs = [v["confidence"] for v in verdicts[:block_end_idx + 1]]
    confidence = sum(confs) / len(confs) if confs else 0.0
    return start, end, title, confidence


def _build_outro_from_verdicts(verdicts: list[dict]) -> tuple[float, float, str, float] | None:
    """For outro: keep last contiguous block of is_match=True ending at the
    last sub-window. Returns (start, end, title, confidence) or None."""
    if not verdicts or not verdicts[-1]["is_match"]:
        return None
    block_start_idx = len(verdicts) - 1
    for i in range(len(verdicts) - 1, -1, -1):
        if verdicts[i]["is_match"]:
            block_start_idx = i
        else:
            break
    start = verdicts[block_start_idx]["t0"]
    end = verdicts[-1]["t1"]
    title = verdicts[block_start_idx]["description"]
    confs = [v["confidence"] for v in verdicts[block_start_idx:]]
    confidence = sum(confs) / len(confs) if confs else 0.0
    return start, end, title, confidence


def detect(video: Path, video_id: str,
            *, duration: float | None = None,
            verbose: bool = True) -> list[dict]:
    """Run intro + outro detection on one video. Returns 0-2 segments."""
    if duration is None:
        duration = _ffprobe_duration(video)

    if verbose:
        print(f"  [intro_outro] transcript ...", flush=True)
    t0 = time.time()
    transcript = get_transcript(video_id, video_duration=duration)
    if verbose:
        n_real = sum(1 for s in transcript.get("segments", [])
                     if not s.get("hallucination"))
        print(f"  [intro_outro] transcript ready in {time.time()-t0:.1f}s "
              f"({n_real} real speech segments)")

    # Stage A: candidate windows
    first_sp = first_sustained_speech(transcript)
    last_sp = last_sustained_speech(transcript)

    candidates: list[dict] = []
    if first_sp is not None and first_sp >= MIN_INTRO_S:
        candidates.append({
            "role": "intro",
            "start": 0.0,
            "end": min(first_sp, MAX_INTRO_S),
        })
    if last_sp is not None and (duration - last_sp) >= MIN_OUTRO_S:
        outro_dur = min(duration - last_sp, MAX_OUTRO_S)
        candidates.append({
            "role": "outro",
            "start": max(0.0, duration - outro_dur),
            "end": duration,
        })

    if not candidates:
        if verbose:
            print(f"  [intro_outro] no candidate windows "
                  f"(first_sp={first_sp}, last_sp={last_sp}, dur={duration:.1f})")
        return []

    if verbose:
        for c in candidates:
            print(f"  [intro_outro] candidate {c['role']}: "
                  f"[{c['start']:.1f}, {c['end']:.1f}] "
                  f"({c['end']-c['start']:.1f}s)")

    # Stage B: VLM scan in 15s sub-windows + build contiguous block
    out_segs: list[dict] = []
    for c in candidates:
        verdicts = _scan_sub_windows(video, c["role"], c["start"], c["end"],
                                       verbose=verbose)
        if c["role"] == "intro":
            built = _build_intro_from_verdicts(verdicts)
        else:
            built = _build_outro_from_verdicts(verdicts)
        if built is None:
            if verbose:
                print(f"  [intro_outro] {c['role']} block empty → drop")
            continue
        seg_start, seg_end, title, confidence = built
        kept_dur = seg_end - seg_start
        min_dur = MIN_INTRO_S if c["role"] == "intro" else MIN_OUTRO_S
        if kept_dur < min_dur:
            if verbose:
                print(f"  [intro_outro] {c['role']} block leaves {kept_dur:.1f}s; "
                      f"below MIN={min_dur} → drop")
            continue
        out_segs.append({
            "start": round(seg_start, 3),
            "end": round(seg_end, 3),
            "category": "non-content",
            "type": c["role"],
            "title": title or (f"Opening sequence" if c["role"] == "intro"
                                else f"Closing sequence"),
            "confidence": round(min(1.0, max(0.0, confidence)), 3),
        })
    return out_segs


if __name__ == "__main__":
    import argparse
    logging.basicConfig(level=logging.INFO,
                         format="%(asctime)s %(levelname)s %(name)s: %(message)s")
    ap = argparse.ArgumentParser()
    ap.add_argument("video_id")
    args = ap.parse_args()
    video = REPO.parent / "Project Material" / "videos_with_ads" / f"{args.video_id}.mp4"
    segs = detect(video, args.video_id)
    print()
    print(json.dumps(segs, indent=2))
