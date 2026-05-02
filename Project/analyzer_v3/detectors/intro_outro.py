"""intro/outro detector — VLM binary scan + first-FALSE truncation.

Algorithm:
  1. intro candidate = [0, MAX_INTRO_S=90s] (always probed; Day 9 dropped the
     first_sustained_speech upper bound — it was a brittle ASR signal that
     misfired when speakers narrate over a logo card or when Whisper said
     speech started at 0.0).
  2. outro candidate = [duration - last_speech, duration] iff that span ≥
     MIN_OUTRO_S (here last_sp is the right signal: outro is by definition
     "after the speech").
  3. Scan candidate in sub-windows (intro: 5s for finer boundaries since the
     window is much larger; outro: 15s). VLM is asked one binary question
     per sub-window: is_intro / is_outro?
  4. intro: take the first contiguous TRUE block. Allows ≤5s lead-in
     (first_true ∈ {0, 1}) for cases like TED's standard "people enjoying
     TED" montage before the logo card. Lead-in requires ≥2 TRUE so a single
     5s mid-content blip can't masquerade as intro.
  5. outro: take the last contiguous TRUE block ending at the final sub-window.
  6. Title comes from VLM's per-sub-window description.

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
from analyzer_v3.transcript import get_transcript, last_sustained_speech

logger = logging.getLogger(__name__)


# Tunables
MIN_INTRO_S = 3.0          # candidate must be at least this long
MAX_INTRO_S = 90.0         # cap; intros beyond 90s are vanishingly rare
MIN_OUTRO_S = 3.0          # short silent end-cards (e.g. MKBHD's ~3.8s
                            # "youtube.com/KBHD" text-on-black) sit just under
                            # the previous 4s threshold. Outro is still gated
                            # by VLM is_match so this doesn't fire on random
                            # end-of-video pauses — the VLM has to call it.
MAX_OUTRO_S = 180.0
SUB_WINDOW_S = 15.0        # binary scan resolution; clips shorter than this
                            # become a single sub-window
SUB_WINDOW_MIN_S = 4.0     # don't bother scanning sub-windows shorter than this
INTRO_SUB_WINDOW_S = 3.0   # 3s gives finer granularity for short logos.
                            # At 5s, a 2s logo (MKBHD bowtie, NBC News stinger)
                            # gets diluted by 3s of host content in the same
                            # window and the VLM votes False. 3s ≈ ±3s
                            # overshoot, IoU≥0.5 down to ~6s intros.
MAX_INTRO_LEAD_IN_SUBWINDOWS = 1   # _build_intro_from_verdicts: allow intro to
                            # start at sub-window 0 OR 1 (=5s lead-in). Anchors
                            # the intro definition: "lead-in is part of intro
                            # structurally" — a 5s pre-logo montage like TED's
                            # standard opening still counts as intro.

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
    """Find an intro: the first contiguous TRUE block, optionally preceded by
    ≤MAX_INTRO_LEAD_IN_SUBWINDOWS of FALSE (handles e.g. TED's 5s
    "people-enjoying-TED" montage before the logo card). Output is always
    anchored to time 0 because the lead-in is part of the intro structurally.
    Returns (start, end, title, confidence) or None."""
    if not verdicts:
        return None
    n = len(verdicts)
    max_first_true = min(MAX_INTRO_LEAD_IN_SUBWINDOWS + 1, n)
    first_true = next((i for i in range(max_first_true) if verdicts[i]["is_match"]),
                       None)
    if first_true is None:
        return None
    block_end_idx = first_true
    for j in range(first_true + 1, n):
        if verdicts[j]["is_match"]:
            block_end_idx = j
        else:
            break
    # Lead-in case: require ≥2 contiguous TRUE sub-windows. Otherwise a single
    # 5s mid-content logo blip at [5,10] would stretch into [0,10] as fake intro.
    block_len = block_end_idx - first_true + 1
    if first_true > 0 and block_len < 2:
        return None
    start = 0.0
    end = verdicts[block_end_idx]["t1"]
    title = verdicts[first_true]["description"]
    confs = [v["confidence"] for v in verdicts[first_true:block_end_idx + 1]]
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
    # intro: always probe [0, MAX_INTRO_S]. The VLM sub-window scan +
    # first-FALSE truncation in _build_intro_from_verdicts decides the actual
    # boundary. We deliberately do NOT use first_sustained_speech as an
    # upper bound — it's a brittle ASR signal (e.g. test_001 first_sp=15.2s
    # is correct, but test_005 first_sp=0.0 wrongly skips the 28s real intro;
    # speakers can also start narrating during a logo card).
    last_sp = last_sustained_speech(transcript)

    candidates: list[dict] = [
        {"role": "intro", "start": 0.0, "end": MAX_INTRO_S},
    ]
    if last_sp is not None and (duration - last_sp) >= MIN_OUTRO_S:
        outro_dur = min(duration - last_sp, MAX_OUTRO_S)
        candidates.append({
            "role": "outro",
            "start": max(0.0, duration - outro_dur),
            "end": duration,
        })

    if verbose:
        for c in candidates:
            print(f"  [intro_outro] candidate {c['role']}: "
                  f"[{c['start']:.1f}, {c['end']:.1f}] "
                  f"({c['end']-c['start']:.1f}s)")

    # Stage B: VLM scan + build contiguous block.
    # intro uses finer 5s sub-windows since its candidate spans [0, 90s];
    # outro keeps 15s since its candidate is sized by last_sp.
    out_segs: list[dict] = []
    for c in candidates:
        sub_size = INTRO_SUB_WINDOW_S if c["role"] == "intro" else SUB_WINDOW_S
        verdicts = _scan_sub_windows(video, c["role"], c["start"], c["end"],
                                       sub_size=sub_size, verbose=verbose)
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
            "title": title or ("Opening sequence" if c["role"] == "intro"
                                else "Closing sequence"),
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
    from analyzer_v3.config import video_path
    video = video_path(args.video_id)
    segs = detect(video, args.video_id)
    print()
    print(json.dumps(segs, indent=2))
