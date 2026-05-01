"""content segmenter + VLM titler.

For each chapter region (a span of program content between non-content
segments), this module:
  1. (sub-divide) If the region is long, split at the strongest topic
     boundary candidates. Boundaries are scored as max(visual_jump,
     transcript_jump) at PySceneDetect shot boundaries.
  2. (titler) For each (sub-)chapter, ask Qwen3-VL for a ≤8-word title
     using sampled keyframes + transcript chunk.

Caches reused:
  - shots:    analyzer_v3/cache/shots/<vid>.shots.json
  - clip emb: analyzer_v3/cache/clip_embeddings/clip_img_emb_<vid>.npz

Output: list[dict] with v3 schema {start, end, category, type, title,
confidence}.
"""
from __future__ import annotations

import logging
import subprocess
import sys
import tempfile
import time
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO))

from analyzer_v3.config import CLIP_EMB_CACHE_DIR
from analyzer_v3.shots import get_shot_boundaries
from analyzer_v3.vlm import call_vlm_video
from analyzer_v3.transcript import get_transcript, real_segments

logger = logging.getLogger(__name__)


# Tunables
MIN_CHAPTER_S = 90.0          # sub-chapters can't be shorter than this
SUBDIV_THRESHOLD = 120.0      # only subdivide chapters longer than this
BOUNDARY_SCORE_THRESHOLD = 0.30  # min combined score (vis ⊕ transcript) to break
BOUNDARY_WINDOW_S = 60.0      # window on each side of candidate boundary

VLM_KEYFRAME_FPS = 1.0        # sample 1 frame per second for VLM titler clip
VLM_TITLE_MAX_TOKENS = 256


# --- sentence-transformer helper -----------------------------------------
def _get_text_encoder():
    """Lazy-load a small sentence transformer. Cached across calls."""
    if not hasattr(_get_text_encoder, "_model"):
        from sentence_transformers import SentenceTransformer
        # 22 MB, multilingual-capable; good enough for English topic shifts
        _get_text_encoder._model = SentenceTransformer(
            "sentence-transformers/all-MiniLM-L6-v2"
        )
    return _get_text_encoder._model


def _encode_text(texts: list[str]) -> np.ndarray:
    """Return (N, D) embeddings, normalized."""
    model = _get_text_encoder()
    embs = model.encode(texts, normalize_embeddings=True,
                          show_progress_bar=False)
    return np.asarray(embs)


# --- transcript helpers ---------------------------------------------------
def _transcript_text_in_range(transcript: dict, t0: float, t1: float) -> str:
    """Return joined text of (non-hallucination) segments overlapping [t0, t1]."""
    segs = real_segments(transcript)
    out = []
    for s in segs:
        if s["end"] <= t0 or s["start"] >= t1:
            continue
        out.append(s["text"])
    return " ".join(out).strip()


def _truncate_transcript(text: str, max_chars: int = 2400) -> str:
    if len(text) <= max_chars:
        return text
    # Keep middle (more representative than start) + first sentence
    half = max_chars // 2
    return text[:half] + " ... " + text[-half:]


# --- visual / clip embeddings --------------------------------------------
def _load_clip_pack(video_id: str):
    """Load cached CLIP image embeddings: {emb: (N, D), ts: (N,)}."""
    cache = CLIP_EMB_CACHE_DIR / f"clip_img_emb_{video_id}.npz"
    if not cache.exists():
        raise FileNotFoundError(
            f"CLIP cache missing: {cache}. Run analyzer_v3.ad_pipeline first.")
    data = np.load(cache)
    return data["emb"].astype(np.float32), data["ts"].astype(np.float32)


def _mean_emb_in_range(emb: np.ndarray, ts: np.ndarray,
                         t0: float, t1: float) -> np.ndarray | None:
    mask = (ts >= t0) & (ts < t1)
    if not mask.any():
        return None
    v = emb[mask].mean(axis=0)
    n = np.linalg.norm(v) + 1e-9
    return v / n


# --- boundary scoring -----------------------------------------------------
def _score_boundary(t: float, *,
                     emb: np.ndarray, ts: np.ndarray,
                     transcript: dict,
                     window_s: float = BOUNDARY_WINDOW_S) -> dict:
    """Return {visual_jump, transcript_jump, score} at candidate boundary t.

    visual_jump   = 1 - cos(mean_clip_emb(prev_window), mean_clip_emb(next_window))
    transcript_jump = 1 - cos(emb(prev_text), emb(next_text))
    score = max(visual_jump, transcript_jump)
    """
    prev_t = max(0.0, t - window_s)
    next_t = t + window_s

    v_prev = _mean_emb_in_range(emb, ts, prev_t, t)
    v_next = _mean_emb_in_range(emb, ts, t, next_t)
    if v_prev is not None and v_next is not None:
        visual_jump = float(max(0.0, 1.0 - float(v_prev @ v_next)))
    else:
        visual_jump = 0.0

    text_prev = _transcript_text_in_range(transcript, prev_t, t)
    text_next = _transcript_text_in_range(transcript, t, next_t)
    if text_prev.strip() and text_next.strip():
        embs = _encode_text([text_prev, text_next])
        transcript_jump = float(max(0.0, 1.0 - float(embs[0] @ embs[1])))
    else:
        transcript_jump = 0.0

    score = max(visual_jump, transcript_jump)
    return {
        "t": round(t, 3),
        "visual_jump": round(visual_jump, 4),
        "transcript_jump": round(transcript_jump, 4),
        "score": round(score, 4),
    }


# --- subdivide one chapter ------------------------------------------------
def subdivide_chapter(start: float, end: float, video_id: str,
                       transcript: dict, *,
                       verbose: bool = True) -> list[tuple[float, float]]:
    """Break the chapter [start, end] at strong topic boundaries.

    Returns a list of (sub_start, sub_end) tuples that partition [start, end]
    with no gap or overlap. Always returns at least 1 segment.
    """
    chapter_dur = end - start
    if chapter_dur < SUBDIV_THRESHOLD:
        return [(start, end)]

    # Shot boundaries inside chapter (excluding the chapter edges themselves)
    video = REPO.parent / "Project Material" / "videos_with_ads" / f"{video_id}.mp4"
    duration = end  # we only need shots ≤ chapter end
    shots = get_shot_boundaries(str(video), video_id, duration)
    candidates = [s for s in shots
                   if start + MIN_CHAPTER_S <= s <= end - MIN_CHAPTER_S]
    if not candidates:
        return [(start, end)]

    # Visual emb cache
    emb, ts = _load_clip_pack(video_id)

    # Score each candidate
    scored = [_score_boundary(c, emb=emb, ts=ts, transcript=transcript)
               for c in candidates]
    if verbose:
        print(f"  [content] subdivide [{start:.0f},{end:.0f}] "
              f"({chapter_dur:.0f}s): {len(candidates)} candidate boundaries")

    # Greedy pick: highest-score first, respecting MIN_CHAPTER_S spacing
    chosen: list[float] = []
    by_score = sorted(scored, key=lambda x: -x["score"])
    for c in by_score:
        if c["score"] < BOUNDARY_SCORE_THRESHOLD:
            continue
        # Distance to all already-chosen + chapter edges
        dists = [abs(c["t"] - x) for x in chosen + [start, end]]
        if min(dists) < MIN_CHAPTER_S:
            continue
        chosen.append(c["t"])
        if verbose:
            print(f"    pick boundary @ {c['t']:.0f}s "
                  f"(visual={c['visual_jump']:.2f} "
                  f"transcript={c['transcript_jump']:.2f} "
                  f"score={c['score']:.2f})")

    if not chosen:
        return [(start, end)]

    chosen.sort()
    parts = []
    cur = start
    for b in chosen:
        parts.append((cur, b))
        cur = b
    parts.append((cur, end))
    return parts


# --- VLM titler -----------------------------------------------------------
TITLE_SYSTEM = """\
You are titling a chapter of program content (not ads, intros, or outros). \
You'll receive keyframes (1 fps) AND a speech transcript covering the \
chapter. Generate a concise title that captures the chapter's main subject.

Rules:
- Title MUST be ≤ 8 words, English, no trailing punctuation
- Be SPECIFIC: name the actual subject (people / places / events), not a \
  category
- WHEN VISUAL AND TRANSCRIPT CONFLICT, TRANSCRIPT WINS for what people \
  are doing or saying. The visual may be a brief reaction shot or B-roll \
  that doesn't represent the chapter's main thread.
- Do NOT title as "Silent X" / "Sleeping X" / "Idle X" if the transcript \
  shows active narration in this chapter.

Respond ONLY as JSON: {"title": "<≤8-word English title>"}
"""


def _cut_clip(src: Path, t0: float, t1: float, out: Path) -> None:
    subprocess.run([
        "ffmpeg", "-y", "-loglevel", "error",
        "-ss", f"{t0:.3f}", "-to", f"{t1:.3f}", "-i", str(src),
        "-c:v", "libx264", "-preset", "fast", "-crf", "23",
        "-pix_fmt", "yuv420p",
        "-c:a", "aac", "-b:a", "96k",
        "-vf", "setsar=1",
        str(out),
    ], check=True)


def generate_title(video: Path, t0: float, t1: float,
                    transcript: dict, *,
                    verbose: bool = True) -> dict:
    """Run VLM titler on one chapter. Returns {title, raw, elapsed_s}.

    Tiny chapters (< 2 s) skip VLM entirely — the VLM clip-loader requires
    ≥ 2 frames at 1 fps, and a 1-2 s chapter usually means a leftover gap
    between adjacent non-content blocks (not a real chapter).
    """
    if t1 - t0 < 2.0:
        return {"title": "Brief content gap", "raw": "", "elapsed_s": 0.0}

    transcript_text = _transcript_text_in_range(transcript, t0, t1)
    transcript_text = _truncate_transcript(transcript_text)
    user_text = (
        f"Chapter spans {t1 - t0:.0f} seconds (from {t0:.0f}s to {t1:.0f}s). "
        f"Visuals are sampled below at 1 fps.\n\n"
        f"Speech transcript:\n\"\"\"\n{transcript_text or '(no speech in this chapter)'}\n\"\"\"\n\n"
        f"Output JSON only."
    )
    with tempfile.TemporaryDirectory() as td:
        clip_path = Path(td) / "chapter.mp4"
        # Cap clip duration at 60s for VLM speed; sample evenly across full chapter
        sample_dur = min(60.0, t1 - t0)
        sample_t0 = t0 + (t1 - t0 - sample_dur) / 2
        _cut_clip(video, sample_t0, sample_t0 + sample_dur, clip_path)
        try:
            parsed, raw, dt, _ = call_vlm_video(
                system_prompt=TITLE_SYSTEM,
                user_text=user_text,
                video_path=clip_path,
                max_pixels=360 * 360,
                fps=1.0,
                max_tokens=VLM_TITLE_MAX_TOKENS,
            )
        except ValueError as e:
            # Defensive: VLM frame-count loader sometimes refuses very short
            # clips (e.g. 1-2 s after re-encoding). Fall back to a generic
            # title rather than crashing the whole video.
            if verbose:
                print(f"  [content] VLM rejected clip [{t0:.0f},{t1:.0f}]: {e}")
            return {"title": f"Chapter ({t1-t0:.0f}s)", "raw": "", "elapsed_s": 0.0}
    title = ""
    if parsed:
        title = str(parsed.get("title", "")).strip()
    if not title:
        title = "Untitled chapter"
    if verbose:
        print(f"  [content] title [{t0:.0f},{t1:.0f}]: {title!r} ({dt:.1f}s)")
    return {"title": title, "raw": raw, "elapsed_s": round(dt, 2)}


# --- main entrypoint ------------------------------------------------------
def process_chapters(chapter_segments: list[dict], video: Path,
                       video_id: str, *,
                       verbose: bool = True) -> list[dict]:
    """Take a list of chapter placeholder segments and return chapter
    segments with proper subdivisions + VLM-generated titles."""
    if not chapter_segments:
        return []

    transcript = get_transcript(video_id)

    out_segs: list[dict] = []
    for ch in chapter_segments:
        parts = subdivide_chapter(ch["start"], ch["end"], video_id,
                                    transcript, verbose=verbose)
        for (a, b) in parts:
            t = generate_title(video, a, b, transcript, verbose=verbose)
            out_segs.append({
                "start": round(a, 3),
                "end": round(b, 3),
                "category": "core-content",
                "type": "chapter",
                "title": t["title"],
                "confidence": 0.7,   # fixed per PLAN
            })
    return out_segs


if __name__ == "__main__":
    import argparse, json
    logging.basicConfig(level=logging.INFO,
                         format="%(asctime)s %(levelname)s %(name)s: %(message)s")
    ap = argparse.ArgumentParser()
    ap.add_argument("video_id")
    args = ap.parse_args()
    video = REPO.parent / "Project Material" / "videos_with_ads" / f"{args.video_id}.mp4"
    # Demo: title the entire video as a single chapter
    transcript = get_transcript(args.video_id)
    import subprocess as sp, json as _json
    dur = float(_json.loads(sp.run(
        ["ffprobe", "-v", "error", "-show_entries", "format=duration",
         "-of", "json", str(video)], capture_output=True, text=True
    ).stdout)["format"]["duration"])
    parts = subdivide_chapter(0.0, dur, args.video_id, transcript)
    for (a, b) in parts:
        t = generate_title(video, a, b, transcript)
        print(f"[{a:.0f},{b:.0f}] ({b-a:.0f}s): {t['title']}")
