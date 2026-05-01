"""ad_boundary_refine — expand v2's ad boundaries OUTWARD until the
content stops looking ad-like.

Motivation:
  v2.1's frame_match-refine snaps to dHash-discontinuity points. Real
  program→ad splices often have a fade transition; v2 then snaps INWARD to
  the first stable AD frame, missing the few seconds of fade. Symptom:
  predicted boundaries are systematically tighter than GT (start late, end
  early), with starts drifting more (intro fades > outro fades).

Approach (signal-only, no per-video tuning):
  Use v2's prediction as the seed for "this is definitely ad". Build an
  AD reference embedding from the safe interior of [start+5, start+15] (and
  [end-15, end-5]) and a PROGRAM reference embedding from [start-30,
  start-15] (and [end+15, end+30]). Then walk OUTWARD from v2's boundary
  one step at a time; while the local embedding is more similar to the AD
  reference than to the PROGRAM reference (with a small margin), the
  boundary expands. The walk stops at the first sample that flips back to
  program-like content.

  Both CLIP image and CLAP audio embeddings are used; their similarity
  margins are summed. This single-walk algorithm doesn't have a peak-vs-
  edge ambiguity, and can't shrink the boundary inward (only expand). It
  has no per-video knobs; the only tuneable is MARGIN_THRESH (default 0).
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO))

from analyzer_v3.config import CLIP_EMB_CACHE_DIR, CLAP_EMB_CACHE_DIR


# Tunables (signal-driven, not per-video)
SEARCH_OUTWARD_S = 15.0       # how far outward to walk (seconds)
STEP_S = 0.5                  # walk step
LOCAL_WINDOW_S = 1.5          # ± window for local embedding mean
PROG_REF_GAP_S = 15.0         # program reference window starts this far
                              # outside the ad
PROG_REF_LEN_S = 15.0         # program reference window length
AD_REF_GAP_S = 5.0            # ad reference window starts this far inside
                              # the ad (skip near-boundary fade)
AD_REF_LEN_S = 10.0           # ad reference window length
MARGIN_THRESH = 0.0           # require ad_sim - prog_sim ≥ this to expand
                              # (0 = "tied or more ad-like"; covers fade
                              # regions that are between program and ad)
MAX_CONSECUTIVE_MISSES = 4    # span small dips during multi-second fades


# --- cache loaders --------------------------------------------------------
def _load_clip(video_id: str):
    p = CLIP_EMB_CACHE_DIR / f"clip_img_emb_{video_id}.npz"
    if not p.exists():
        return None, None
    d = np.load(p)
    return d["emb"].astype(np.float32), d["ts"].astype(np.float32)


def _load_clap(video_id: str):
    p = CLAP_EMB_CACHE_DIR / f"clap_emb_{video_id}.npz"
    if not p.exists():
        return None, None
    d = np.load(p)
    starts = d["starts_s"].astype(np.float32)
    centers = starts + float(d["window_s"]) / 2.0
    return d["emb"].astype(np.float32), centers


def _mean_emb(emb, ts, t0: float, t1: float):
    if emb is None:
        return None
    mask = (ts >= t0) & (ts < t1)
    if not mask.any():
        return None
    v = emb[mask].mean(axis=0)
    n = float(np.linalg.norm(v))
    if n < 1e-9:
        return None
    return v / n


def _cos(a, b) -> float | None:
    if a is None or b is None:
        return None
    return float(a @ b)


def _ad_minus_prog_margin(t: float, *, half_window: float,
                            clip_ad, clip_prog, clap_ad, clap_prog,
                            clip_emb, clip_ts, clap_emb, clap_ts) -> float | None:
    """Average of (cos(local, ad_ref) − cos(local, prog_ref)) across CLIP+CLAP.
    Returns None if neither modality has data at t."""
    contributions = []
    local_clip = _mean_emb(clip_emb, clip_ts,
                             t - half_window, t + half_window)
    if local_clip is not None and clip_ad is not None and clip_prog is not None:
        contributions.append(_cos(local_clip, clip_ad)
                             - _cos(local_clip, clip_prog))
    local_clap = _mean_emb(clap_emb, clap_ts,
                             t - half_window, t + half_window)
    if local_clap is not None and clap_ad is not None and clap_prog is not None:
        contributions.append(_cos(local_clap, clap_ad)
                             - _cos(local_clap, clap_prog))
    if not contributions:
        return None
    return sum(contributions) / len(contributions)


def _walk_outward(seed_t: float, *,
                    direction: int,    # -1 for start (walk back), +1 for end
                    bound_low: float, bound_high: float,
                    clip_ad, clip_prog, clap_ad, clap_prog,
                    clip_emb, clip_ts, clap_emb, clap_ts) -> float:
    """Walk outward from seed_t in `direction`, expanding while local
    content remains more ad-like than program-like (margin ≥ MARGIN_THRESH).
    Returns the new boundary (≤ seed_t for start, ≥ seed_t for end)."""
    new_t = seed_t
    delta = 0.0
    consecutive_misses = 0
    while True:
        delta += STEP_S
        if delta > SEARCH_OUTWARD_S:
            break
        t = seed_t + direction * delta
        if t < bound_low or t > bound_high:
            break
        margin = _ad_minus_prog_margin(
            t, half_window=LOCAL_WINDOW_S,
            clip_ad=clip_ad, clip_prog=clip_prog,
            clap_ad=clap_ad, clap_prog=clap_prog,
            clip_emb=clip_emb, clip_ts=clip_ts,
            clap_emb=clap_emb, clap_ts=clap_ts,
        )
        if margin is None:
            continue
        if margin >= MARGIN_THRESH:
            new_t = t
            consecutive_misses = 0
        else:
            # Tolerate brief dips during the fade so we don't bail out at
            # the first slightly-program-like frame inside the transition.
            consecutive_misses += 1
            if consecutive_misses >= MAX_CONSECUTIVE_MISSES:
                break
    return new_t


# --- public API -----------------------------------------------------------
def refine_ad(start: float, end: float, video_id: str, *,
                video_duration: float | None = None,
                verbose: bool = True) -> tuple[float, float]:
    clip_emb, clip_ts = _load_clip(video_id)
    clap_emb, clap_ts = _load_clap(video_id)
    if clip_emb is None and clap_emb is None:
        return start, end

    duration = video_duration or float(max(
        clip_ts[-1] if clip_ts is not None else 0.0,
        clap_ts[-1] if clap_ts is not None else 0.0,
    ))

    # Build references — skip the near-boundary fade region on the ad side
    ad_inner_start = start + AD_REF_GAP_S
    ad_inner_end = min(end, ad_inner_start + AD_REF_LEN_S)
    if ad_inner_end <= ad_inner_start:
        ad_inner_end = end
        ad_inner_start = max(start, end - AD_REF_LEN_S)

    clip_ad = _mean_emb(clip_emb, clip_ts, ad_inner_start, ad_inner_end)
    clap_ad = _mean_emb(clap_emb, clap_ts, ad_inner_start, ad_inner_end)

    # Program reference for START side: well before the ad
    prog_s_end = max(0.0, start - PROG_REF_GAP_S)
    prog_s_start = max(0.0, prog_s_end - PROG_REF_LEN_S)
    clip_prog_s = _mean_emb(clip_emb, clip_ts, prog_s_start, prog_s_end)
    clap_prog_s = _mean_emb(clap_emb, clap_ts, prog_s_start, prog_s_end)

    # Program reference for END side: well after the ad
    prog_e_start = min(duration, end + PROG_REF_GAP_S)
    prog_e_end = min(duration, prog_e_start + PROG_REF_LEN_S)
    clip_prog_e = _mean_emb(clip_emb, clip_ts, prog_e_start, prog_e_end)
    clap_prog_e = _mean_emb(clap_emb, clap_ts, prog_e_start, prog_e_end)

    # Walk start outward (direction = -1)
    new_start = start
    if clip_prog_s is not None or clap_prog_s is not None:
        new_start = _walk_outward(
            start, direction=-1, bound_low=0.0, bound_high=end,
            clip_ad=clip_ad, clip_prog=clip_prog_s,
            clap_ad=clap_ad, clap_prog=clap_prog_s,
            clip_emb=clip_emb, clip_ts=clip_ts,
            clap_emb=clap_emb, clap_ts=clap_ts,
        )

    # Walk end outward (direction = +1)
    new_end = end
    if clip_prog_e is not None or clap_prog_e is not None:
        new_end = _walk_outward(
            end, direction=+1, bound_low=new_start, bound_high=duration,
            clip_ad=clip_ad, clip_prog=clip_prog_e,
            clap_ad=clap_ad, clap_prog=clap_prog_e,
            clip_emb=clip_emb, clip_ts=clip_ts,
            clap_emb=clap_emb, clap_ts=clap_ts,
        )

    if verbose and (abs(new_start - start) > 0.01
                     or abs(new_end - end) > 0.01):
        print(f"    [refine] [{start:.2f},{end:.2f}] → "
              f"[{new_start:.2f},{new_end:.2f}] "
              f"(Δstart {new_start-start:+.2f}s, Δend {new_end-end:+.2f}s)")
    return new_start, new_end


def refine_all(ads: list[dict], video_id: str, *,
                 video_duration: float | None = None,
                 verbose: bool = True) -> list[dict]:
    if not ads:
        return ads
    if verbose:
        print(f"  [ad_refine] expanding {len(ads)} ad boundary/ies via "
              f"CLIP+CLAP outward walk")
    for a in ads:
        s, e = refine_ad(float(a["start"]), float(a["end"]), video_id,
                          video_duration=video_duration, verbose=verbose)
        a["start"] = round(s, 3)
        a["end"] = round(e, 3)
    return ads


if __name__ == "__main__":
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("video_id")
    ap.add_argument("--start", type=float, required=True)
    ap.add_argument("--end", type=float, required=True)
    args = ap.parse_args()
    s, e = refine_ad(args.start, args.end, args.video_id)
    print(f"\nrefined: [{s:.2f}, {e:.2f}]")
