"""Stage 2b/2c — VLM adjudicator on each Stage-1 candidate.

Same prompt for both buckets:
  - decision='ad'  → verify (drop FPs)
  - decision='sub' → rescue (promote FNs)

Per-candidate flow:
  ffmpeg-slice  → VLM (system + clip + user) → parse → keep/drop.
"""
from __future__ import annotations
import json
import logging
import subprocess
import time
from dataclasses import dataclass, asdict
from pathlib import Path

from .asr import get_transcript
from .config import Stage2Config
from .prompts import ADJUDICATOR_PROMPT
from .stage1 import Candidate
from .vlm import call_vlm_video

logger = logging.getLogger(__name__)


@dataclass
class Verdict:
    candidate: dict           # the Stage1 Candidate as dict
    is_ad: bool
    ad_confidence: float
    brand_hint: str
    reason: str
    raw: str
    gen_seconds: float

    def to_dict(self) -> dict:
        return asdict(self)


def _slice_clip(video_path: str, start: float, end: float, pad: float,
                duration: float, dst: Path) -> tuple[float, float]:
    cs = max(0.0, start - pad)
    ce = min(duration, end + pad)
    dst.parent.mkdir(parents=True, exist_ok=True)
    subprocess.run(
        [
            "ffmpeg", "-y",
            "-ss", f"{cs:.3f}", "-to", f"{ce:.3f}",
            "-i", video_path,
            "-c:v", "libx264", "-preset", "ultrafast", "-crf", "28",
            "-an", str(dst),
        ],
        capture_output=True, check=True, timeout=120,
    )
    return cs, ce


def _format_evidence(c: Candidate) -> str:
    contrib_pairs = sorted(c.contributions.items(),
                            key=lambda kv: kv[1], reverse=True)
    contrib_str = ", ".join(f"{k}={v:.2f}" for k, v in contrib_pairs[:6])
    return (
        f"  decision_bucket : {c.decision} "
        f"(margin={c.margin:.3f}, prog={c.prog:.3f}, "
        f"fused={c.fused:.3f}, combined={c.combined:.3f})\n"
        f"  signals (top 6): {contrib_str}\n"
        f"  duration        : {c.duration:.1f}s"
    )


def _transcript_slice(video_id: str, start: float, end: float) -> str:
    try:
        transcript = get_transcript(video_id)
    except Exception:
        return "(no transcript available)"
    lines = []
    for s in transcript.get("segments", []):
        if s["end"] > start and s["start"] < end and not s.get("hallucination"):
            lines.append(f"[{s['start']:.1f}s] {s['text'].strip()}")
    if not lines:
        for g in transcript.get("asr_gaps", []):
            if g["end"] > start and g["start"] < end:
                return (f"(no speech — ASR gap "
                        f"{g['start']:.1f}s-{g['end']:.1f}s)")
        return "(no speech in this region)"
    return "\n".join(lines[:30])


def adjudicate_candidates(
    video_path: str, video_id: str, duration: float,
    candidates: list[Candidate], overview_block: str,
    run_dir_path: Path, cfg: Stage2Config,
) -> list[Verdict]:
    """Run the per-candidate adjudicator. Returns Verdict per candidate."""
    # Apply per-video budget cap (rank by combined score, take top-K)
    if len(candidates) > cfg.per_video_call_cap:
        candidates = sorted(candidates, key=lambda c: c.combined,
                             reverse=True)[:cfg.per_video_call_cap]
        logger.info(
            f"[adjud] {video_id}: capped to {cfg.per_video_call_cap} candidates"
        )

    slices_dir = run_dir_path / "slices"
    verdicts: list[Verdict] = []
    for i, c in enumerate(candidates):
        slice_path = slices_dir / f"cand_{i:03d}.mp4"
        try:
            cs, ce = _slice_clip(
                video_path, c.start, c.end, cfg.candidate_pad_seconds,
                duration, slice_path,
            )
        except subprocess.CalledProcessError as e:
            logger.warning(
                f"[adjud] {video_id} cand {i}: ffmpeg failed: {e.stderr[:200]}"
            )
            continue

        evidence = _format_evidence(c)
        transcript = _transcript_slice(video_id, c.start, c.end)
        system_msg = ADJUDICATOR_PROMPT.format(
            overview_block=overview_block or "  (no overview available)",
            evidence_block=evidence,
            transcript_block=transcript,
        )
        user_text = (
            f"Clip absolute time range: {cs:.1f}-{ce:.1f}s "
            f"(candidate {c.start:.1f}-{c.end:.1f}s ± "
            f"{cfg.candidate_pad_seconds}s pad).\n"
            f"Output JSON only."
        )

        t0 = time.time()
        parsed, raw, gen_dt, _ = call_vlm_video(
            system_prompt=system_msg, user_text=user_text,
            video_path=slice_path,
            max_pixels=cfg.candidate_clip_max_pixels,
            fps=cfg.candidate_clip_fps,
            max_tokens=cfg.max_tokens_verdict,
        )
        if parsed is None:
            logger.warning(
                f"[adjud] {video_id} cand {i} parse fail; raw={raw[:120]!r}")
            parsed = {"is_ad": False, "ad_confidence": 0.0,
                      "brand_hint": "", "reason": "(parse error)"}

        is_ad = bool(parsed.get("is_ad", False))
        conf = float(parsed.get("ad_confidence", 0.0) or 0.0)
        brand = str(parsed.get("brand_hint", "") or "")
        reason = str(parsed.get("reason", "") or "")[:200]

        verdicts.append(Verdict(
            candidate=c.to_dict(),
            is_ad=is_ad, ad_confidence=conf,
            brand_hint=brand, reason=reason,
            raw=raw, gen_seconds=round(gen_dt, 2),
        ))
        kept = "KEEP" if (is_ad and conf >= cfg.keep_threshold) else "DROP"
        logger.info(
            f"[adjud] {video_id} cand {i:02d} [{c.start:.0f}-{c.end:.0f}] "
            f"({c.decision:>3}) → {kept}  conf={conf:.2f}  "
            f"brand={brand[:30]!r}  {time.time() - t0:.1f}s"
        )

    out_path = run_dir_path / "verdicts.json"
    out_path.write_text(json.dumps([v.to_dict() for v in verdicts],
                                     indent=2, ensure_ascii=False))
    return verdicts


# Generic non-ad categories the VLM names in its `reason` field. When the
# VLM cites one of these, it is correctly identifying structural non-ad
# content (credits, channel intros, watermarks). The rescue paths below
# refuse to override the VLM in these cases — the VLM is right and the
# signals (which can spike on the same content for unrelated reasons) are
# wrong. Keywords are generic categories used across all videos, not
# dev-set phrases.
STRUCTURAL_NON_AD_VLM_REASONS = (
    # Closing / opening structural sequences
    "credit",       # closing credits, production credits, opening credits
    "intro",        # intro / opening intro / show intro
    "outro",
    "title card", "title sequence", "title screen",
    "production logo", "show open", "end card",
    "thank you slate", "thank-you slate",
    "watermark", "channel logo", "host logo",
    # When the VLM cites topic-level match it has decided the segment is
    # part of the host's main subject, not an inserted ad. (Empirically
    # validated on dev: present only in confirmed-non-ad VLM responses.)
    "topic keyword", "topic keywords",
    "host video's topic", "host video's main topic",
)
# Deliberately NOT included: "matches host" / "matches the host video's
# style". Those are the visual-style hallucinations the novelty rescue is
# designed to override (real ad disguised as host content).


def filter_kept_ads(verdicts: list[Verdict],
                     cfg: Stage2Config) -> list[Verdict]:
    """Two independent ad reviewers, OR-vote, with VLM structural veto.

    Reviewer architecture (NOT a "primary VLM + rescue patches" design):

      VLM reviewer
        └─ Has the VLM, given the slice + overview, said "yes this is an
           ad" with confidence ≥ keep_threshold? (one yes/no vote)

      Signal reviewer
        └─ Have the per-video signals (scene_cuts, novelty, audio_loudness,
           ...) given enough independent evidence to call this an ad?
           (4 signal-based sub-tests, OR-combined; each catches a
           different failure mode; see _signal_reviewer_votes_ad below)

    Final decision per candidate:
      KEEP if VLM_reviewer == YES OR Signal_reviewer == YES.
      DROP otherwise.

    Structural veto:
      When VLM's reason cites a generic non-ad category (credit / intro /
      outro / title card / topic-keyword match), the Signal reviewer's
      signal-based sub-tests are SUPPRESSED. The VLM-reviewer's positive
      vote and the dec='ad' fallback are unaffected (VLM is consistent
      with itself there).

    Why this scales: as test data grows, the Signal reviewer's thresholds
    can be tuned more reliably (fewer overfit artifacts). As VLMs improve,
    the VLM reviewer's vote becomes more reliable. The two-reviewer OR
    means improvements on either side directly improve the system.

    A second veto (V_host_keyword_hallucination) lives downstream in
    `detectors/ads.py:_drop_host_keyword_hallucinations` — it demotes a
    VLM-reviewer YES vote when brand_hint cites an overview topic_keyword
    AND clip_novelty is weak (likely VLM hallucinating host content as ad).
    """
    kept: list[Verdict] = []
    for v in verdicts:
        if _vlm_reviewer_votes_ad(v, cfg) or _signal_reviewer_votes_ad(v, cfg):
            kept.append(v)
    return kept


# ─── Reviewers ──────────────────────────────────────────────────────────

def _vlm_reviewer_votes_ad(v: Verdict, cfg: Stage2Config) -> bool:
    """VLM reviewer: did the VLM directly call this an ad with confidence?"""
    return v.is_ad and v.ad_confidence >= cfg.keep_threshold


UNIFIED_SIGNAL_THRESHOLD = 4.7  # LOO-CV optimum, May 2026, 8 dev videos
                                # 7/8 folds picked T*=4.7; 1 fold picked 4.1.
                                # Generalization gap (in-sample - LOO) = +0.02.


SIGNAL_SCORE_DURATION_REF = 25.0   # duration in seconds at which the
                                    # duration term contributes 1.0
SIGNAL_SCORE_TERM_CAP = 1.5         # per-term cap; prevents any single
                                    # signal from running away with the score


def _signal_score(contrib: dict, duration: float, dec: str,
                   cfg: Stage2Config) -> float:
    """Unified signal evidence score in [0, ~7]. Sum of 5 normalized terms,
    each capped at SIGNAL_SCORE_TERM_CAP so no single signal dominates:

      clip_novelty / fix_d_novelty_min          — visual distinctness
      clap_novelty / fix_d_novelty_min          — audio distinctness
      (scene_cuts + clap_audio) / sub_rescue_score_threshold
                                                  — fused traditional signals
      duration / SIGNAL_SCORE_DURATION_REF      — duration heft
      +1 if dec=='ad'                            — Stage 1 favored ad

    Threshold `UNIFIED_SIGNAL_THRESHOLD` was selected by LOO-CV on dev:
    stable across folds (7/8 folds picked T*=4.7), generalization gap
    < 3% from in-sample to LOO, full-pipeline F1 byte-identical to the
    prior OR-of-3-sub-tests design.
    """
    cn = float(contrib.get("clip_novelty", 0.0))
    kn = float(contrib.get("clap_novelty", 0.0))
    sc = float(contrib.get("scene_cuts", 0.0))
    ca = float(contrib.get("clap_audio", 0.0))
    cap = SIGNAL_SCORE_TERM_CAP
    return (min(cn / cfg.fix_d_novelty_min, cap)
            + min(kn / cfg.fix_d_novelty_min, cap)
            + min((sc + ca) / cfg.sub_rescue_score_threshold, cap)
            + min(duration / SIGNAL_SCORE_DURATION_REF, cap)
            + (1.0 if dec == "ad" else 0.0))


def _signal_reviewer_votes_ad(v: Verdict, cfg: Stage2Config) -> bool:
    """Signal reviewer: do the per-video signals back an ad call?

    Two ways to vote yes:

      (A) `dec='ad'` bucket + VLM gave no specific brand_hint
          ("I dunno" — Stage 1 already strongly suggested ad, don't let
          the VLM's silence drop a strong-signal candidate). Not
          suppressed by structural veto — VLM is silent, no claim to
          override.

      (B) Unified signal score >= UNIFIED_SIGNAL_THRESHOLD
          (5-term sum, see `_signal_score`). Suppressed by structural-
          non-ad veto: when the VLM cites a generic non-ad category
          (credit / intro / outro / title card / topic-keyword match),
          we trust it over signals.

    Replaced the prior OR-of-3-sub-tests design (`_dual_novelty_selector`,
    `_multi_signal_selector`, `_near_miss_combined_selector`) after LOO-CV
    showed the unified score generalizes equally well (gap < 3%) with one
    threshold instead of three sets of conjunction thresholds.
    """
    c = v.candidate
    dec = c.get("decision", "sub")
    contrib = c.get("contributions") or {}
    duration = float(c.get("duration", 0.0))

    # (A) VLM uncertain on strong-signal candidate
    if dec == "ad" and not v.brand_hint.strip():
        return True

    # (B) Unified signal score, gated by structural veto
    if _vlm_cited_structural_non_ad(v.reason):
        return False
    return _signal_score(contrib, duration, dec, cfg) >= UNIFIED_SIGNAL_THRESHOLD


# ─── Helpers ────────────────────────────────────────────────────────────

def _vlm_cited_structural_non_ad(reason: str) -> bool:
    """True if VLM's reason names a generic non-ad category (credit/intro/...).
    When the VLM is THIS specific, we trust it over signal evidence — used
    by `_signal_reviewer_votes_ad` to suppress the signal-score path."""
    reason_lc = (reason or "").lower()
    return any(kw in reason_lc for kw in STRUCTURAL_NON_AD_VLM_REASONS)
