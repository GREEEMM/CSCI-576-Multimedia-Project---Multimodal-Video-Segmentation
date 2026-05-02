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
    """Decide which VLM verdicts to keep as ad predictions.

    Decision principles (3 lines, encoded in the table below):
      1. VLM says ad with high confidence  →  KEEP
         (unless VLM names a specific host element AND novelty is weak →
          treat as VLM hallucinating host content; that branch is in the
          downstream `_drop_host_keyword_hallucinations` filter.)
      2. VLM says not-ad                   →  DROP, unless rescue fires.
      3. Rescue fires when signals strongly disagree with VLM, AND the
         VLM did NOT cite a structural non-ad category (credits / intro /
         outro / title card / topic-match etc.). Three rescue paths
         differ only in WHICH signals count as "strongly disagreeing".

    Decision table (`dec` = TS-stage 1 routing bucket):

      | dec=ad branch (TS already strongly suggested ad)
      |---
      | VLM is_ad=True                                    →  KEEP   (trust agreement)
      | VLM is_ad=False, brand_hint=""                    →  KEEP   (VLM "I dunno", trust TS)
      | VLM is_ad=False, brand_hint=X (specific)          →  DROP   (VLM identified non-ad)
      |   …unless dual_novelty_rescue() fires              →  KEEP   (signals override hallucination)

      | dec=sub branch (TS uncertain, VLM is sole judge by default)
      |---
      | VLM is_ad=True (conf ≥ keep_threshold)            →  KEEP
      | VLM is_ad=False, multi_signal_rescue() fires       →  KEEP
      | VLM is_ad=False, near_miss_combined_rescue() fires →  KEEP   (multi-signal-just-misses-by-a-few-seconds case)
      | VLM is_ad=False, dual_novelty_rescue() fires       →  KEEP
      | otherwise                                         →  DROP

    See helper functions below for each rescue's signal criteria.
    """
    kept: list[Verdict] = []
    for v in verdicts:
        c = v.candidate
        dec = c.get("decision", "sub")
        contrib = c.get("contributions") or {}
        duration = float(c.get("duration", 0.0))

        vlm_confident_ad = v.is_ad and v.ad_confidence >= cfg.keep_threshold
        vlm_named_specific_non_ad = bool(v.brand_hint.strip())  # e.g. host's logo
        vlm_cited_structural_category = _vlm_cited_structural_non_ad(v.reason)

        # Rescue gates (each = "signals say ad strongly enough to override VLM").
        # All rescues refuse to fire when VLM cited a structural non-ad reason.
        can_rescue = not vlm_cited_structural_category
        dual_novelty_ok    = can_rescue and _dual_novelty_rescue(contrib, duration, cfg)
        multi_signal_ok    = can_rescue and _multi_signal_rescue(contrib, duration, cfg)
        near_miss_combo_ok = can_rescue and _near_miss_combined_rescue(contrib, duration, cfg)

        if dec == "ad":
            if v.is_ad or not vlm_named_specific_non_ad:
                kept.append(v)              # VLM agrees, OR "I dunno" → trust TS
            elif dual_novelty_ok:
                kept.append(v)              # signals override host-mimicry hallucination
        elif dec == "sub":
            if vlm_confident_ad or multi_signal_ok or near_miss_combo_ok or dual_novelty_ok:
                kept.append(v)
    return kept


# ─── Rescue gates ───────────────────────────────────────────────────────
# Each gate answers: "are signals strong enough to override the VLM's
# is_ad=False?" Different gates index different signal subsets so we can
# rescue different failure modes (style-mimicry ads / boundary-case ads /
# multi-evidence ads).

def _vlm_cited_structural_non_ad(reason: str) -> bool:
    """True if VLM's reason names a generic non-ad category (credit/intro/...).
    When the VLM is THIS specific, we trust it over any signal evidence."""
    reason_lc = (reason or "").lower()
    return any(kw in reason_lc for kw in STRUCTURAL_NON_AD_VLM_REASONS)


def _dual_novelty_rescue(contrib: dict, duration: float,
                          cfg: Stage2Config) -> bool:
    """Both clip_novelty and clap_novelty exceed video-adaptive threshold.

    Catches ads in style-mismatched hosts (animation/lecture) where the
    VLM rejects them as "matches host". Per-video novelty signals ignore
    host style — they only ask "is this region different from the rest
    of THIS specific video?"
    """
    return (float(contrib.get("clip_novelty", 0.0)) >= cfg.fix_d_novelty_min
            and float(contrib.get("clap_novelty", 0.0)) >= cfg.fix_d_novelty_min
            and duration >= cfg.fix_d_min_duration)


def _multi_signal_rescue(contrib: dict, duration: float,
                          cfg: Stage2Config) -> bool:
    """Strong fused signal evidence (scene_cuts + clap_audio) on a long
    candidate. The classic Stage-1 "many signals fired" pattern that the
    VLM blindly rejected because the ad mimicked host style."""
    evidence = (float(contrib.get("scene_cuts", 0.0))
                + float(contrib.get("clap_audio", 0.0)))
    return (duration >= cfg.sub_rescue_min_duration
            and evidence >= cfg.sub_rescue_score_threshold)


def _near_miss_combined_rescue(contrib: dict, duration: float,
                                 cfg: Stage2Config) -> bool:
    """Looser duration cutoff (25s vs 30s) than _multi_signal_rescue, but
    we additionally require novelty signals to confirm. Catches ads that
    just miss the multi-signal duration floor (e.g. 29.4s) when novelty
    independently agrees."""
    evidence = (float(contrib.get("scene_cuts", 0.0))
                + float(contrib.get("clap_audio", 0.0)))
    return (duration >= cfg.sub_rescue_combined_min_duration
            and evidence >= cfg.sub_rescue_score_threshold
            and float(contrib.get("clip_novelty", 0.0)) >= cfg.fix_d_novelty_min
            and float(contrib.get("clap_novelty", 0.0)) >= cfg.fix_d_novelty_min)
