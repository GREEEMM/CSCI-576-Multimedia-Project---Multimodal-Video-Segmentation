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


# Generic non-ad categories the VLM may identify in its `reason` field.
# When matched, Fix D refuses to rescue (we believe the VLM here — these
# categories are exactly the kind of judgment the VLM gets right).
NON_AD_REASON_KEYWORDS = (
    # Closing / opening structural sequences
    "credit",       # closing credits, production credits, opening credits
    "intro",        # intro / opening intro / show intro
    "outro",
    "title card", "title sequence", "title screen",
    "production logo", "show open", "end card",
    "thank you slate", "thank-you slate",
    "watermark", "channel logo", "host logo",
    # VLM's topic-match phrasing (it explicitly says "matching the host
    # video's TOPIC / topic keywords" when it's identifying program-content
    # by subject rather than by visual style). When VLM cites topic-level
    # match, it's much more reliable than when it cites only visual style.
    # (Empirically validated on dev: present in 2 confirmed-non-ad reasons,
    # absent in all confirmed-ad rescue reasons.)
    "topic keyword", "topic keywords",
    "host video's topic", "host video's main topic",
)
# We deliberately do NOT include "matches host" / "matches the host video's
# style" — those are exactly the VLM hallucinations Fix D was designed to
# override (real ad disguised as host content / wrong visual judgement).


def filter_kept_ads(verdicts: list[Verdict],
                     cfg: Stage2Config) -> list[Verdict]:
    """Route each verdict based on TS bucket + VLM response quality.

    Fix A (ad bucket): VLM's `is_ad=false` with empty `brand_hint` is an
    "I can't see anything specific" signal — observed wrong in 10/15
    dropped-TP cases. VLM's `is_ad=false` WITH a named brand_hint (host's
    logo / watermark / channel intro) is typically a legitimate FP filter.
    So:
      TS decision='ad': keep UNLESS VLM both says is_ad=false AND names a
      specific host element. Don't let VLM override TS on an "I dunno".

    Fix C (sub bucket rescue): VLM is the sole judge for sub by default,
    but it goes blind on style-mimicry ads (ad disguised as host content).
    Use TS multi-signal evidence (scene_cuts + clap_audio) as a
    second-opinion: if it's strong AND the candidate is long enough, keep
    even when VLM said is_ad=false. Threshold tuned on dev set so the
    rescue collects only candidates clearly above the FP-distribution gap.

    Fix D (novelty rescue, v3 addition): when the host video has an
    unusual visual / audio style (animation, lecture) the VLM
    systematically rejects ads as "matches host". The new clip_novelty +
    clap_novelty signals are video-adaptive — they ignore the host style
    entirely and ask "does this region look like the rest of THIS video?"
    If BOTH novelty signals are strong AND the candidate is long enough,
    rescue the candidate even when VLM rejected it. Acts on both the
    `ad` and `sub` buckets (Fix D supersedes A's "specific reason" trap
    only when novelty is strong).

    Fix D guard: VLM is **right** about non-ad categories like credits,
    intros, outros, title cards, channel watermarks. When VLM's reason
    explicitly identifies one of these categories (regardless of whether
    `brand_hint` is filled), we honor that and DON'T rescue — even if
    novelty is strong. This protects against false-positives from
    documentaries' closing credits sequences (high novelty due to
    text-overlay style) being misidentified as ads.
    """
    kept: list[Verdict] = []
    for v in verdicts:
        c = v.candidate
        dec = c.get("decision", "sub")
        vlm_confident_ad = v.is_ad and v.ad_confidence >= cfg.keep_threshold
        has_specific_reason = bool(v.brand_hint.strip())

        # Fix D — dual-novelty rescue (applies to both buckets)
        contrib = c.get("contributions") or {}
        clip_novelty = float(contrib.get("clip_novelty", 0.0))
        clap_novelty = float(contrib.get("clap_novelty", 0.0))
        duration = float(c.get("duration", 0.0))
        # Fix D guard: VLM reason naming a specific non-ad category overrides
        # rescue. Keywords are generic categories the VLM uses across all
        # videos, not test-set-specific.
        reason_lc = (v.reason or "").lower()
        vlm_specific_non_ad = any(
            kw in reason_lc for kw in NON_AD_REASON_KEYWORDS
        )
        novelty_rescue = (
            clip_novelty >= cfg.fix_d_novelty_min
            and clap_novelty >= cfg.fix_d_novelty_min
            and duration >= cfg.fix_d_min_duration
            and not vlm_specific_non_ad
        )

        if dec == "ad":
            # Fix A
            if v.is_ad or not has_specific_reason:
                kept.append(v)
            elif novelty_rescue:
                # Fix D overrides Fix A's "VLM with specific reason" drop —
                # if the novelty signals are unambiguous, the VLM's
                # "matches host" rejection is structurally wrong (e.g.
                # animation host, live-action ad).
                kept.append(v)
        elif dec == "sub":
            if vlm_confident_ad:
                kept.append(v)
                continue
            # Fix C — multi-signal rescue
            scene_score = float(contrib.get("scene_cuts", 0.0))
            clap_score = float(contrib.get("clap_audio", 0.0))
            evidence = scene_score + clap_score
            if (duration >= cfg.sub_rescue_min_duration
                    and evidence >= cfg.sub_rescue_score_threshold):
                kept.append(v)
                continue
            # Fix D — novelty rescue for sub bucket too
            if novelty_rescue:
                kept.append(v)
    return kept
