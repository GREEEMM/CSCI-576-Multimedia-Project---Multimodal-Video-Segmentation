"""Layer 3b: Per-candidate VLM adjudicator.

For every candidate region produced by `candidates.generate_candidates`,
slice a short video clip (±pad seconds around the region) and ask the VLM:

  1. Is this an inserted advertisement?
  2. If not, what type of non-content or core-content is it?

The adjudicator replaces the previous stack of hand-tuned rules (speech
coverage thresholds, cut-density thresholds, brand-OCR vetoes, etc.).
All judgment lives in the VLM prompt now.

Output per candidate:
  {
    ...candidate fields...,
    "is_inserted_ad": bool,
    "ad_confidence": float,
    "category": "sponsorship|bumper|filler|recap|transition|chapter",
    "title": str,
    "reason": str,
  }
"""

import json
import logging
import re
import subprocess
import time
from pathlib import Path

import mlx.core as mx
from mlx_vlm.generate import generate
from mlx_vlm.video_generate import process_vision_info

logger = logging.getLogger(__name__)


PROMPT = """You are a video content classifier.

You will see a short clip extracted from a longer video, plus the signals our
analysis system detected in that clip. Judge whether the clip is:
  (a) an INSERTED ADVERTISEMENT — a commercial for a product/brand/service
      that is NOT part of the host video's main topic, OR
  (b) another kind of NON-CONTENT — bumper, filler, recap, or transition, OR
  (c) the MAIN content of the video (chapter).

Detected signals for THIS clip:
{evidence}

Transcript during this clip:
{transcript}

Host video context (use this to judge "off-topic"):
  {overview}

STRICT output — respond with ONLY this JSON object, no markdown, no prose:
{{
  "is_inserted_ad": <true|false>,
  "ad_confidence": <0.0-1.0>,
  "category": "<sponsorship|bumper|filler|recap|transition|chapter>",
  "title": "<short label, max 10 words>",
  "reason": "<one short sentence>"
}}

GUIDANCE:
  * is_inserted_ad = true when the clip is a commercial advertisement. Strong
    signals: visible product/brand logos that are NOT the host topic, price
    tags, "Use code …", promo URLs, product close-ups, TV-style jingles,
    real-world products embedded inside an animated/unrelated scene.

  * BRAND SCAN — before deciding, explicitly scan frames + OCR for any of
    these common consumer brands (this list is NOT exhaustive, but covers
    brands that frequently appear as inserted-ad overlays):
      Heinz, Pringles, Doritos, Lay's, Cheetos, Pepsi, Coca-Cola, Sprite,
      Fanta, Starbucks, Dunkin', McDonald's, Burger King, KFC, Subway,
      iPhone, Apple, iPad, Mac, Samsung, Google Pixel, Android, Sony,
      Xbox, PlayStation, Nintendo, Nike, Adidas, Puma, Under Armour,
      Dove, Nivea, L'Oreal, Bulgari, Gucci, Rolex, Tesla, Ford, Toyota,
      Honda, BMW, Audi, IKEA, Target, Walmart, Amazon, Shopify, Squarespace,
      NordVPN, ExpressVPN, HelloFresh, BetterHelp, Spotify, Netflix,
      Disney, Uber, Airbnb, Visa, MasterCard, PayPal.
    Also scan for trademarked slogans: "i'm lovin' it" (McDonald's), "Just
    Do It" (Nike), "Think Different" (Apple), "Share A Coke" (Coca-Cola),
    "For The Bold" (Doritos), "Once you pop, you can't stop" (Pringles),
    "IT GIVES YOU A PURPOSE" (McDonald's), "Body Confident Sport" (Dove).
    List each brand / slogan you see before applying the rule below.

  * OFF-TOPIC BRAND OVERRIDE — if the clip (or the evidence above) contains
    a brand / product / slogan that is NOT in the host's main_topic or
    topic_keywords, is_inserted_ad MUST be true regardless of:
      - absence of speech,
      - the brand appearing only as an overlay or watermark,
      - the clip being short,
      - the scene cutting rapidly.
    Examples: a McDonald's slogan overlay in a lecture on LLMs; a Coca-Cola
    logo overlay in a nature documentary; a Bulgari logo card inside a
    forest expedition film. These ARE inserted ads.

  * On-topic brand exception — if the brand DOES belong to the host topic
    (e.g. iPhone in an Apple keynote, Coca-Cola in a Coca-Cola history
    documentary, Samsung in a Samsung product review), is_inserted_ad=false
    and it is chapter content.

  * Trust the evidence — if the sources list includes `vlm_interval` with
    `sponsorship` category and high confidence, or a `brand_ocr` hit on a
    known product brand, that is strong evidence. Do not overrule it unless
    the visible content in the clip clearly contradicts it.

  * A clip inside an animated movie that suddenly shows a real-world product
    (e.g. a bag of Doritos in a supermarket) is an INSERTED AD even if the
    surrounding movie is cartoon.

  * Rapid cuts ALONE are NOT ads — action scenes in movies also cut fast.
    Only flag as ad when rapid cuts combine with brand/product imagery, or
    when visuals clearly deviate from the host topic.

  * Transcript mentions of a brand do NOT make the clip on-topic. Example:
    a TED talk that says "imagine a bag of Lay's chips" while the Lay's
    commercial is playing is still a Lay's insertion — judge by the visuals
    and OCR, not by the speaker quoting the brand.

  * bumper   = channel intro/outro card (e.g. "TED" logo card).
    transition = brief logo wipe / fade / black frame (< 6s usually).
    recap    = summary of previously-shown content.
    filler   = dead air / interstitial / loading card / silent graphic
               that's NOT a commercial.
  * chapter  = this is the video's main topic. DO NOT flag as ad.
  * When truly uncertain between chapter and non-content, prefer chapter with
    low ad_confidence.
  * If is_inserted_ad=true, category MUST be "sponsorship".
"""


# ─────────────────────────────────────────────────────────────────────────────
#  Helpers
# ─────────────────────────────────────────────────────────────────────────────

def _parse_json(text: str) -> dict | None:
    cleaned = re.sub(r"```(?:json)?\s*", "", text)
    cleaned = re.sub(r"```\s*$", "", cleaned).strip()
    # Try direct
    try:
        result = json.loads(cleaned)
        if isinstance(result, dict):
            return result
    except json.JSONDecodeError:
        pass
    # Try extracting first {...}
    m = re.search(r"\{[\s\S]*\}", cleaned)
    if m:
        try:
            result = json.loads(m.group())
            if isinstance(result, dict):
                return result
        except json.JSONDecodeError:
            pass
    return None


def _format_evidence(sources: list[dict]) -> str:
    if not sources:
        return "(no signals)"
    lines = []
    for src in sources:
        t = src.get("type", "?")
        rest = {k: v for k, v in src.items() if k != "type"}
        if rest:
            lines.append(f"  - {t}: {json.dumps(rest, ensure_ascii=False)}")
        else:
            lines.append(f"  - {t}")
    return "\n".join(lines)


def _transcript_slice(transcript: dict, start: float, end: float) -> str:
    lines = []
    for seg in transcript.get("segments", []):
        if seg["end"] > start and seg["start"] < end:
            prefix = "[HALLUCINATION] " if seg.get("hallucination") else ""
            lines.append(f"[{seg['start']:.1f}s] {prefix}{seg['text'].strip()}")
    if lines:
        return "\n".join(lines)
    for g in transcript.get("asr_gaps", []):
        if g["end"] > start and g["start"] < end:
            return f"(no speech — ASR gap {g['start']:.1f}s-{g['end']:.1f}s)"
    return "(no speech in this region)"


def _overview_context(overview: dict | None) -> str:
    """Format overview for adjudicator prompt.

    Keys follow video_overview.py schema: main_topic, main_speakers, video_type,
    visual_style, expected_non_content, topic_keywords.
    """
    if not overview:
        return "(no overview available)"
    parts = []
    if overview.get("video_type"):
        parts.append(f"video_type={overview['video_type']}")
    if overview.get("main_topic"):
        parts.append(f"main_topic={overview['main_topic']}")
    if overview.get("main_speakers"):
        parts.append(f"speakers={overview['main_speakers']}")
    if overview.get("visual_style"):
        parts.append(f"visual_style={overview['visual_style']}")
    if overview.get("topic_keywords"):
        kw = ", ".join(overview["topic_keywords"][:10])
        parts.append(f"topic_keywords=[{kw}]")
    if overview.get("expected_non_content"):
        enc = "; ".join(overview["expected_non_content"][:4])
        parts.append(f"expected_non_content=[{enc}]")
    return "\n  ".join(parts) if parts else "(no overview available)"


def _slice_video(
    src_path: str,
    start: float,
    end: float,
    dst_path: str,
    pad: float = 3.0,
    video_duration: float | None = None,
) -> tuple[float, float]:
    """Frame-accurate clip of [start-pad, end+pad].

    Uses `-ss` before `-i` (fast seek to nearest keyframe) combined with
    re-encoding — modern ffmpeg then discards frames until the exact
    requested timestamp, so the output starts at `cs` frame-accurately.
    Using `-c copy` here would snap to the keyframe and silently drift
    the clip by up to a few seconds, which matters for 8 s refine windows.
    Audio is dropped (`-an`) since the VLM never reads it.
    """
    cs = max(0.0, start - pad)
    ce = end + pad
    if video_duration is not None:
        ce = min(video_duration, ce)
    cmd = [
        "ffmpeg", "-y",
        "-ss", f"{cs:.3f}", "-to", f"{ce:.3f}",
        "-i", src_path,
        "-c:v", "libx264", "-preset", "ultrafast", "-crf", "28",
        "-an",
        dst_path,
    ]
    subprocess.run(cmd, capture_output=True, check=True, timeout=120)
    return cs, ce


# ─────────────────────────────────────────────────────────────────────────────
#  Boundary refinement (pass 2 — only for confirmed ads)
# ─────────────────────────────────────────────────────────────────────────────

REFINE_PROMPT = """You will see a short clip extracted from a larger video. An ADVERTISEMENT was detected nearby:

  Ad name   : "{ad_title}"
  Category  : {ad_category}

Is THIS SPECIFIC clip part of that advertisement, or is it the surrounding MAIN CONTENT of the host video?

Host video topic: {topic}
Host topic keywords: [{topic_keywords}]

Respond with ONLY this JSON — no markdown, no prose:
{{
  "inside_ad": <true|false>,
  "confidence": <0.0-1.0>,
  "reason": "<one short sentence>"
}}

STRICT GUIDANCE:
  * inside_ad=true when this clip shows ad content: the advertised
    product/brand, ad jingle, ad-style cinematography, or visuals that
    clearly deviate from the host's topic keywords. A short silent
    interstitial WITHIN the ad (e.g. dialogue filler between two branded
    shots) is still inside_ad=true.

  * inside_ad=false when this clip clearly returns to the host video's
    main topic content — for example, the speaker discussing the lecture
    subject, normal documentary footage matching the topic keywords, or
    the movie's own characters in a plot-relevant scene WITHOUT the ad's
    brand / product / slogan visible.

  * We want the TIGHT boundary of the ad. If this clip shows a
    fade/transition where the ad is entering or leaving, choose the side
    that is more obvious:
      - mostly-ad content → true
      - mostly-main content → false

  * HOST-BRAND CONTAMINATION RULE — if the advertised brand uses
    characters/elements that ALSO belong to the host video (e.g. a Doritos
    ad that features Minions when the host video is the Minions movie),
    do NOT mark inside_ad=true merely because those characters appear.
    Require the ad's own brand/product/slogan to be visible in this clip,
    OR the clip must be visually continuous with nearby branded windows
    (no clear scene change back to host topic).

  * ASR transcript, if shown below, is trustworthy — if the speaker is
    talking about the host's main topic in this clip, it is NOT ad.
"""


def _eval_refine_window(
    model,
    processor,
    video_path: str,
    ws: float,
    we: float,
    transcript: dict,
    prompt: str,
    slice_path: str,
    video_duration: float,
    max_tokens: int = 120,
) -> dict:
    """Slice a short clip and ask the VLM whether this window is inside the ad."""
    try:
        _slice_video(
            video_path, ws, we, slice_path,
            pad=0.3, video_duration=video_duration,
        )
    except subprocess.CalledProcessError as exc:
        logger.warning(
            "refine slice ffmpeg failed [%.1f-%.1f] rc=%s: %s",
            ws, we, exc.returncode,
            (exc.stderr or b"").decode(errors="replace")[:300],
        )
        return {"start": ws, "end": we, "inside": None,
                "confidence": 0.0, "reason": "slice_failed"}
    except subprocess.TimeoutExpired:
        logger.warning("refine slice ffmpeg timed out [%.1f-%.1f]", ws, we)
        return {"start": ws, "end": we, "inside": None,
                "confidence": 0.0, "reason": "slice_timeout"}

    tr_lines = []
    for seg in transcript.get("segments", []):
        if seg["end"] > ws and seg["start"] < we and not seg.get("hallucination"):
            tr_lines.append(f"[{seg['start']:.1f}s] {seg['text'].strip()}")
    tr_block = "\n".join(tr_lines) if tr_lines else "(no speech)"

    messages = [
        {"role": "system", "content": [{"type": "text", "text": prompt}]},
        {
            "role": "user",
            "content": [
                {"type": "video", "video": slice_path,
                 "max_pixels": 320 * 320, "fps": 1.5},
                {"type": "text", "text": (
                    f"Clip time: {ws:.1f}-{we:.1f}s.\n"
                    f"Transcript in this clip:\n{tr_block}\n\n"
                    f"JSON only."
                )},
            ],
        },
    ]

    text = processor.apply_chat_template(
        messages, tokenize=False, add_generation_prompt=True
    )
    image_inputs, video_inputs, _ = process_vision_info(
        messages, return_video_kwargs=True
    )
    inputs = processor(
        text=[text], images=image_inputs, videos=video_inputs,
        padding=True, return_tensors="pt",
    )
    pv = inputs.get("pixel_values_videos", inputs.get("pixel_values"))
    if pv is None:
        return {"start": round(ws, 2), "end": round(we, 2), "inside": None,
                "confidence": 0.0, "reason": "empty_video_tensor"}
    kwargs = {
        "input_ids": mx.array(inputs["input_ids"]),
        "pixel_values": mx.array(pv),
        "mask": mx.array(inputs["attention_mask"]),
    }
    if inputs.get("video_grid_thw") is not None:
        kwargs["video_grid_thw"] = mx.array(inputs["video_grid_thw"])
    kwargs["video"] = [slice_path]

    result = generate(
        model, processor, prompt=text,
        max_tokens=max_tokens, verbose=False, **kwargs,
    )
    parsed = _parse_json(result.text) or {}
    return {
        "start": round(ws, 2),
        "end": round(we, 2),
        "inside": bool(parsed.get("inside_ad", False)),
        "confidence": float(parsed.get("confidence", 0.5) or 0.0),
        "reason": str(parsed.get("reason", "") or "")[:80],
    }


def _refine_ad_boundary(
    model,
    processor,
    video_path: str,
    verdict: dict,
    transcript: dict,
    overview: dict | None,
    slice_dir: str,
    video_duration: float,
    window_sec: float = 8.0,
    step_sec: float = 4.0,
    pad_sec: float = 15.0,
    expand_step: float = 32.0,
    max_expansions_per_side: int = 2,
    early_stop_false_conf: float = 0.85,
    min_refined_duration: float = 5.0,
    max_tokens: int = 120,
) -> tuple[float, float, list[dict]]:
    """Slide short windows over a search range around the ad and ask the VLM
    whether each window is inside the ad. Iteratively EXPANDS the search range
    when True windows touch the current edge — this rescues ads whose
    adjudicator verdict was based on a too-narrow candidate region.

    Returns (refined_start, refined_end, all_window_results).
    If no windows are confidently inside, falls back to the original boundary.
    """
    orig_start = float(verdict["start"])
    orig_end = float(verdict["end"])
    title = verdict.get("title", "inserted advertisement") or "inserted advertisement"
    category = verdict.get("category", "sponsorship")
    topic = "the host video's main content"
    topic_keywords = ""
    if overview:
        topic_parts = []
        if overview.get("video_type"):
            topic_parts.append(f"({overview['video_type']})")
        if overview.get("main_topic"):
            topic_parts.append(overview["main_topic"])
        if topic_parts:
            topic = " ".join(topic_parts)
        if overview.get("topic_keywords"):
            topic_keywords = ", ".join(overview["topic_keywords"][:10])

    prompt = REFINE_PROMPT.format(
        ad_title=title, ad_category=category, topic=topic,
        topic_keywords=topic_keywords or "(none)",
    )

    # ── Helpers bound to the closure ────────────────────────────────────────
    cache: dict[tuple[float, float], dict] = {}
    win_counter = [0]

    def _gen_windows(low: float, high: float) -> list[tuple[float, float]]:
        """Generate (ws, we) windows in [low, high), clipped to video."""
        low = max(0.0, low)
        high = min(video_duration, high)
        out = []
        t = low
        while t < high - 1.0:
            ws = round(t, 2)
            we = round(min(high, t + window_sec), 2)
            if we - ws >= 4.0:
                out.append((ws, we))
            t += step_sec
        return out

    def _run_windows(windows: list[tuple[float, float]]) -> int:
        """Evaluate uncached windows. Returns how many new ones were run."""
        n_new = 0
        for ws, we in windows:
            key = (ws, we)
            if key in cache:
                continue
            slice_path = str(
                Path(slice_dir) / f"refine_{int(orig_start)}_{win_counter[0]:02d}.mp4"
            )
            win_counter[0] += 1
            cache[key] = _eval_refine_window(
                model=model, processor=processor, video_path=video_path,
                ws=ws, we=we, transcript=transcript, prompt=prompt,
                slice_path=slice_path, video_duration=video_duration,
                max_tokens=max_tokens,
            )
            n_new += 1
        return n_new

    def _sorted_results() -> list[dict]:
        return sorted(cache.values(), key=lambda r: r["start"])

    # ── Initial pass at base pad ────────────────────────────────────────────
    left = max(0.0, orig_start - pad_sec)
    right = min(video_duration, orig_end + pad_sec)
    _run_windows(_gen_windows(left, right))

    if not cache:
        return orig_start, orig_end, []

    # ── Iterative expansion: extend side where True reaches the edge ────────
    for round_i in range(max_expansions_per_side):
        results_sorted = _sorted_results()
        # "Touches edge" means the outermost NON-NONE window is inside=True.
        # (None sentinels — from ffmpeg/parse failures — would otherwise
        # suppress legitimate expansion.)
        left_true = next(
            (r for r in results_sorted if r["inside"] is not None), None
        )
        right_true = next(
            (r for r in reversed(results_sorted) if r["inside"] is not None),
            None,
        )
        needs_left = (
            left_true is not None and left_true["inside"] is True and left > 0.0
        )
        needs_right = (
            right_true is not None and right_true["inside"] is True and right < video_duration
        )
        if not (needs_left or needs_right):
            break

        if needs_left:
            new_left = max(0.0, left - expand_step)
            new_windows = _gen_windows(new_left, left + window_sec)  # small overlap
            n = _run_windows(new_windows)
            logger.info(
                f"    refine expand L (round {round_i+1}): "
                f"{left:.1f} → {new_left:.1f} (+{n} windows)"
            )
            left = new_left
            # Early stop: if the newly-added outermost 2 windows are
            # confident False, don't bother expanding again on this side.
            outer_left = sorted([v for (ws, _), v in cache.items() if ws < left + expand_step],
                                key=lambda r: r["start"])[:2]
            if len(outer_left) >= 2 and all(
                (r["inside"] is False and r["confidence"] >= early_stop_false_conf)
                for r in outer_left
            ):
                needs_left = False

        if needs_right:
            new_right = min(video_duration, right + expand_step)
            new_windows = _gen_windows(right - window_sec, new_right)  # small overlap
            n = _run_windows(new_windows)
            logger.info(
                f"    refine expand R (round {round_i+1}): "
                f"{right:.1f} → {new_right:.1f} (+{n} windows)"
            )
            right = new_right
            outer_right = sorted(
                [v for (ws, _), v in cache.items()
                 if ws > right - expand_step - step_sec],
                key=lambda r: r["start"],
            )[-2:]
            if len(outer_right) >= 2 and all(
                (r["inside"] is False and r["confidence"] >= early_stop_false_conf)
                for r in outer_right
            ):
                needs_right = False

    # ── Final results (sorted) for smoothing + run detection ───────────────
    results = _sorted_results()
    search_start = results[0]["start"]
    search_end = results[-1]["end"]

    for r in results:
        logger.info(
            f"    refine [{r['start']:.1f}-{r['end']:.1f}s] "
            f"inside={r['inside']} conf={r['confidence']:.2f} :: {r['reason']}"
        )

    # ── Smooth short False runs bounded by True on both sides ──────────────
    # Since we are REFINING a single already-confirmed ad, a short interior
    # gap where the VLM sees "host speech" is part of the ad's transition,
    # not a separate content type. Flip any False run of length <= 2 that is
    # bounded by True on both sides. (Windows overlap by 4s and step by 4s,
    # so 2 consecutive False windows span ~12s of video — still a plausible
    # talking-head transition within an inserted ad.)
    SMOOTH_MAX_RUN = 2
    i = 0
    while i < len(results):
        if results[i]["inside"] is False:
            j = i
            while j < len(results) and results[j]["inside"] is False:
                j += 1
            run_len = j - i
            has_prev_true = i > 0 and results[i - 1]["inside"] is True
            has_next_true = j < len(results) and results[j]["inside"] is True
            if has_prev_true and has_next_true and run_len <= SMOOTH_MAX_RUN:
                for k in range(i, j):
                    logger.info(
                        f"    refine smooth: flipping "
                        f"[{results[k]['start']:.1f}-{results[k]['end']:.1f}s] "
                        f"False→True (part of length-{run_len} run bounded by True)"
                    )
                    results[k]["inside"] = True
                    results[k]["reason"] = "[smoothed] " + results[k].get("reason", "")
            i = j
        else:
            i += 1

    # ── Longest contiguous "inside=True" run, tolerating a 1-window gap ─────
    # After smoothing, also let the run-builder bridge over a single False
    # window (same logic, but handles edge cases where neighbors weren't
    # strictly True — e.g. parse failures mixed in).
    # `inside` can be True, False, or None (None = slice/parse failure for
    # that window). Treat None as "unknown" rather than False: it should
    # neither close a run nor extend one, just be bridged.
    runs: list[list[float]] = []
    cur: list[float] | None = None
    gap_buffer: list[float] | None = None  # pending False window we might bridge
    for r in results:
        inside = r["inside"]
        if inside is True:
            if cur is None:
                cur = [r["start"], r["end"]]
            else:
                # Extend current run, absorbing any pending gap
                cur[1] = max(cur[1], r["end"])
            gap_buffer = None
        elif inside is False:
            if cur is None:
                continue
            if gap_buffer is None:
                # First False after a run — hold it, see if another True follows
                gap_buffer = [r["start"], r["end"]]
            else:
                # Second consecutive False — close the run
                runs.append(cur)
                cur = None
                gap_buffer = None
        else:
            # inside is None — skip without closing the run or consuming the
            # gap_buffer slot. Prevents ffmpeg / parse failures from
            # artificially splitting a legitimate ad run.
            continue
    if cur is not None:
        runs.append(cur)

    if not runs:
        logger.info(
            f"    refine: no confirmed windows — keeping original "
            f"[{orig_start:.1f}-{orig_end:.1f}]"
        )
        return orig_start, orig_end, results

    # ── Union nearby True runs inside the ad boundary ───────────────────────
    # Narrative ads (e.g. "girls quit sports" Dove ad, Starbucks mini-story)
    # show the brand only at intervals — the VLM marks the in-between
    # dialogue frames False even though they are part of the ad. When two
    # True runs are close together AND both fall inside the original
    # adjudicator boundary (with some slack), treat the whole span as one
    # ad region.
    # MERGE_RUN_GAP tuned from observations:
    #   - Narrative ads (Starbucks, Dove "Body Confident Sport") can have
    #     interior gaps > 15s between branded windows — tightening this
    #     threshold broke ~36s off the start of Starbucks and similar.
    #   - 30s is the upper bound empirically safe for these ads.
    #   - Over-merge on test_003 (Minions re-use) is NOT caused by this path
    #     — that over-extension happens in the base run-building with the
    #     2-window gap_buffer, earlier than this merge step.  Needs a
    #     different fix (duration cap or tighter edge-expansion).
    MERGE_RUN_GAP = 30.0  # seconds
    SLACK = 10.0
    if len(runs) >= 2:
        merged: list[list[float]] = [list(runs[0])]
        for r in runs[1:]:
            prev = merged[-1]
            gap = r[0] - prev[1]
            # Both runs (or at least their gap) should be roughly inside the
            # adjudicator's boundary — otherwise we'd be bridging across
            # unrelated regions.
            gap_inside_ad = (
                prev[1] >= orig_start - SLACK and r[0] <= orig_end + SLACK
            )
            if gap <= MERGE_RUN_GAP and gap_inside_ad:
                logger.info(
                    f"    refine merge runs: bridging "
                    f"[{prev[1]:.1f}-{r[0]:.1f}] ({gap:.1f}s gap) — "
                    f"narrative ad pattern"
                )
                prev[1] = r[1]
            else:
                merged.append(list(r))
        runs = merged

    best = max(runs, key=lambda r: r[1] - r[0])
    refined_start = best[0]
    refined_end = best[1]
    refined_dur = refined_end - refined_start
    orig_dur = orig_end - orig_start
    orig_conf = float(verdict.get("ad_confidence", 0.0) or 0.0)

    # ── Reject over-aggressive shrinkage on high-confidence candidates ──────
    # If the adjudicator was very confident AND the candidate was substantial,
    # but refinement would chop off more than half the duration, the VLM is
    # likely over-indexing on per-frame brand visibility for a narrative ad.
    # Keep the original boundary (slightly nudged inward if the True run
    # starts well inside).
    # Threshold tuned from observations:
    #   - With brand-anchor refine prompt, legitimate shrinks can go down
    #     to ~20% (e.g. Doritos 149s candidate → 36s true brand region = 24%)
    #   - Dove narrative ad under new prompt no longer shrinks (refine finds
    #     contiguous 68s True run), so guardrail doesn't protect it anyway.
    #   - Keep guardrail as a safety net for catastrophic under-confidence
    #     (e.g. refined <15% of original): below that, VLM is almost
    #     certainly mis-reading the ad; above → trust refine.
    MIN_RETENTION = 0.15
    HIGH_CONF = 0.9
    MIN_SUBSTANTIAL = 25.0  # seconds
    if (
        orig_conf >= HIGH_CONF
        and orig_dur >= MIN_SUBSTANTIAL
        and refined_dur < orig_dur * MIN_RETENTION
    ):
        logger.info(
            f"    refine: rejecting aggressive shrink "
            f"({orig_dur:.1f}s → {refined_dur:.1f}s, "
            f"{refined_dur/orig_dur*100:.0f}% retained, conf={orig_conf:.2f}) "
            f"— keeping original [{orig_start:.1f}-{orig_end:.1f}]"
        )
        return orig_start, orig_end, results

    if refined_dur < min_refined_duration:
        logger.info(
            f"    refine: longest run <{min_refined_duration}s — keeping original "
            f"[{orig_start:.1f}-{orig_end:.1f}]"
        )
        return orig_start, orig_end, results

    logger.info(
        f"    refine: [{orig_start:.1f}-{orig_end:.1f}] → "
        f"[{refined_start:.1f}-{refined_end:.1f}] "
        f"({len(runs)} run(s), best={refined_end-refined_start:.1f}s)"
    )
    return round(refined_start, 2), round(refined_end, 2), results


# ─────────────────────────────────────────────────────────────────────────────
#  Main
# ─────────────────────────────────────────────────────────────────────────────

def _subslice_rescue(
    model,
    processor,
    video_path: str,
    candidate: dict,
    transcript: dict,
    overview_context: str,
    slice_dir: str,
    video_duration: float,
    window_sec: float = 35.0,
    step_sec: float = 15.0,
    min_window: float = 20.0,
    min_conf: float = 0.7,
    max_tokens: int = 400,
) -> dict | None:
    """Sub-slice a wide candidate that got a `chapter` / `filler` verdict and
    re-adjudicate each sub-window. Rescues short or diluted ads whose frames
    were a minority of the original wide candidate at 1 fps sampling.

    Returns a flipped verdict dict (is_inserted_ad=True, category=sponsorship)
    spanning the union of positive windows, or None if every sub-window still
    says chapter. Positive windows are logged under `_subslice_positives`.
    """
    start = float(candidate["start"])
    end = float(candidate["end"])
    cand_dur = end - start
    if cand_dur <= window_sec:
        return None

    # Generate overlapping windows
    windows: list[tuple[float, float, int]] = []
    t = start
    idx = 0
    while t < end - min_window + 0.5:
        ws = round(t, 2)
        we = round(min(end, t + window_sec), 2)
        if we - ws < min_window:
            break
        windows.append((ws, we, idx))
        idx += 1
        if we >= end - 0.5:
            break
        t += step_sec

    logger.info(
        f"    subslice rescue: {len(windows)} windows on "
        f"[{start:.1f}-{end:.1f}] ({cand_dur:.1f}s)"
    )

    positive: list[dict] = []
    for ws, we, widx in windows:
        slice_path = str(Path(slice_dir) / f"sub_{int(start)}_{widx:02d}.mp4")
        try:
            _slice_video(
                video_path, ws, we, slice_path,
                pad=1.0, video_duration=video_duration,
            )
        except (subprocess.CalledProcessError, subprocess.TimeoutExpired):
            logger.warning(f"      subslice [{ws:.1f}-{we:.1f}] slice failed")
            continue

        transcript_blk = _transcript_slice(transcript, ws, we)
        evidence_blk = (
            f"  - subslice_of_candidate: parent [{start:.1f}-{end:.1f}s] "
            f"originally verdict=chapter; re-checking this {we-ws:.1f}s "
            f"sub-window at higher relative sampling"
        )
        system_msg = PROMPT.format(
            evidence=evidence_blk,
            transcript=transcript_blk,
            overview=overview_context,
        )
        messages = [
            {"role": "system", "content": [{"type": "text", "text": system_msg}]},
            {
                "role": "user",
                "content": [
                    {"type": "video", "video": slice_path,
                     "max_pixels": 360 * 360, "fps": 1.0},
                    {"type": "text", "text": (
                        f"Clip time: {ws:.1f}-{we:.1f}s.\n"
                        f"JSON only."
                    )},
                ],
            },
        ]
        text = processor.apply_chat_template(
            messages, tokenize=False, add_generation_prompt=True
        )
        image_inputs, video_inputs, _ = process_vision_info(
            messages, return_video_kwargs=True
        )
        inputs = processor(
            text=[text], images=image_inputs, videos=video_inputs,
            padding=True, return_tensors="pt",
        )
        pv = inputs.get("pixel_values_videos", inputs.get("pixel_values"))
        if pv is None:
            logger.warning(
                f"      subslice [{ws:.1f}-{we:.1f}] empty video tensor"
            )
            continue
        kwargs = {
            "input_ids": mx.array(inputs["input_ids"]),
            "pixel_values": mx.array(pv),
            "mask": mx.array(inputs["attention_mask"]),
        }
        if inputs.get("video_grid_thw") is not None:
            kwargs["video_grid_thw"] = mx.array(inputs["video_grid_thw"])
        kwargs["video"] = [slice_path]

        result = generate(
            model, processor, prompt=text,
            max_tokens=max_tokens, verbose=False, **kwargs,
        )
        parsed = _parse_json(result.text) or {}
        is_ad = bool(parsed.get("is_inserted_ad", False))
        conf = float(parsed.get("ad_confidence", 0.0) or 0.0)
        cat = str(parsed.get("category", "chapter") or "chapter")
        title = str(parsed.get("title", "") or "")[:80]
        reason = str(parsed.get("reason", "") or "")[:160]
        logger.info(
            f"      subslice [{ws:.1f}-{we:.1f}s] is_ad={is_ad} "
            f"conf={conf:.2f} cat={cat} :: {reason[:80]}"
        )
        if is_ad and conf >= min_conf:
            positive.append({
                "start": ws, "end": we, "confidence": conf,
                "category": cat, "title": title, "reason": reason,
            })

    if not positive:
        logger.info("    subslice rescue: no flip, keeping original chapter")
        return None

    # Union positive windows (bridge gaps ≤ step_sec + 1 for overlap tolerance)
    positive.sort(key=lambda p: p["start"])
    merged = [dict(positive[0])]
    bridge = step_sec + 1.0
    for p in positive[1:]:
        prev = merged[-1]
        if p["start"] <= prev["end"] + bridge:
            prev["end"] = max(prev["end"], p["end"])
            prev["confidence"] = max(prev["confidence"], p["confidence"])
            # Keep the highest-conf window's title/reason for the merged run
            if p["confidence"] > prev["confidence"] - 0.01:
                prev["title"] = p["title"]
                prev["reason"] = p["reason"]
        else:
            merged.append(dict(p))

    best = max(merged, key=lambda p: p["end"] - p["start"])
    logger.info(
        f"    subslice rescue: FLIPPED chapter→sponsorship "
        f"[{best['start']:.1f}-{best['end']:.1f}] "
        f"({len(positive)} positive / {len(windows)} windows)"
    )
    return {
        "start": round(best["start"], 2),
        "end": round(best["end"], 2),
        "is_inserted_ad": True,
        "ad_confidence": round(best["confidence"], 2),
        "category": "sponsorship",
        "title": best["title"],
        "reason": f"subslice rescue: {best['reason']}",
        "_subslice_positives": positive,
    }


def adjudicate_candidates(
    candidates: list[dict],
    video_path: str,
    transcript: dict,
    model,
    processor,
    overview: dict | None,
    slice_dir: str,
    video_duration: float,
    output_path: str | None = None,
    max_tokens: int = 300,
    refine_ad_boundaries: bool = True,
) -> list[dict]:
    """Run VLM adjudication on every candidate. Returns list of verdicts."""
    if not candidates:
        logger.info("Adjudicator: no candidates — nothing to do")
        return []

    Path(slice_dir).mkdir(parents=True, exist_ok=True)
    ov_ctx = _overview_context(overview)
    verdicts: list[dict] = []

    for i, c in enumerate(candidates):
        start = float(c["start"])
        end = float(c["end"])
        slice_path = str(Path(slice_dir) / f"cand_{i:03d}.mp4")

        try:
            _slice_video(
                video_path, start, end, slice_path,
                pad=3.0, video_duration=video_duration,
            )
        except subprocess.CalledProcessError as exc:
            err = (exc.stderr or b"")
            if isinstance(err, bytes):
                err = err.decode(errors="replace")
            logger.warning(
                f"ffmpeg failed for candidate [{start:.1f}-{end:.1f}] "
                f"rc={exc.returncode}: {err[:300]}"
            )
            verdicts.append({
                **c,
                "is_inserted_ad": False,
                "ad_confidence": 0.0,
                "category": "chapter",
                "title": "",
                "reason": "slice_failed",
            })
            continue
        except subprocess.TimeoutExpired:
            logger.warning(
                f"ffmpeg timed out for candidate [{start:.1f}-{end:.1f}]"
            )
            verdicts.append({
                **c,
                "is_inserted_ad": False,
                "ad_confidence": 0.0,
                "category": "chapter",
                "title": "",
                "reason": "slice_timeout",
            })
            continue

        t0 = time.time()
        transcript_blk = _transcript_slice(transcript, start, end)
        evidence_blk = _format_evidence(c.get("sources", []))
        system_msg = PROMPT.format(
            evidence=evidence_blk,
            transcript=transcript_blk,
            overview=ov_ctx,
        )

        messages = [
            {"role": "system", "content": [{"type": "text", "text": system_msg}]},
            {
                "role": "user",
                "content": [
                    {
                        "type": "video",
                        "video": slice_path,
                        "max_pixels": 360 * 360,
                        "fps": 1.0,
                    },
                    {
                        "type": "text",
                        "text": (
                            f"Clip absolute time: {start:.1f}s – {end:.1f}s "
                            f"(duration {end-start:.1f}s). Output JSON only."
                        ),
                    },
                ],
            },
        ]

        text = processor.apply_chat_template(
            messages, tokenize=False, add_generation_prompt=True
        )
        image_inputs, video_inputs, fps_info = process_vision_info(
            messages, return_video_kwargs=True
        )
        inputs = processor(
            text=[text],
            images=image_inputs,
            videos=video_inputs,
            padding=True,
            return_tensors="pt",
        )
        pv = inputs.get("pixel_values_videos", inputs.get("pixel_values"))
        if pv is None:
            logger.warning(
                f"Adjudicator: processor returned no video tensor for "
                f"[{start:.1f}-{end:.1f}] — skipping this candidate."
            )
            verdicts.append({
                **c,
                "is_inserted_ad": False,
                "ad_confidence": 0.0,
                "category": "chapter",
                "title": "",
                "reason": "empty_video_tensor",
            })
            continue
        kwargs = {
            "input_ids": mx.array(inputs["input_ids"]),
            "pixel_values": mx.array(pv),
            "mask": mx.array(inputs["attention_mask"]),
        }
        if inputs.get("video_grid_thw") is not None:
            kwargs["video_grid_thw"] = mx.array(inputs["video_grid_thw"])
        if inputs.get("image_grid_thw") is not None:
            kwargs["image_grid_thw"] = mx.array(inputs["image_grid_thw"])
        kwargs["video"] = [slice_path]

        result = generate(
            model, processor, prompt=text,
            max_tokens=max_tokens, verbose=False, **kwargs,
        )

        parsed = _parse_json(result.text)
        if parsed is None:
            logger.warning(
                f"Adjudicator JSON parse failed [{start:.1f}-{end:.1f}]: "
                f"{result.text[:200]!r}"
            )
            parsed = {
                "is_inserted_ad": False,
                "ad_confidence": 0.0,
                "category": "chapter",
                "title": "",
                "reason": "parse_failed",
            }

        verdict = {
            **c,
            "is_inserted_ad": bool(parsed.get("is_inserted_ad", False)),
            "ad_confidence": float(parsed.get("ad_confidence", 0.0) or 0.0),
            "category": str(parsed.get("category", "chapter") or "chapter"),
            "title": str(parsed.get("title", "") or "")[:80],
            "reason": str(parsed.get("reason", "") or "")[:160],
        }
        # Enforce: is_inserted_ad=true => category=sponsorship
        if verdict["is_inserted_ad"] and verdict["category"] != "sponsorship":
            verdict["category"] = "sponsorship"

        elapsed = time.time() - t0
        logger.info(
            f"  #{i}: [{start:.1f}-{end:.1f}s] "
            f"is_ad={verdict['is_inserted_ad']} "
            f"conf={verdict['ad_confidence']:.2f} "
            f"cat={verdict['category']} "
            f"({elapsed:.1f}s) :: {verdict['reason']}"
        )

        # Pass 1.5: sub-slice rescue — when the wide candidate was judged
        # `chapter` / `filler`, the ad may have been a minority of the 1 fps
        # frames in a 60+ s slice. Re-adjudicate overlapping ~35 s sub-windows
        # and flip to sponsorship if any sub-window is confidently an ad.
        SUBSLICE_TRIGGER_DURATION = 60.0
        if (
            not verdict["is_inserted_ad"]
            and verdict["category"] in ("chapter", "filler")
            and (end - start) > SUBSLICE_TRIGGER_DURATION
        ):
            sub_dir = Path(slice_dir) / "subslice"
            sub_dir.mkdir(parents=True, exist_ok=True)
            rescue = _subslice_rescue(
                model=model,
                processor=processor,
                video_path=video_path,
                candidate=c,
                transcript=transcript,
                overview_context=ov_ctx,
                slice_dir=str(sub_dir),
                video_duration=video_duration,
            )
            if rescue is not None:
                # Stash the original verdict fields before flipping
                verdict["_parent_verdict"] = {
                    "start": verdict["start"],
                    "end": verdict["end"],
                    "category": verdict["category"],
                    "reason": verdict["reason"],
                }
                verdict["start"] = rescue["start"]
                verdict["end"] = rescue["end"]
                verdict["is_inserted_ad"] = True
                verdict["ad_confidence"] = rescue["ad_confidence"]
                verdict["category"] = "sponsorship"
                verdict["title"] = rescue["title"]
                verdict["reason"] = rescue["reason"]
                verdict["_subslice_positives"] = rescue["_subslice_positives"]

        # Pass 2: boundary refinement — only for confirmed ads
        if refine_ad_boundaries and verdict["is_inserted_ad"]:
            refine_dir = Path(slice_dir) / "refine"
            refine_dir.mkdir(parents=True, exist_ok=True)
            r_start, r_end, window_log = _refine_ad_boundary(
                model=model,
                processor=processor,
                video_path=video_path,
                verdict=verdict,
                transcript=transcript,
                overview=overview,
                slice_dir=str(refine_dir),
                video_duration=video_duration,
            )
            verdict["_raw_start"] = verdict["start"]
            verdict["_raw_end"] = verdict["end"]
            verdict["start"] = r_start
            verdict["end"] = r_end
            verdict["_refine_windows"] = window_log

        verdicts.append(verdict)

    if output_path:
        Path(output_path).parent.mkdir(parents=True, exist_ok=True)
        with open(output_path, "w", encoding="utf-8") as f:
            json.dump(verdicts, f, ensure_ascii=False, indent=2)

    ads = sum(1 for v in verdicts if v["is_inserted_ad"])
    logger.info(f"Adjudicator: {len(verdicts)} verdicts ({ads} flagged as ads)")
    return verdicts


if __name__ == "__main__":
    import argparse
    from mlx_vlm import load

    logging.basicConfig(level=logging.INFO,
                        format="%(levelname)s %(name)s: %(message)s")

    parser = argparse.ArgumentParser(description="Adjudicate candidate regions")
    parser.add_argument("--input", required=True)
    parser.add_argument("--transcript", required=True)
    parser.add_argument("--candidates", required=True)
    parser.add_argument("--overview", default=None)
    parser.add_argument("--slice-dir", default="output/candidate_slices")
    parser.add_argument("--duration", type=float, required=True)
    #parser.add_argument("--model", default="mlx-community/Qwen3-VL-8B-Instruct-4bit")
    parser.add_argument("--model", default="lmstudio-community/Qwen3-VL-4B-Instruct-MLX-4bit")
    parser.add_argument("--output", default="output/adjudications.json")
    args = parser.parse_args()

    with open(args.transcript) as f:
        transcript = json.load(f)
    with open(args.candidates) as f:
        candidates = json.load(f)
    overview = None
    if args.overview and Path(args.overview).exists():
        with open(args.overview) as f:
            overview = json.load(f)

    model, processor = load(args.model)
    adjudicate_candidates(
        candidates=candidates,
        video_path=args.input,
        transcript=transcript,
        model=model,
        processor=processor,
        overview=overview,
        slice_dir=args.slice_dir,
        video_duration=args.duration,
        output_path=args.output,
    )
