"""Layer 3c: Assemble adjudicator verdicts into a clean segments timeline.

The heavy lifting (deciding what is/isn't an ad) now lives in the
adjudicator.  This module's only responsibilities are:

  1. Turn verdicts into non-content segments.
  2. Merge overlapping / adjacent identical-type segments.
  3. Snap non-content boundaries to nearby scene cuts.
  4. Fill gaps with core-content (titled from Layer-2 chapter intervals).
"""

import json
import logging
from pathlib import Path

logger = logging.getLogger(__name__)

VALID_NONCONTENT_TYPES = {"bumper", "sponsorship", "filler", "recap", "transition"}


# ─────────────────────────────────────────────────────────────────────────────
#  Verdict → segments
# ─────────────────────────────────────────────────────────────────────────────

def _verdicts_to_noncontent(
    verdicts: list[dict],
    min_ad_confidence: float = 0.5,
    min_other_confidence: float = 0.5,
    min_duration: float = 3.0,
) -> list[dict]:
    """Keep verdicts the adjudicator flagged as non-content.

    * is_inserted_ad=True with confidence ≥ min_ad_confidence → sponsorship
    * category ∈ {bumper, filler, recap, transition} → corresponding type
      (these don't require ad_confidence — they're structural non-content)
    * anything else (chapter / main-content, or low-confidence ad) → drop
    """
    segs: list[dict] = []
    for v in verdicts:
        start = float(v["start"])
        end = float(v["end"])
        if end - start < min_duration:
            continue

        is_ad = bool(v.get("is_inserted_ad", False))
        conf = float(v.get("ad_confidence", 0.0) or 0.0)
        cat = str(v.get("category", "chapter") or "chapter")

        if is_ad and conf >= min_ad_confidence:
            typ = "sponsorship"
            final_conf = conf
        elif cat in VALID_NONCONTENT_TYPES:
            typ = cat
            # structural non-content gets a moderate confidence
            final_conf = max(min_other_confidence, conf if conf > 0 else 0.7)
        else:
            continue

        title = (v.get("title") or "").strip()[:80] or f"Non-content ({typ})"
        segs.append({
            "start": round(start, 2),
            "end": round(end, 2),
            "category": "non-content",
            "type": typ,
            "title": title,
            "confidence": round(final_conf, 2),
            "_reason": v.get("reason", ""),
        })
    return segs


# ─────────────────────────────────────────────────────────────────────────────
#  Overlap resolution & merge
# ─────────────────────────────────────────────────────────────────────────────

def _resolve_overlaps(segments: list[dict]) -> list[dict]:
    """Non-overlapping: when two non-content segments overlap, keep the higher-
    confidence one and clip the other. Ties: prefer `sponsorship` over others.
    """
    if not segments:
        return []

    ranked = sorted(
        segments,
        key=lambda s: (
            -float(s.get("confidence", 0.0)),
            0 if s.get("type") == "sponsorship" else 1,
            s["start"],
        ),
    )

    kept: list[dict] = []
    for seg in ranked:
        s, e = seg["start"], seg["end"]
        pieces = [(s, e)]
        for k in kept:
            new_pieces = []
            for ps, pe in pieces:
                if pe <= k["start"] or ps >= k["end"]:
                    new_pieces.append((ps, pe))
                else:
                    if ps < k["start"]:
                        new_pieces.append((ps, k["start"]))
                    if pe > k["end"]:
                        new_pieces.append((k["end"], pe))
            pieces = new_pieces
        for ps, pe in pieces:
            if pe - ps >= 2.0:
                clone = dict(seg)
                clone["start"] = round(ps, 2)
                clone["end"] = round(pe, 2)
                kept.append(clone)

    kept.sort(key=lambda s: s["start"])
    return kept


def _merge_adjacent_same_type(segments: list[dict], max_gap: float = 1.0) -> list[dict]:
    if not segments:
        return []
    merged = [dict(segments[0])]
    for seg in segments[1:]:
        prev = merged[-1]
        if (
            seg["category"] == prev["category"]
            and seg["type"] == prev["type"]
            and seg["start"] - prev["end"] <= max_gap
        ):
            prev["end"] = max(prev["end"], seg["end"])
            prev["confidence"] = max(prev["confidence"], seg["confidence"])
            # keep the longer title
            if len(seg.get("title", "")) > len(prev.get("title", "")):
                prev["title"] = seg["title"]
        else:
            merged.append(dict(seg))
    return merged


# ─────────────────────────────────────────────────────────────────────────────
#  Boundary snap & gap fill
# ─────────────────────────────────────────────────────────────────────────────

def _snap_boundaries(
    segments: list[dict],
    scenes: list[dict],
    max_snap: float = 10.0,
) -> list[dict]:
    """Snap non-content start/end to the nearest scene cut (within max_snap).

    max_snap tuned for hard-insert ads whose true boundary sits exactly on a
    scene cut: the refine VLM can over-extend into the pre-ad transition
    frames by up to ~8s, so a generous snap window pulls the boundary back
    onto the real scene cut. Tightened by the ±1s safety on lines below so
    we never snap past the opposite edge of the segment.
    """
    if not segments or not scenes:
        return segments
    cuts = sorted({round(float(s.get("start", 0.0)), 3) for s in scenes})

    out: list[dict] = []
    for i, seg in enumerate(segments):
        if seg.get("category") != "non-content":
            out.append(dict(seg))
            continue

        s, e = seg["start"], seg["end"]
        # Snap start
        near_s = [c for c in cuts if abs(c - s) <= max_snap]
        if near_s:
            cand = min(near_s, key=lambda c: abs(c - s))
            if cand < e - 1.0:
                s = cand
        # Snap end
        near_e = [c for c in cuts if abs(c - e) <= max_snap]
        if near_e:
            cand = min(near_e, key=lambda c: abs(c - e))
            if cand > s + 1.0:
                e = cand

        clone = dict(seg)
        clone["start"] = round(s, 2)
        clone["end"] = round(e, 2)
        out.append(clone)

    # Fix any new overlaps introduced by snapping. Iterate until stable
    # because snapping can cascade (A overlaps B after snap, then B overlaps
    # C after A-B is fixed). `mid` is clamped to each segment's own range
    # so we never invert `start >= end`.
    out.sort(key=lambda s: s["start"])
    for _ in range(4):  # small bounded iteration — 4 passes is plenty
        changed = False
        out.sort(key=lambda s: s["start"])
        for i in range(len(out) - 1):
            a, b = out[i], out[i + 1]
            if a["end"] > b["start"]:
                mid = (a["end"] + b["start"]) / 2
                # Clamp mid inside both segments so the fix-up can't produce
                # start >= end on either side.
                mid = max(a["start"] + 0.01, min(mid, b["end"] - 0.01))
                a["end"] = round(mid, 2)
                b["start"] = round(mid, 2)
                changed = True
        if not changed:
            break
    return [s for s in out if s["end"] - s["start"] >= 1.0]


def _fill_core(
    segments: list[dict],
    video_duration: float,
    chunk_analyses: list[dict] | None = None,
) -> list[dict]:
    """Fill every [0, video_duration] gap with core-content segments.

    Titles come from overlapping Layer-2 core-content intervals when available.
    """
    def _title_for(s: float, e: float) -> str:
        best_title, best_overlap = "", 0.0
        for ca in chunk_analyses or []:
            for iv in ca.get("intervals", []):
                if iv.get("category") != "core-content":
                    continue
                o = max(0.0, min(e, iv["end"]) - max(s, iv["start"]))
                if o > best_overlap:
                    best_overlap = o
                    best_title = iv.get("title", "")
        return (best_title or "Core content")[:80]

    result: list[dict] = []
    cursor = 0.0
    for seg in segments:
        if seg["start"] - cursor > 1.0:
            result.append({
                "start": round(cursor, 2),
                "end": round(seg["start"], 2),
                "category": "core-content",
                "type": "chapter",
                "title": _title_for(cursor, seg["start"]),
                "confidence": 0.6,
            })
        # Strip internal underscored fields before emitting
        public = {k: v for k, v in seg.items() if not k.startswith("_")}
        result.append(public)
        cursor = max(cursor, seg["end"])
    if video_duration - cursor > 1.0:
        result.append({
            "start": round(cursor, 2),
            "end": round(video_duration, 2),
            "category": "core-content",
            "type": "chapter",
            "title": _title_for(cursor, video_duration),
            "confidence": 0.6,
        })
    return result


def _merge_adjacent_core(segments: list[dict]) -> list[dict]:
    if not segments:
        return []
    merged = [dict(segments[0])]
    for seg in segments[1:]:
        prev = merged[-1]
        if (
            seg["category"] == "core-content"
            and prev["category"] == "core-content"
            and abs(seg["start"] - prev["end"]) < 0.5
            and (seg.get("title") == prev.get("title") or prev.get("title") == "Core content")
        ):
            prev["end"] = seg["end"]
            # prefer specific title over generic
            if prev.get("title") == "Core content" and seg.get("title"):
                prev["title"] = seg["title"]
        else:
            merged.append(dict(seg))
    return merged


# ─────────────────────────────────────────────────────────────────────────────
#  Public entry
# ─────────────────────────────────────────────────────────────────────────────

def fuse(
    verdicts: list[dict],
    video_duration: float,
    scenes: list[dict] | None = None,
    chunk_analyses: list[dict] | None = None,
    output_path: str | None = None,
    min_ad_confidence: float = 0.5,
) -> list[dict]:
    """Assemble adjudicator verdicts into the final segments timeline."""
    non = _verdicts_to_noncontent(verdicts, min_ad_confidence=min_ad_confidence)
    logger.info(
        f"Assembler: {len(non)} non-content candidates "
        f"kept from {len(verdicts)} verdicts"
    )

    non = _resolve_overlaps(non)
    non = _merge_adjacent_same_type(non)
    non = _snap_boundaries(non, scenes or [])
    non = _merge_adjacent_same_type(non)

    segments = _fill_core(non, video_duration, chunk_analyses)
    segments = _merge_adjacent_core(segments)

    if output_path:
        Path(output_path).parent.mkdir(parents=True, exist_ok=True)
        with open(output_path, "w", encoding="utf-8") as f:
            json.dump(segments, f, ensure_ascii=False, indent=2)

    nc = sum(1 for s in segments if s["category"] == "non-content")
    logger.info(
        f"Final segmentation: {len(segments)} segments "
        f"({nc} non-content, {len(segments)-nc} core-content)"
    )
    return segments


if __name__ == "__main__":
    import argparse
    logging.basicConfig(level=logging.INFO,
                        format="%(levelname)s %(name)s: %(message)s")

    parser = argparse.ArgumentParser(description="Layer 3c: assemble verdicts")
    parser.add_argument("--verdicts", required=True)
    parser.add_argument("--scenes", default=None)
    parser.add_argument("--chunk-analyses", default=None)
    parser.add_argument("--duration", type=float, required=True)
    parser.add_argument("--output", default="output/segments.json")
    parser.add_argument("--min-ad-confidence", type=float, default=0.5)
    args = parser.parse_args()

    with open(args.verdicts) as f:
        verdicts = json.load(f)
    scenes = None
    if args.scenes and Path(args.scenes).exists():
        with open(args.scenes) as f:
            scenes = json.load(f)
    chunk_analyses = None
    if args.chunk_analyses and Path(args.chunk_analyses).exists():
        with open(args.chunk_analyses) as f:
            chunk_analyses = json.load(f)

    fuse(
        verdicts=verdicts,
        video_duration=args.duration,
        scenes=scenes,
        chunk_analyses=chunk_analyses,
        output_path=args.output,
        min_ad_confidence=args.min_ad_confidence,
    )
