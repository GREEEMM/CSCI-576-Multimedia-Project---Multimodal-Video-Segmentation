"""Layer 3a: Low-threshold candidate generator.

Aggregate every suspicious interval from Layer 1+2 signals. The goal is
RECALL — we want every possible ad/non-content region to surface as a
candidate so the adjudicator can rule on it. No hard thresholds here.

Sources:
  - ASR gaps (no-speech regions >= 6s)
  - Scene-density windows (cuts-per-window above video's own median × 1.5)
  - Silence clusters from audio
  - Music intervals from audio
  - VLM-flagged non-content intervals (from Layer 2 chunk analyses)
  - VLM tone-shift chunks (scene_tone != main-content)
  - Brand OCR windows (visual_ad_hints with brand/pattern matches)
  - Ad keyword hits (transcript)

Overlapping candidates are merged with their source evidence combined.
"""

import json
import logging
from pathlib import Path

logger = logging.getLogger(__name__)


# ─────────────────────────────────────────────────────────────────────────────
#  Individual signal collectors
# ─────────────────────────────────────────────────────────────────────────────

def _compute_density_windows(
    scenes: list[dict],
    window_sec: float = 30.0,
    step_sec: float = 5.0,
    multiplier: float = 1.5,
) -> list[dict]:
    """Every window whose cut-count >= max(3, median * multiplier).

    Returns tightened windows (shrunk to actual first/last cut inside).
    No hard minimum — adjudicator decides whether density is meaningful.
    """
    if len(scenes) < 2:
        return []
    cut_times = sorted(float(s["start"]) for s in scenes)
    video_end = max(float(s["end"]) for s in scenes)

    counts = []
    t = 0.0
    while t + window_sec <= video_end:
        c = sum(1 for ct in cut_times if t <= ct < t + window_sec)
        counts.append((t, c))
        t += step_sec
    if not counts:
        return []

    sorted_c = sorted(x[1] for x in counts)
    mid = len(sorted_c) // 2
    median = (
        sorted_c[mid] if len(sorted_c) % 2
        else (sorted_c[mid - 1] + sorted_c[mid]) / 2
    )
    threshold = max(3, median * multiplier)

    raw = [(t, c) for (t, c) in counts if c >= threshold]
    if not raw:
        return []

    merged = [[raw[0][0], raw[0][0] + window_sec, raw[0][1]]]
    for t, c in raw[1:]:
        if t <= merged[-1][1]:
            merged[-1][1] = max(merged[-1][1], t + window_sec)
            merged[-1][2] = max(merged[-1][2], c)
        else:
            merged.append([t, t + window_sec, c])

    windows = []
    for s, e, c in merged:
        cuts_inside = [ct for ct in cut_times if s <= ct <= e]
        if len(cuts_inside) >= 2:
            s = max(0.0, cuts_inside[0] - 1.0)
            e = min(video_end, cuts_inside[-1] + 2.0)
        windows.append({
            "start": round(s, 2),
            "end": round(e, 2),
            "cuts": int(c),
            "baseline_ratio": round(c / max(median, 1e-6), 2),
        })
    return windows


def _asr_gap_candidates(transcript: dict, min_gap: float = 6.0) -> list[dict]:
    out = []
    for g in transcript.get("asr_gaps", []):
        dur = g.get("duration", g["end"] - g["start"])
        if dur >= min_gap:
            out.append({
                "start": float(g["start"]),
                "end": float(g["end"]),
                "duration": round(dur, 2),
                "reason": g.get("reason", ""),
            })
    return out


def _silence_clusters(audio_signals: list[dict], min_duration: float = 4.0) -> list[dict]:
    return [
        {"start": float(s["start"]), "end": float(s["end"]),
         "duration": round(s["end"] - s["start"], 2)}
        for s in audio_signals or []
        if s.get("type") == "silence" and (s["end"] - s["start"]) >= min_duration
    ]


def _music_intervals(audio_signals: list[dict], min_duration: float = 6.0) -> list[dict]:
    return [
        {"start": float(s["start"]), "end": float(s["end"]),
         "duration": round(s["end"] - s["start"], 2)}
        for s in audio_signals or []
        if s.get("type") == "music" and (s["end"] - s["start"]) >= min_duration
    ]


def _vlm_flagged_intervals(chunk_analyses: list[dict]) -> list[dict]:
    """Every Layer-2 interval that the VLM labeled as non-content."""
    out = []
    for ca in chunk_analyses or []:
        for iv in ca.get("intervals", []):
            if iv.get("category") == "non-content":
                out.append({
                    "start": float(iv["start"]),
                    "end": float(iv["end"]),
                    "vlm_type": iv.get("type", "unknown"),
                    "vlm_title": iv.get("title", ""),
                    "vlm_confidence": float(iv.get("confidence", 0.5)),
                })
    return out


def _tone_shift_chunks(chunk_analyses: list[dict]) -> list[dict]:
    """Entire chunks flagged by VLM with non-main-content scene_tone."""
    out = []
    for ca in chunk_analyses or []:
        tone = ca.get("scene_tone", "main-content")
        if tone != "main-content":
            out.append({
                "start": float(ca.get("chunk_start", 0.0)),
                "end": float(ca.get("chunk_end", 0.0)),
                "scene_tone": tone,
            })
    return out


def _brand_ocr_windows(visual_ad_hints: list[dict]) -> list[dict]:
    out = []
    for h in visual_ad_hints or []:
        brands = [t for t in h.get("matched_terms", []) if t.startswith("brand:")]
        patterns = [t for t in h.get("matched_terms", []) if t.startswith("pattern:")]
        if not (brands or patterns):
            continue
        out.append({
            "start": float(h["start"]),
            "end": float(h["end"]),
            "brands": brands,
            "patterns": patterns,
            "score": float(h.get("score", 0.0)),
        })
    return out


# ─────────────────────────────────────────────────────────────────────────────
#  Merge
# ─────────────────────────────────────────────────────────────────────────────

def _merge_overlapping(
    candidates: list[dict],
    min_overlap_frac: float = 0.25,
    stitch_gap: float = 5.0,
) -> list[dict]:
    """Merge candidates that overlap or are within stitch_gap seconds.

    Overlap criterion: overlap / min(length1, length2) >= min_overlap_frac
    OR a small gap <= stitch_gap between them.
    """
    if not candidates:
        return []
    items = sorted(candidates, key=lambda c: (c["start"], c["end"]))
    merged = [dict(items[0])]
    merged[0]["sources"] = list(items[0].get("sources", []))
    for c in items[1:]:
        prev = merged[-1]
        overlap = max(0.0, min(prev["end"], c["end"]) - max(prev["start"], c["start"]))
        min_len = max(1e-6, min(prev["end"] - prev["start"], c["end"] - c["start"]))
        gap = c["start"] - prev["end"]
        if (overlap / min_len) >= min_overlap_frac or (-1.0 <= gap <= stitch_gap):
            prev["start"] = min(prev["start"], c["start"])
            prev["end"] = max(prev["end"], c["end"])
            prev["sources"] = prev.get("sources", []) + c.get("sources", [])
        else:
            nc = dict(c)
            nc["sources"] = list(c.get("sources", []))
            merged.append(nc)
    return merged


# ─────────────────────────────────────────────────────────────────────────────
#  Public entry
# ─────────────────────────────────────────────────────────────────────────────

def generate_candidates(
    transcript: dict,
    scenes: list[dict],
    audio_signals: list[dict],
    chunk_analyses: list[dict],
    visual_ad_hints: list[dict] | None,
    ad_hints: list[dict] | None,
    video_duration: float,
    output_path: str | None = None,
    min_candidate_duration: float = 3.0,
) -> list[dict]:
    """Gather every suspicious interval from all available signals.

    Returns merged candidates, each with a `sources` list. Adjudicator decides.
    """
    raw: list[dict] = []

    for g in _asr_gap_candidates(transcript):
        raw.append({
            "start": g["start"], "end": g["end"],
            "sources": [{"type": "asr_gap",
                          "duration": g["duration"],
                          "reason": g["reason"]}],
        })

    for w in _compute_density_windows(scenes):
        raw.append({
            "start": w["start"], "end": w["end"],
            "sources": [{"type": "scene_density",
                          "cuts": w["cuts"],
                          "baseline_ratio": w["baseline_ratio"]}],
        })

    for s in _silence_clusters(audio_signals or []):
        raw.append({
            "start": s["start"], "end": s["end"],
            "sources": [{"type": "silence", "duration": s["duration"]}],
        })

    for m in _music_intervals(audio_signals or []):
        raw.append({
            "start": m["start"], "end": m["end"],
            "sources": [{"type": "music", "duration": m["duration"]}],
        })

    for v in _vlm_flagged_intervals(chunk_analyses or []):
        raw.append({
            "start": v["start"], "end": v["end"],
            "sources": [{"type": "vlm_interval",
                          "vlm_type": v["vlm_type"],
                          "vlm_title": v["vlm_title"],
                          "vlm_confidence": v["vlm_confidence"]}],
        })

    for t in _tone_shift_chunks(chunk_analyses or []):
        raw.append({
            "start": t["start"], "end": t["end"],
            "sources": [{"type": "vlm_tone", "scene_tone": t["scene_tone"]}],
        })

    for b in _brand_ocr_windows(visual_ad_hints or []):
        raw.append({
            "start": b["start"], "end": b["end"],
            "sources": [{"type": "brand_ocr",
                          "brands": b["brands"],
                          "patterns": b["patterns"],
                          "score": b["score"]}],
        })

    for k in ad_hints or []:
        raw.append({
            "start": float(k["start"]), "end": float(k["end"]),
            "sources": [{"type": "keyword",
                          "matched_keywords": k.get("matched_keywords", [])}],
        })

    # Clip to video + filter too-short
    clipped = []
    for c in raw:
        s = max(0.0, c["start"])
        e = min(video_duration, c["end"])
        if e - s < min_candidate_duration:
            continue
        clipped.append({
            "start": round(s, 2),
            "end": round(e, 2),
            "sources": c["sources"],
        })

    merged = _merge_overlapping(clipped)

    # Tag count of distinct source types (used by adjudicator to skip cheap cases)
    for c in merged:
        c["source_types"] = sorted({src["type"] for src in c.get("sources", [])})

    logger.info(
        f"Candidates: {len(merged)} merged regions from {len(raw)} raw signals"
    )
    for c in merged:
        logger.info(
            f"  [{c['start']:.1f}-{c['end']:.1f}s] "
            f"({c['end']-c['start']:.1f}s) sources={c['source_types']}"
        )

    if output_path:
        Path(output_path).parent.mkdir(parents=True, exist_ok=True)
        with open(output_path, "w", encoding="utf-8") as f:
            json.dump(merged, f, ensure_ascii=False, indent=2)

    return merged


if __name__ == "__main__":
    import argparse
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(name)s: %(message)s")

    parser = argparse.ArgumentParser(description="Generate candidate regions")
    parser.add_argument("--transcript", required=True)
    parser.add_argument("--scenes", required=True)
    parser.add_argument("--audio-signals", required=True)
    parser.add_argument("--chunk-analyses", required=True)
    parser.add_argument("--visual-ad-hints", default=None)
    parser.add_argument("--ad-hints", default=None)
    parser.add_argument("--duration", type=float, required=True)
    parser.add_argument("--output", default="output/candidates.json")
    args = parser.parse_args()

    def _load(path):
        if path and Path(path).exists():
            with open(path) as f:
                return json.load(f)
        return None

    generate_candidates(
        transcript=_load(args.transcript) or {},
        scenes=_load(args.scenes) or [],
        audio_signals=_load(args.audio_signals) or [],
        chunk_analyses=_load(args.chunk_analyses) or [],
        visual_ad_hints=_load(args.visual_ad_hints) or [],
        ad_hints=_load(args.ad_hints) or [],
        video_duration=args.duration,
        output_path=args.output,
    )
