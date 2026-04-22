"""Layer 1d: Advertisement detection.

Two complementary passes:
  - `flag_ad_candidates`: keyword scan on the transcript (YouTube-style host reads)
  - `extract_visual_ad_hints`: scans Layer 2 chunk_analyses.ocr_text for brand
    names, URLs and promo patterns — catches inserted visual ads where no one
    verbally says "sponsored by" (e.g. an iPhone overlay in a TED talk).
"""

import json
import logging
import re
import time
from pathlib import Path

logger = logging.getLogger(__name__)

AD_KEYWORDS_EN = [
    "sponsored by", "today's sponsor", "brought to you by",
    "use code", "link in description", "check them out",
    "discount", "promo code", "affiliate link",
    "free trial", "sign up", "coupon code",
    "visit our website", "download the app",
]

# Brand / URL patterns that indicate visual advertising overlays.
AD_VISUAL_PATTERNS = [
    r"\b(?:www\.)?[a-z0-9-]+\.(?:com|net|org|io|co|ly|app|shop|store)\b",  # URLs
    r"\buse\s+code\b",
    r"\bpromo(?:\s*code)?\b",
    r"\bdiscount\b",
    r"\bsponsored?\b",
    r"\b(?:off|save)\s+\$?\d",                                              # "$20 off", "Save 30%"
    r"\b\d{1,2}\s*%\s*off\b",
]

# Well-known consumer brand dictionary — DISABLED (biased toward test_001 answers).
# Brand-name detection should come from Layer 2 VLM's own `sponsorship` category
# label, not from a hand-curated lexicon.
# AD_BRAND_LEXICON = {
#     "apple", "iphone", "ipad", "ipod", "mac", "macbook",
#     "lay's", "lays", "doritos", "cheetos", "pepsi", "coca-cola", "coke",
#     "mcdonald", "burger king", "kfc", "starbucks",
#     "nike", "adidas", "puma", "samsung", "google pixel", "android",
#     "amazon", "alibaba", "shopify", "squarespace", "wix",
#     "nordvpn", "expressvpn", "surfshark", "raid shadow legends",
#     "skillshare", "masterclass", "audible", "curiositystream", "nebula",
#     "brilliant.org", "brilliant", "hellofresh", "blue apron",
#     "honey", "rakuten", "bose", "sony", "xbox", "playstation",
#     "dollar shave club", "manscaped", "mvmt", "ridge wallet",
# }
AD_BRAND_LEXICON: set[str] = set()


def _merge_overlapping(intervals: list[dict]) -> list[dict]:
    if not intervals:
        return []
    sorted_iv = sorted(intervals, key=lambda x: x["start"])
    merged = [sorted_iv[0].copy()]
    for iv in sorted_iv[1:]:
        if iv["start"] <= merged[-1]["end"]:
            merged[-1]["end"] = max(merged[-1]["end"], iv["end"])
            existing_kw = set(merged[-1].get("matched_keywords", []))
            existing_kw.update(iv.get("matched_keywords", []))
            merged[-1]["matched_keywords"] = list(existing_kw)
        else:
            merged.append(iv.copy())
    for m in merged:
        m["start"] = round(m["start"], 2)
        m["end"] = round(m["end"], 2)
        m.pop("source_text", None)
        m.pop("source_time", None)
    return merged


def flag_ad_candidates(
    transcript: dict,
    output_path: str,
    keywords: list[str] | None = None,
    pre_buffer: float = 5.0,
    post_buffer: float = 30.0,
) -> list[dict]:
    """Scan transcript for ad-related keywords, return candidate windows."""
    logger.info("Scanning transcript for ad keywords...")
    t0 = time.time()

    kw_list = keywords or AD_KEYWORDS_EN
    raw_hits = []

    for seg in transcript.get("segments", []):
        text_lower = seg["text"].lower()
        matched = [kw for kw in kw_list if kw in text_lower]
        if matched:
            raw_hits.append({
                "start": max(0, seg["start"] - pre_buffer),
                "end": seg["end"] + post_buffer,
                "hint": "sponsorship",
                "matched_keywords": matched,
                "source_text": seg["text"].strip(),
                "source_time": seg["start"],
            })

    candidates = _merge_overlapping(raw_hits)
    elapsed = time.time() - t0

    Path(output_path).parent.mkdir(parents=True, exist_ok=True)
    with open(output_path, "w", encoding="utf-8") as f:
        json.dump(candidates, f, ensure_ascii=False, indent=2)

    logger.info(
        f"Ad keyword scan complete: {len(candidates)} candidates "
        f"(from {len(raw_hits)} raw hits), {elapsed:.3f}s elapsed, saved to {output_path}"
    )
    return candidates


def _score_chunk_ocr(ocr_text: list[str]) -> tuple[float, list[str]]:
    """Return (ad_score in [0, 1], matched_terms)."""
    if not ocr_text:
        return 0.0, []
    joined = " | ".join(ocr_text).lower()
    matched = []

    for brand in AD_BRAND_LEXICON:
        if re.search(rf"\b{re.escape(brand)}\b", joined):
            matched.append(f"brand:{brand}")

    for pattern in AD_VISUAL_PATTERNS:
        m = re.search(pattern, joined)
        if m:
            matched.append(f"pattern:{m.group(0)}")

    # Unique match density → a promotional chunk usually triggers 2+ distinct signals
    unique_sigs = len(set(matched))
    score = min(1.0, unique_sigs / 3.0)
    return score, matched


def extract_visual_ad_hints(
    chunk_analyses: list[dict],
    output_path: str | None = None,
    min_score: float = 0.34,  # ≥ 1 distinct brand or URL + anything = ~0.34
) -> list[dict]:
    """Scan chunk_analyses OCR text for brand / URL / promo signals.

    Returns a list of ad candidate windows anchored to chunk boundaries with
    an attached `score` and `matched_terms` for downstream fusion to weigh.
    """
    hints: list[dict] = []
    for ca in chunk_analyses:
        ocr = ca.get("ocr_text", []) or []
        score, matched = _score_chunk_ocr(ocr)
        tone = ca.get("scene_tone", "").lower()

        # Scene tone "promotional" + any signal ⇒ bump the score
        if tone == "promotional" and matched:
            score = min(1.0, score + 0.15)

        if score >= min_score:
            hints.append({
                "start": round(float(ca.get("chunk_start", 0.0)), 2),
                "end": round(float(ca.get("chunk_end", 0.0)), 2),
                "hint": "visual_ad",
                "score": round(score, 2),
                "matched_terms": sorted(set(matched))[:10],
                "scene_tone": tone,
                "chunk_index": ca.get("chunk_index"),
            })

    if output_path:
        Path(output_path).parent.mkdir(parents=True, exist_ok=True)
        with open(output_path, "w", encoding="utf-8") as f:
            json.dump(hints, f, ensure_ascii=False, indent=2)

    logger.info(f"OCR visual-ad hints: {len(hints)} chunks flagged (min_score={min_score})")
    return hints


if __name__ == "__main__":
    import argparse

    logging.basicConfig(level=logging.INFO)

    parser = argparse.ArgumentParser(description="Scan transcript + OCR for ad signals")
    parser.add_argument("--transcript", help="Path to transcript.json (keyword scan)")
    parser.add_argument("--chunk-analyses", help="Path to chunk_analyses.json (OCR scan)")
    parser.add_argument("--output", default="output/ad_hints.json")
    parser.add_argument("--ocr-output", default="output/visual_ad_hints.json")
    args = parser.parse_args()

    if args.transcript:
        with open(args.transcript) as f:
            transcript = json.load(f)
        candidates = flag_ad_candidates(transcript, args.output)
        print(f"Keyword hints: {len(candidates)}")
        for c in candidates:
            print(f"  [{c['start']:.1f}s - {c['end']:.1f}s] {c['matched_keywords']}")

    if args.chunk_analyses:
        with open(args.chunk_analyses) as f:
            ca = json.load(f)
        vis = extract_visual_ad_hints(ca, args.ocr_output)
        print(f"Visual-OCR hints: {len(vis)}")
        for v in vis:
            print(f"  [{v['start']:.1f}s - {v['end']:.1f}s] score={v['score']} {v['matched_terms']}")
