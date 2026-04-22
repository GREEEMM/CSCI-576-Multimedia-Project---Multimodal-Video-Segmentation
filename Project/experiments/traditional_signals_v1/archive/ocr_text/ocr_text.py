"""OCR overlay density + ad-keyword/regex hits.
Ads typically have heavy on-screen text: brand, price, URL, phone."""
from __future__ import annotations
from pathlib import Path
import re
import numpy as np
import cv2
from .base import SignalTrack
from ._util import ffprobe_duration, make_bins, minmax_norm


AD_PATTERNS = [
    re.compile(r"\b(?:\$|€|£|¥)\s?\d", re.I),           # price
    re.compile(r"\b\d{3}[-.\s]?\d{3}[-.\s]?\d{4}\b"),    # phone
    re.compile(r"\b1[-.\s]?800[-.\s]?\d{3}[-.\s]?\d{4}\b"),
    re.compile(r"\b(?:www\.|\.com|\.net|\.org|\.io)\b", re.I),
    re.compile(r"\b(?:call now|limited time|free|sale|offer|buy|shop|discount|"
               r"promo|coupon|visit|order|subscribe)\b", re.I),
    re.compile(r"(广告|促销|限时|免费|立即|抢购|优惠|正品)"),
]


_engine = None
def _get_engine():
    global _engine
    if _engine is None:
        from rapidocr_onnxruntime import RapidOCR
        _engine = RapidOCR()
    return _engine


def _score_frame(img, ocr) -> tuple[float, int]:
    h, w = img.shape[:2]
    if max(h, w) > 720:
        scale = 720 / max(h, w)
        img = cv2.resize(img, (int(w * scale), int(h * scale)))
    result, _ = ocr(img)
    if not result:
        return 0.0, 0
    text_blob = " ".join(r[1] for r in result)
    num_regions = len(result)
    pattern_hits = sum(bool(p.search(text_blob)) for p in AD_PATTERNS)
    # density ∝ region count; pattern_hits dominates when present.
    score = min(1.0, num_regions / 8.0) * 0.4 + min(1.0, pattern_hits / 2.0) * 0.6
    return float(score), num_regions


def extract(video_path: Path, cfg) -> SignalTrack:
    duration = ffprobe_duration(video_path)
    N = make_bins(duration, cfg.hop_seconds)

    sample_hop_s = getattr(cfg, "ocr_sample_hop_s", 5.0)
    cap = cv2.VideoCapture(str(video_path))
    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    step = max(1, int(round(fps * sample_hop_s)))

    ocr = _get_engine()
    conf = np.zeros(N, dtype=np.float32)
    hits = np.zeros(N, dtype=np.int32)
    events = []
    i = 0
    while True:
        ok, frame = cap.read()
        if not ok:
            break
        if i % step == 0:
            t = i / fps
            s, nr = _score_frame(frame, ocr)
            idx = min(int(t / cfg.hop_seconds), N - 1)
            conf[idx] = max(conf[idx], s)
            hits[idx] = 1
            if s > 0.3:
                events.append({"t": round(t, 2), "score": round(s, 3), "n": nr})
        i += 1
    cap.release()

    # Forward-fill sampled bins onto their neighborhood so the track isn't sparse.
    fill_span = max(1, int(sample_hop_s / cfg.hop_seconds))
    filled = conf.copy()
    last = 0.0
    last_age = fill_span + 1
    for k in range(N):
        if hits[k]:
            last = conf[k]; last_age = 0
        else:
            last_age += 1
            if last_age <= fill_span:
                filled[k] = last
    # Smooth once.
    win = 3
    filled = np.convolve(filled, np.ones(win) / win, mode="same").astype(np.float32)

    return SignalTrack(
        name="ocr_text", hop_seconds=cfg.hop_seconds,
        confidence=filled, events=events,
        meta={"sample_hop_s": sample_hop_s, "sampled_frames": int(hits.sum())},
    )
