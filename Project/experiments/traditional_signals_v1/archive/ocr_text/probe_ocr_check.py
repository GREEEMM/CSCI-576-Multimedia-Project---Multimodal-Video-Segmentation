"""Sample frames at known ad vs non-ad timestamps, dump raw OCR text.
Goal: verify the OCR engine is reading correctly and see what VLM would see."""
from __future__ import annotations
import json
from pathlib import Path
import cv2

from .config import VIDEOS_DIR, GT_DIR
from .signals.ocr_text import _get_engine, AD_PATTERNS

VIDS = ["test_001", "test_002", "test_003", "test_004", "test_005"]


def sample_frame(video_path: Path, t: float):
    cap = cv2.VideoCapture(str(video_path))
    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    cap.set(cv2.CAP_PROP_POS_FRAMES, int(t * fps))
    ok, frame = cap.read()
    cap.release()
    return frame if ok else None


def ocr_frame(frame, ocr):
    import numpy as np
    h, w = frame.shape[:2]
    if max(h, w) > 720:
        s = 720 / max(h, w)
        frame = cv2.resize(frame, (int(w * s), int(h * s)))
    result, _ = ocr(frame)
    if not result:
        return []
    return [(round(float(r[2]), 2), r[1]) for r in result]  # (conf, text)


def main():
    ocr = _get_engine()
    for vid in VIDS:
        print(f"\n========== {vid} ==========")
        video = VIDEOS_DIR / f"{vid}.mp4"
        gt_file = GT_DIR / f"{vid}.json"
        gt = json.loads(gt_file.read_text())
        ad_segs = [(s["final_video_start_seconds"], s["final_video_end_seconds"])
                   for s in gt["timeline_segments"] if s["type"] == "ad"]

        # Probe: middle of each ad + some non-ad points
        for i, (s, e) in enumerate(ad_segs):
            t = (s + e) / 2
            frame = sample_frame(video, t)
            if frame is None:
                print(f"  [AD{i+1} @ {t:.0f}s]  (no frame)"); continue
            texts = ocr_frame(frame, ocr)
            blob = " ".join(t[1] for t in texts)
            hits = sum(bool(p.search(blob)) for p in AD_PATTERNS)
            print(f"  [AD{i+1} @ {t:.0f}s] regions={len(texts)} pattern_hits={hits}")
            for conf, txt in texts[:8]:
                print(f"      {conf:.2f}  {txt}")

        # One or two non-ad samples (skip first 30s intro)
        if ad_segs:
            non_ad_t = max(30.0, ad_segs[0][0] - 60.0)
        else:
            non_ad_t = 60.0
        frame = sample_frame(video, non_ad_t)
        if frame is not None:
            texts = ocr_frame(frame, ocr)
            blob = " ".join(t[1] for t in texts)
            hits = sum(bool(p.search(blob)) for p in AD_PATTERNS)
            print(f"  [non-ad @ {non_ad_t:.0f}s] regions={len(texts)} pattern_hits={hits}")
            for conf, txt in texts[:8]:
                print(f"      {conf:.2f}  {txt}")


if __name__ == "__main__":
    main()
