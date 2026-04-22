"""CLI entry: extract signals, fuse, evaluate, dump JSON report."""
from __future__ import annotations
import argparse
import json
import time
import traceback
from pathlib import Path

from .config import Config, VIDEOS_DIR, GT_DIR, OUTPUT_DIR
from .signals import REGISTRY
from .fusion import fuse
from .evaluate import evaluate


def run_one(video_id: str, cfg: Config, only: list[str] | None = None) -> dict:
    video_path = VIDEOS_DIR / f"{video_id}.mp4"
    gt_path = GT_DIR / f"{video_id}.json"

    tracks = {}
    for name, extract in REGISTRY.items():
        if only and name not in only:
            continue
        t0 = time.time()
        try:
            tracks[name] = extract(video_path, cfg)
            print(f"  [{name}] ok in {time.time()-t0:.1f}s "
                  f"(len={len(tracks[name].confidence)}, meta={tracks[name].meta})")
        except Exception as e:
            print(f"  [{name}] FAILED: {e}")
            traceback.print_exc()

    fused, segments = fuse(tracks, cfg)
    report = evaluate(segments, gt_path) if gt_path.exists() else None

    if report:
        print(f"  → P={report.precision:.2f} R={report.recall:.2f} "
              f"F1={report.f1:.2f} mIoU={report.mean_iou:.2f} "
              f"(pred={len(segments)}, gt={len(report.per_ad)})")
        for a in report.per_ad:
            print(f"    gt[{a['gt_start']:.1f}-{a['gt_end']:.1f}] "
                  f"iou={a['best_iou']:.2f} matched={a['matched']}")

    # Slim per-video output: keep segments + eval report + signal meta
    # (drop the raw per-bin track arrays — >10k floats × 7 signals each).
    out = {
        "video_id": video_id,
        "hop_seconds": cfg.hop_seconds,
        "signal_meta": {n: {"events": t.events, "meta": t.meta}
                        for n, t in tracks.items()},
        "segments": [s.to_dict() for s in segments],
        "report": report.to_dict() if report else None,
    }
    OUTPUT_DIR.mkdir(exist_ok=True)
    (OUTPUT_DIR / f"{video_id}.json").write_text(json.dumps(out, indent=2))
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--video", help="video id, e.g. test_001")
    ap.add_argument("--all", action="store_true")
    ap.add_argument("--only", help="comma-separated signal names")
    args = ap.parse_args()

    cfg = Config()
    only = args.only.split(",") if args.only else None

    if args.all:
        ids = sorted(p.stem for p in VIDEOS_DIR.glob("test_*.mp4"))
    else:
        assert args.video, "pass --video <id> or --all"
        ids = [args.video]

    summaries = []
    for vid in ids:
        print(f"=== {vid} ===")
        r = run_one(vid, cfg, only=only)
        if r.get("report"):
            summaries.append((vid, r["report"]))

    if len(summaries) > 1:
        print("\n=== Summary ===")
        print(f"{'video':12s} {'P':>5s} {'R':>5s} {'F1':>5s} {'mIoU':>5s}")
        for vid, rep in summaries:
            print(f"{vid:12s} {rep['precision']:.2f}  {rep['recall']:.2f}  "
                  f"{rep['f1']:.2f}  {rep['mean_iou']:.2f}")


if __name__ == "__main__":
    main()
