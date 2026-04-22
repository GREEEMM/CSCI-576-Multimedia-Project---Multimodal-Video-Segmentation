"""Dump pre/post frames for a specific (video, ad_index) to eyeball."""
import json
import sys
from pathlib import Path

from probe import extract_frame, compare, GT_DIR, VIDEOS_DIR, HERE, DELTAS
from PIL import Image

OUT = HERE / "output" / "debug"
OUT.mkdir(parents=True, exist_ok=True)


def dump(video_id: str, ad_index: int):
    gt = json.loads((GT_DIR / f"{video_id}.json").read_text())
    ad = next(a for a in gt["inserted_ads"] if a["ad_index"] == ad_index)
    s = ad["final_video_ad_start_seconds"]
    e = ad["final_video_ad_end_seconds"]
    vid = VIDEOS_DIR / f"{video_id}.mp4"

    print(f"{video_id} ad{ad_index}: s={s:.3f} e={e:.3f}")
    for delta in DELTAS:
        f1 = extract_frame(vid, s - delta)
        f2 = extract_frame(vid, e + delta)
        if f1 is None or f2 is None:
            print(f"  δ={delta}: extract failed")
            continue
        m = compare(f1, f2)
        p1 = OUT / f"{video_id}_ad{ad_index}_d{delta}_pre.png"
        p2 = OUT / f"{video_id}_ad{ad_index}_d{delta}_post.png"
        Image.fromarray(f1).save(p1)
        Image.fromarray(f2).save(p2)
        print(f"  δ={delta}: dHash={m['dhash']} mse={m['mse']:.2f} cos={m['cos']:.4f}  -> {p1.name}, {p2.name}")


if __name__ == "__main__":
    targets = [("test_003", 1), ("test_003", 2), ("test_003", 3)]
    if len(sys.argv) == 3:
        targets = [(sys.argv[1], int(sys.argv[2]))]
    for v, a in targets:
        dump(v, a)
