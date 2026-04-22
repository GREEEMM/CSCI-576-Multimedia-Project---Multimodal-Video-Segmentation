"""Find the TPs with worst IoU at Frame R=1.0 config and explain why."""
import numpy as np
import frame_match as FM


def iou(a, b):
    inter = max(0.0, min(a[1], b[1]) - max(a[0], b[0]))
    union = max(a[1], b[1]) - min(a[0], b[0])
    return inter / union if union > 0 else 0.0


def main():
    videos = sorted(p.stem for p in FM.VIDEOS_DIR.glob("test_*.mp4"))
    out = []
    for v in videos:
        bits, ts = FM.sample_hashes(FM.VIDEOS_DIR / f"{v}.mp4")
        H = FM.pairwise_hamming(bits)
        cands = FM.detect(H, ts, dhash_max=96, top_k=5)
        filt = FM.apply_filters(cands, 96, 40)
        kept = FM.dedup(filt)
        gt = FM.load_gt(v)
        matched = set()
        for p in kept:
            best_gi, best_iou = -1, 0.0
            for gi, g in enumerate(gt):
                if gi in matched:
                    continue
                i_ = iou((p.t_start, p.t_end), g)
                if i_ > best_iou:
                    best_iou, best_gi = i_, gi
            if best_gi >= 0 and best_iou >= 0.3:
                matched.add(best_gi)
                out.append((best_iou, v, (p.t_start, p.t_end), gt[best_gi],
                            p.dhash, p.inside_dhash, p.contrast))
    out.sort(key=lambda x: x[0])
    print(f"{'IoU':>5} | {'video':<9} | {'predicted':<22} | "
          f"{'GT':<22} | {'ad_dur':>6} | dhash | inside | contrast")
    print("-" * 110)
    for io, v, p, g, dh, ins, cn in out[:10]:
        ad_dur = g[1] - g[0]
        print(f"{io:5.2f} | {v:<9} | [{p[0]:6.1f},{p[1]:7.1f}]      | "
              f"[{g[0]:6.1f},{g[1]:7.1f}]      | {ad_dur:6.1f} | {dh:5d} | "
              f"{ins:6.1f} | {cn:8.1f}")


if __name__ == "__main__":
    main()
