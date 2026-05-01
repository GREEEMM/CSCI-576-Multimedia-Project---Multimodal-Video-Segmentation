"""Probe v2: compare brand_hint vs host_topic.

Hypothesis: a real ad's brand_hint should match the frames MORE than the
host video's topic. A hallucinated brand should match the frames LESS
(because the hallucination is grounded in host-topic visuals, not in
actual commercial structure).

For each ad segment:
  brand_sim = mean CLIP cos(brand_hint_text, frame)
  host_sim  = mean CLIP cos(host_topic_text, frame)
  margin = brand_sim - host_sim

Real ad: margin > 0 (brand description distinguishes the frames)
Hallucination: margin ≤ 0 (host topic explains the frames better)

host_topic_text comes from overview.json:topic_keywords (per-video, no GT).
"""
from __future__ import annotations
import json
import sys
from functools import lru_cache
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO))

OUT_DIR = REPO / "analyzer_v3" / "output"
GT_DIR = REPO.parent / "Project Material" / "video_info"
CLIP_CACHE = REPO / "analyzer_v3" / "cache" / "clip_embeddings"


@lru_cache(maxsize=1)
def _clip_text_model():
    import torch
    from transformers import CLIPModel, CLIPProcessor
    device = "mps" if torch.backends.mps.is_available() else (
        "cuda" if torch.cuda.is_available() else "cpu")
    proc = CLIPProcessor.from_pretrained("openai/clip-vit-base-patch32")
    model = CLIPModel.from_pretrained("openai/clip-vit-base-patch32").to(device).eval()

    def embed(texts):
        inputs = proc(text=texts, return_tensors="pt",
                      padding=True, truncation=True, max_length=77).to(device)
        with torch.no_grad():
            e = model.get_text_features(**inputs)
            if hasattr(e, "pooler_output"):
                e = e.pooler_output
            e = torch.nn.functional.normalize(e, dim=-1)
        return e.cpu().numpy()
    return embed


def load_video_clip(vid: str):
    p = CLIP_CACHE / f"clip_img_emb_{vid}.npz"
    d = np.load(p)
    return d["emb"], d["ts"]


def gt_ads(vid: str) -> list[tuple[float, float]]:
    p = GT_DIR / f"{vid}.json"
    if not p.exists():
        return []
    j = json.loads(p.read_text())
    return [(a["final_video_ad_start_seconds"],
             a["final_video_ad_end_seconds"]) for a in j.get("inserted_ads", [])]


def is_tp(pred_start: float, pred_end: float,
          gt: list[tuple[float, float]], iou_thresh: float = 0.7) -> bool:
    for gs, ge in gt:
        inter = max(0, min(pred_end, ge) - max(pred_start, gs))
        union = max(pred_end, ge) - min(pred_start, gs)
        iou = inter / union if union > 0 else 0
        if iou >= iou_thresh:
            return True
    return False


def host_topic_for(vid: str) -> str | None:
    overview_p = OUT_DIR / f"v3_{vid}" / "overview.json"
    if not overview_p.exists():
        return None
    o = json.loads(overview_p.read_text())
    keywords = o.get("topic_keywords") or []
    main = o.get("main_topic", "")
    if not keywords and not main:
        return None
    # Build a host-topic prompt: concatenate keywords with main topic
    parts = [main] + list(keywords)[:5]
    parts = [p for p in parts if p]
    return ", ".join(parts)


def main():
    embed_fn = _clip_text_model()
    rows = []

    for vid in [f"test_{i:03d}" for i in range(1, 13)]:
        seg_path = OUT_DIR / vid / "segments.json"
        if not seg_path.exists():
            continue
        host_topic = host_topic_for(vid)
        if host_topic is None:
            print(f"\n=== {vid}: NO OVERVIEW; skipping ===")
            continue
        segs = json.loads(seg_path.read_text())["segments"]
        ads = [s for s in segs if s.get("type") == "sponsorship"]
        if not ads:
            continue
        emb, ts = load_video_clip(vid)
        gts = gt_ads(vid)

        host_emb = embed_fn([host_topic])[0]   # (512,)

        print(f"\n=== {vid} (host: {host_topic[:60]!r}) ===")
        print(f"{'span':<14} {'tp?':>4} {'brand_s':>8} {'host_s':>7} "
              f"{'margin':>8}  brand_hint")
        for a in ads:
            mask = (ts >= a["start"]) & (ts <= a["end"])
            if not mask.any():
                continue
            frames = emb[mask]
            brand_text = a.get("title", "").strip() or "an advertisement"
            brand_emb = embed_fn([brand_text])[0]   # (512,)
            sim_brand = (frames @ brand_emb).mean()
            sim_host = (frames @ host_emb).mean()
            margin = sim_brand - sim_host
            tp = is_tp(a["start"], a["end"], gts)
            tag = "TP" if tp else "FP"
            row = {
                "vid": vid, "tp": tp,
                "start": a["start"], "end": a["end"],
                "brand_hint": a.get("title", ""),
                "brand_sim": float(sim_brand),
                "host_sim": float(sim_host),
                "margin": float(margin),
            }
            rows.append(row)
            print(f"  [{a['start']:.0f},{a['end']:.0f}]  {tag:>3}  "
                  f"{sim_brand:>+8.4f}  {sim_host:>+7.4f}  {margin:>+8.4f}  "
                  f"{a.get('title','')[:55]}")

    # Summary
    print(f"\n\n{'='*70}\nSummary:")
    tp_rows = [r for r in rows if r["tp"]]
    fp_rows = [r for r in rows if not r["tp"]]
    print(f"  TP n={len(tp_rows)}: margin μ={np.mean([r['margin'] for r in tp_rows]):+.4f}  "
          f"σ={np.std([r['margin'] for r in tp_rows]):.4f}  "
          f"min={min(r['margin'] for r in tp_rows):+.4f}  "
          f"max={max(r['margin'] for r in tp_rows):+.4f}")
    print(f"  FP n={len(fp_rows)}: margin μ={np.mean([r['margin'] for r in fp_rows]):+.4f}  "
          f"σ={np.std([r['margin'] for r in fp_rows]):.4f}  "
          f"min={min(r['margin'] for r in fp_rows):+.4f}  "
          f"max={max(r['margin'] for r in fp_rows):+.4f}")

    # How many TPs would be dropped at FP-min threshold?
    if fp_rows:
        fp_max_margin = max(r["margin"] for r in fp_rows)
        tps_below = sum(1 for r in tp_rows if r["margin"] <= fp_max_margin)
        print(f"\n  At threshold = max(FP margin) = {fp_max_margin:+.4f}:")
        print(f"    drops {tps_below}/{len(tp_rows)} TPs ({tps_below/len(tp_rows)*100:.0f}%)")
        print(f"    drops {len(fp_rows)}/{len(fp_rows)} FPs (100%)")

    out_p = Path(__file__).parent / "probe_v2_results.json"
    out_p.write_text(json.dumps(rows, indent=2))
    print(f"\n  saved: {out_p}")


if __name__ == "__main__":
    main()
