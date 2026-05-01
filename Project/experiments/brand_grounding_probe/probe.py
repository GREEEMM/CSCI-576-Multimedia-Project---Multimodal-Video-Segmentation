"""Probe: do CLIP similarity scores between brand_hint text and the ad
segment's frames distinguish real brands from VLM hallucinations?

Hypothesis: a real ad's brand description matches the visible content across
multiple frames (e.g. "iPhone advertisement with split-screen" → CLIP sees
phones consistently). A hallucinated brand description matches inconsistently
(e.g. t003 [1745,1771] "weapon sales overlay with diamond logo" → game UI
shows weapons & diamonds but CLIP doesn't see "advertisement" structure).

Measures per ad segment:
  - brand_sim_mean: avg CLIP cosine of brand_hint text vs frames
  - generic_sim_mean: avg CLIP cosine of "a video frame" text vs frames
  - margin = brand_sim_mean - generic_sim_mean
  - n_frames

Compares known-TP ads vs known-FP ads (per Day 9 eval).

No threshold tuning here — this just prints a distribution. Threshold (if
worth adding) is decided after looking at the data.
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
    """Load CLIP text encoder once. Returns embed(texts) → (N, 512) np.ndarray."""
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
    return d["emb"], d["ts"]   # (N, 512), (N,)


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


def probe_segment(emb: np.ndarray, ts: np.ndarray,
                  seg_start: float, seg_end: float,
                  brand_hint: str, embed_fn) -> dict:
    """Compute CLIP similarities for one ad segment."""
    mask = (ts >= seg_start) & (ts <= seg_end)
    if not mask.any():
        return {"n_frames": 0}
    frames = emb[mask]   # (n, 512)

    # Text prompts
    brand_text = brand_hint.strip() or "an advertisement"
    generic_text = "a video frame"
    texts = [brand_text, generic_text]
    text_emb = embed_fn(texts)   # (2, 512)
    sim_brand = (frames @ text_emb[0])       # (n,)
    sim_generic = (frames @ text_emb[1])     # (n,)
    margin = sim_brand - sim_generic
    return {
        "n_frames": int(frames.shape[0]),
        "brand_mean": float(sim_brand.mean()),
        "brand_max": float(sim_brand.max()),
        "brand_min": float(sim_brand.min()),
        "generic_mean": float(sim_generic.mean()),
        "margin_mean": float(margin.mean()),
        "margin_max": float(margin.max()),
        "margin_min": float(margin.min()),
    }


def main():
    embed_fn = _clip_text_model()
    rows = []

    for vid in [f"test_{i:03d}" for i in range(1, 13)]:
        seg_path = OUT_DIR / vid / "segments.json"
        if not seg_path.exists():
            continue
        segs = json.loads(seg_path.read_text())["segments"]
        ads = [s for s in segs if s.get("type") == "sponsorship"]
        if not ads:
            continue
        emb, ts = load_video_clip(vid)
        gts = gt_ads(vid)
        print(f"\n=== {vid} ({len(ads)} sponsorship preds, {len(gts)} GT) ===")
        print(f"{'span':<14} {'tp?':>4} {'frames':>6} {'brand':>6} {'gen':>6} "
              f"{'margin':>7} brand_hint")
        for a in ads:
            sc = probe_segment(emb, ts, a["start"], a["end"],
                               a.get("title", ""), embed_fn)
            tp = is_tp(a["start"], a["end"], gts)
            tag = "TP" if tp else "FP"
            row = {
                "vid": vid, "tp": tp,
                "start": a["start"], "end": a["end"],
                "brand_hint": a.get("title", ""),
                **sc,
            }
            rows.append(row)
            if sc.get("n_frames", 0) == 0:
                print(f"  [{a['start']:.0f},{a['end']:.0f}]  {tag:>3}  "
                      f"(no frames)  {a.get('title','')[:50]}")
                continue
            print(f"  [{a['start']:.0f},{a['end']:.0f}]  {tag:>3}  "
                  f"{sc['n_frames']:>6}  "
                  f"{sc['brand_mean']:>6.3f}  {sc['generic_mean']:>6.3f}  "
                  f"{sc['margin_mean']:+7.3f}  {a.get('title','')[:55]}")

    # Summary by TP/FP
    print(f"\n\n{'='*70}\nSummary across all 12 videos:")
    tp_rows = [r for r in rows if r["tp"] and r.get("n_frames", 0) > 0]
    fp_rows = [r for r in rows if not r["tp"] and r.get("n_frames", 0) > 0]
    print(f"  TP: n={len(tp_rows)}")
    if tp_rows:
        margins = [r["margin_mean"] for r in tp_rows]
        brands = [r["brand_mean"] for r in tp_rows]
        print(f"     brand_mean  μ={np.mean(brands):+.3f}  σ={np.std(brands):.3f}  min={min(brands):+.3f}")
        print(f"     margin_mean μ={np.mean(margins):+.3f}  σ={np.std(margins):.3f}  min={min(margins):+.3f}")
    print(f"  FP: n={len(fp_rows)}")
    if fp_rows:
        margins = [r["margin_mean"] for r in fp_rows]
        brands = [r["brand_mean"] for r in fp_rows]
        print(f"     brand_mean  μ={np.mean(brands):+.3f}  σ={np.std(brands):.3f}  max={max(brands):+.3f}")
        print(f"     margin_mean μ={np.mean(margins):+.3f}  σ={np.std(margins):.3f}  max={max(margins):+.3f}")

    # Save raw
    out_p = Path(__file__).parent / "probe_results.json"
    out_p.write_text(json.dumps(rows, indent=2))
    print(f"\n  saved raw: {out_p}")


if __name__ == "__main__":
    main()
