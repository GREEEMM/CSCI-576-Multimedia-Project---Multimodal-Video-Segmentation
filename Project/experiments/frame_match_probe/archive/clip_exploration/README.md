# CLIP exploration (archived)

Superseded by `frame_match.py` in the parent directory.

These files explored using CLIP ViT-B/32 image embeddings at 2 s hop for
boundary-match ad detection. Approach was sound, but pixel-level dHash
(`frame_match.py`) turned out to be strictly better:

| metric | CLIP self_match | frame_match |
|---|---|---|
| best F1 | 0.39 | 0.37 |
| R=1.0 FP count | 207 | 514 |
| boundary drift median | 3.1 s | **0.3 s** |
| boundary drift max | 112 s | 50 s |
| end-to-end time | ~5 min | ~3 min |
| dependencies | CLIP model (~600 MB) | opencv only |

Since ads are spliced frame-exactly (no re-encoding, `ffmpeg -c copy`),
the semantic robustness CLIP provides is unnecessary — pixel-level dHash
already locks onto the exact splice neighbors. CLIP's 2 s sampling also
gave coarse boundary estimates (max 112 s drift), while 0.2 s dHash
sampling gives frame-precise boundaries (max 8 s).

Kept here for:
- reproducibility of the comparison
- reference if we ever need semantic matching for a different splice type

## Contents

- `self_match.py` — CLIP self-matching ad detector with tiered (sim_min,
  contrast_min) acceptance. Depends on `traditional_signals/output/
  clip_img_emb_*.npz` cache (computed by that experiment's
  `rerank_clip.py`).
- `iou_compare.py` — side-by-side IoU quality comparison at multiple
  threshold configurations. Imports both `self_match` and the current
  `frame_match` for direct comparison. If run after archiving, adjust
  the `import self_match` path.
