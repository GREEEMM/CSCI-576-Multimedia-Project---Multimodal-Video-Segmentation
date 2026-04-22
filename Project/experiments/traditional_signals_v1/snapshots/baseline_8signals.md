# Snapshot: baseline 8-signal pipeline + CLIP rerank

Frozen state as of the best-tuned config before experimenting with
visual_outlier added to Layer 1.

## Config

**Layer 1** (`config.py`):
```python
weights = {
    "scene_cuts": 0.20, "audio_loudness": 0.05, "black_frames": 0.15,
    "repetition": 0.00, "speech_music": 0.05, "encoding_discontinuity": 0.15,
    "ocr_text": 0.10, "clap_audio": 0.25,
}
fuse_threshold = 0.30
merge_gap_s = 10.0
min_segment_s = 5.0
```

**Layer 2** (`rerank_clip.py`):
```python
DROP_THR = -0.02        # margin_mean ≤ this → drop
PROG_DROP = 0.265       # prog_mean ≥ this → drop
FRAME_MARGIN_THR = -0.035
FRAME_PROG_THR = 0.285
SMOOTH_W = 3
MIN_REFINED_S = 5.0
```

**Layer 2.5 combined score**:
```
combined = margin_mean + 0.10 * fused_score
thr = 0.045
```

## Stage-by-stage results

| Stage | P | R | F1 | mIoU | candidates |
|---|---|---|---|---|---|
| Layer 1 only | 0.33 | 1.00 | 0.48 | 0.78 | 57 |
| Layer 1 + Layer 2 drop | 0.46 | 1.00 | 0.61 | 0.79 | 39 |
| Layer 1 + 2 + combined thr | **0.92** | **0.73** | **0.81** | — | 12 |

## Per-video final (α=0.10, thr=0.045)

| video | pred | TP | FP | FN | P | R | F1 |
|---|---|---|---|---|---|---|---|
| test_001 | 3 | 3 | 0 | 0 | 1.00 | 1.00 | 1.00 |
| test_002 | 2 | 2 | 0 | 1 | 1.00 | 0.67 | 0.80 |
| test_003 | 1 | 1 | 0 | 2 | 1.00 | 0.33 | 0.50 |
| test_004 | 4 | 3 | 1 | 0 | 0.75 | 1.00 | 0.86 |
| test_005 | 2 | 2 | 0 | 1 | 1.00 | 0.67 | 0.80 |
| **total** | **12** | **11** | **1** | **4** | **0.92** | **0.73** | **0.81** |

## Known FNs (misses)

| video | seg | combined | reason |
|---|---|---|---|
| test_002 | [1125-1176] | 0.044 | missed by 0.001 (brittle threshold) |
| test_003 | [386-455] | 0.029 | animation, low margin |
| test_003 | [846-918] | 0.023 | animation, low margin |
| test_005 | [674-732] | 0.031 | margin below threshold |

## Known FP

| video | seg | combined | notes |
|---|---|---|---|
| test_004 | [1317-1354] | 0.047 | program content visually ad-like |
