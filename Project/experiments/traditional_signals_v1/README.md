# Traditional Signals Experiment — v1

Three-layer ad-detection pipeline. No VLM. Seven orthogonal signals fused into
high-recall candidate segments, then reranked with CLIP zero-shot vision-language
scoring, then filtered by a combined-score threshold.

> **Superseded by `traditional_signals_v2/`** — v2 adds a boundary-refinement
> step (Layer 1.5) using pixel-level self-match. At strict IoU thresholds
> (≥ 0.7) v2 F1 is 0.53 vs v1's 0.36. Kept here for comparison and reproducibility.

## Architecture

```
video
  │
  ▼
┌─────────────────────────────────────────┐
│ Layer 1: 7-signal fusion (pipeline)     │
│   scene_cuts, audio_loudness,           │
│   black_frames, repetition,             │
│   speech_music, encoding_discontinuity, │
│   clap_audio                            │
│                                         │
│   → weighted sum → threshold → merge →  │
│   → min-length filter                   │
└─────────────────────────────────────────┘
  │ 101 candidate segments (coverage R=1.00, 30/30 GT ads)
  ▼
┌─────────────────────────────────────────┐
│ Layer 2: CLIP rerank (FP filter)        │
│   For each candidate:                   │
│     frame embeddings × ad/program text  │
│     → margin = cos(ad) - cos(program)   │
│     → drop if margin low or prog high   │
│     → trim edges                        │
└─────────────────────────────────────────┘
  │ 71 survive (30 dropped) — coverage R still 1.00
  ▼
┌─────────────────────────────────────────┐
│ Layer 2.5: Combined-score threshold     │
│   combined = margin + 0.10 × fused      │
│   keep if combined ≥ 0.045              │
└─────────────────────────────────────────┘
  │ 29 predictions (decision=ad); 42 in sub bucket
  ▼
 Final: P=0.76, R=0.73, F1=0.75  (at IoU ≥ 0.3; 9 videos, 30 GT ads)
       Real-quality metric at IoU ≥ 0.7: P=0.55, R=0.53, F1=0.54
```

The F1=0.75 number is at the **loose IoU ≥ 0.3 match threshold**. 12 of the
22 "TPs" have boundary IoU < 0.7 against GT — the predicted segment only
matches by being wide enough to cover the ad. See the *Known weaknesses*
section below and [v2](../traditional_signals_v2/) for the boundary fix.

## Layer 1: 7-signal fusion

Each signal produces a `[0,1]` per-bin confidence track at 1 s hop.


| Signal                   | Weight | Modality       | Intuition                                                                 |
| ------------------------ | ------ | -------------- | ------------------------------------------------------------------------- |
| `scene_cuts`             | 0.20   | visual         | Ads have higher shot-change density (PySceneDetect, 10 s sliding window). |
| `audio_loudness`         | 0.05   | audio          | RMS loudness + silence-gap boost near transitions.                        |
| `black_frames`           | 0.15   | visual         | ffmpeg blackdetect, linear decay in neighborhood.                         |
| `repetition`             | 0.00   | structural     | dHash self-similarity. Disabled (ads don't repeat in this dataset).       |
| `speech_music`           | 0.05   | audio          | librosa `spectral_flatness`. Weak proxy; kept small.                      |
| `encoding_discontinuity` | 0.15   | metadata       | ffprobe packet bitrate + keyframe rolling-median-dev.                     |
| `clap_audio`             | 0.25   | audio semantic | Zero-shot CLAP: ad vs program acoustic prompt sets, 10 s windows.         |


`ocr_text` was removed — RapidOCR+regex gave low recall (2 of 15 true ads had
recognizable text) and regex patterns ignored brand names, making the signal
neutral-at-best noise. OCR will be delegated to Qwen3-VL in Layer 3. See
[archive/ocr_text/](archive/ocr_text/).

**Fusion** ([fusion.py](fusion.py)):

1. Weighted mean across signals → single fused track
2. Binarize at `fuse_threshold = 0.30`
3. Merge runs separated by ≤ `merge_gap_s = 10` s
4. Drop runs shorter than `min_segment_s = 5` s

Layer 1 posture: **high-recall candidate generator**. Precision is sacrificed to
ensure every real ad enters the candidate set.

## Layer 2: CLIP zero-shot rerank

Uses cached CLIP ViT-B/32 image embeddings (per-2 s frame, produced once and
cached to `output/clip_img_emb_<vid>.npz`). No re-inference during rerank.

**Prompts** ([rerank_clip.py](rerank_clip.py)):

- 10 `AD_PROMPTS` — product close-ups, brand mascots, price overlays, etc.
- 10 `PROGRAM_PROMPTS` — drama scenes, news anchors, variety shows, etc.

Text embeddings are encoded once and cached in process.

**Per-segment scoring** — for each candidate `[start, end]`:

- Slice frame embeddings falling in the range
- Per frame: `sim_ad = max over AD prompts`, `sim_pg = max over PROGRAM prompts`, `margin = sim_ad - sim_pg`
- Aggregate: `{ad_mean, ad_max, ad_min, prog_mean, prog_max, prog_min, margin_mean, margin_max, margin_min}`

**Classification**:

- `margin_mean ≤ -0.02` **or** `prog_mean ≥ 0.265` → **drop**
- `margin_mean ≥ 0.06` → **keep** (unused in practice — AD margin distribution overlaps non-AD)
- otherwise → **uncertain**

**Boundary refinement** (edge trimming only, never reshapes middle):

- Smooth per-frame `margin` and `sim_pg` with 3-frame moving average
- Find first and last frame where `margin > -0.035` and `sim_pg < 0.285`
- Trim segment to that range; fall back to original if trimmed < 5 s

## Layer 2.5: Combined-score threshold

The two scores available per segment — Layer 1 `fused` and Layer 2 `margin_mean` —
are **complementary**:

- `fused` separates `test_002 / test_004 / test_005` cleanly but fails on `test_001 / test_003`
- `margin` separates `test_001` but fails on `test_004` (program style close to ads)

Final score:

```
combined = margin_mean + 0.10 × fused_score
keep if combined ≥ 0.045
```

With α=0.10 the weaker signal gets a lift from the stronger one, without
either dominating.

## Results (9 test videos, 30 ads)

Two test sets merged:

- `test_001`–`test_005`: original dataset (mixed-style)
- `test_006`–`test_009`: **self-constructed dataset** — TED talks, Nature earth, Anime, News, etc. as base  
program with real commercial ads (Heinz, McDonald's, IKEA, etc.) inserted  
at known timestamps.

### Three recall numbers to keep straight

The pipeline has a coverage stage and a decision stage, and within the
decision stage the match-quality threshold matters a lot:

- **Layer 1 candidate-coverage R** (IoU ≥ 0.3): fraction of GT ads that have
at least one surviving candidate overlapping them. Upper bound on anything
downstream can recover. **All 9 videos, all 30 ads covered → R = 1.00.**
- **Final-decision R at IoU ≥ 0.3** (after L2.5): what the headline F1 uses.
**R = 0.73.**
- **Final-decision R at IoU ≥ 0.7** (tight boundary match): how many
predicted segments actually closely match GT. **R = 0.53.**

Two gaps to understand:

1. `1.00 → 0.73` (at IoU ≥ 0.3): the L2.5 threshold drops 8 GT ads — they're
in the candidate pool but sit below the 0.045 combined-score threshold.
2. `0.73 → 0.53` (tightening IoU from 0.3 to 0.7): of the 22 "TPs" at IoU ≥
0.3, 6 have boundaries so loose they fail a realistic overlap criterion
— they counted as TPs only because the predicted segment was 2-3× wider
than the actual ad and happened to cover it.

### TP boundary quality

IoU distribution of the 22 final TPs:

```
min = 0.32     5% = 0.43     median = 0.87     95% = 0.96
```

Three worst TPs (all technical matches, practical misses):

| video    | GT span            | predicted            | width | IoU  |
| -------- | ------------------ | -------------------- | ----- | ---- |
| test_003 | `[1447, 1477]` 30s | `[1384, 1477]` 93s   | 3.1×  | 0.32 |
| test_005 | `[151, 196]` 45s   | `[140, 244]` 104s    | 2.3×  | 0.43 |
| test_009 | `[119, 164]` 45s   | `[97, 181]` 84s      | 1.9×  | 0.55 |

The CLIP rerank at Layer 2 picks the right segments; what it cannot do is
**tighten** Layer 1's boundaries. That gap is what v2's Layer 1.5 addresses.

### Per-video final decision (α=0.10, thr=0.045)


| video     | content   | pred   | TP     | FP    | FN    | P        | R        | F1       |
| --------- | --------- | ------ | ------ | ----- | ----- | -------- | -------- | -------- |
| test_001  | mixed     | 4      | 3      | 1     | 0     | 0.75     | 1.00     | 0.86     |
| test_002  | mixed     | 3      | 3      | 0     | 0     | 1.00     | 1.00     | **1.00** |
| test_003  | animation | 3      | 1      | 2     | 2     | 0.33     | 0.33     | 0.33     |
| test_004  | mixed     | 4      | 3      | 1     | 0     | 0.75     | 1.00     | 0.86     |
| test_005  | mixed     | 2      | 2      | 0     | 1     | 1.00     | 0.67     | 0.80     |
| test_006  | mixed     | 4      | 3      | 1     | 0     | 0.75     | 1.00     | 0.86     |
| test_007  | mixed     | 3      | 3      | 0     | 1     | 1.00     | 0.75     | 0.86     |
| test_008  | animation | 1      | 1      | 0     | 3     | 1.00     | 0.25     | 0.40     |
| test_009  | mixed     | 6      | 3      | 3     | 1     | 0.50     | 0.75     | 0.60     |
| **total** |           | **29** | **22** | **7** | **8** | **0.76** | **0.73** | **0.75** |


Layer 1 coverage stays **1.00 on every video** (at IoU ≥ 0.3) — the
candidate pool always contains every GT ad. The F1 drop from 1.00 coverage
to 0.75 final has two components: the Layer 2.5 threshold dropping 8 ads,
and the boundary sloppiness that inflates the remaining 22 TPs at IoU ≥ 0.3
but only 16 at IoU ≥ 0.7.

Per-video F1 at IoU ≥ 0.7 (stricter, practical-match metric):

| video     | TP@0.3 / TP@0.7 | F1@0.3 | F1@0.7 |
| --------- | --------------- | ------ | ------ |
| test_001  | 3 / 2           | 0.86   | 0.57   |
| test_002  | 3 / 2           | 1.00   | 0.67   |
| test_003  | 1 / 0           | 0.33   | 0.00   |
| test_004  | 3 / 2           | 0.86   | 0.57   |
| test_005  | 2 / 1           | 0.80   | 0.40   |
| test_006  | 3 / 3           | 0.86   | 0.86   |
| test_007  | 3 / 3           | 0.86   | 0.86   |
| test_008  | 1 / 1           | 0.40   | 0.40   |
| test_009  | 3 / 2           | 0.60   | 0.40   |
| **total** | **22 / 16**     | **0.75** | **0.54** |

### Known weaknesses

- **Animation & TED-style content**: CLIP's zero-shot ad/program prompts were
tuned on live-action, so margins collapse toward zero on animation
(test_003) and talk-show lectures (test_007 / test_008). Many true ads land
in the `sub` bucket with `combined` just below the 0.045 threshold.
- **Threshold brittleness**: 4 of 7 FNs on v2 miss by ≤ 0.007 on combined.
A hard threshold is the wrong tool at this point — the VLM layer is
designed to take over the judgement.
- **Boundary imprecision (the big one)**: `merge_gap_s=10` routinely glues
neighboring non-ad content onto a real ad. Per-TP IoU median is 0.83, but
**min is 0.32 and 6/22 TPs have IoU < 0.7**. The CLIP rerank picks the
right segments but has no mechanism to tighten their Layer-1 boundaries.
Fixed in [v2](../traditional_signals_v2/) by inserting a pixel-level
self-match refine step at Layer 1.5.

## Runtime (Apple Silicon M-series, MPS)

Measured end-to-end (`run.py` + `rerank_clip.py`), per video. Video lengths
19–32 min.


| mode                  | L1      | L2    | total / video              | notes                    |
| --------------------- | ------- | ----- | -------------------------- | ------------------------ |
| **warm** (caches hit) | 22–30 s | 5–6 s | **27–35 s** (median ~30 s) | all runs after the first |
| **cold** (cache miss) | ~37 s   | ~15 s | **~52 s**                  | first run on a new video |


Cost breakdown (cold):

- Layer 1: `clap_audio` embedding ~12–20 s; other 6 signals ~15 s combined.
- Layer 2: CLIP model load (~~5 s, one-time per Python process) + image
embedding (~~5–10 s for a 20-min video) + text embedding + rerank (<1 s).

Subsequent runs re-use `output/clap_emb_*.npz` and `output/clip_img_emb_*.npz`
caches. Batch mode `--all` pays CLIP model load once for all 9 videos.

Full 9-video `--all` (warm): ~4–5 min.
Full 9-video `--all` (cold, first build): ~8–10 min.

## Layout

```
experiments/traditional_signals_v1/
├── README.md
├── config.py                       # paths, hop, thresholds, fusion weights
├── run.py                          # Layer 1 CLI: extract all signals + fuse + eval
├── fusion.py                       # Layer 1 fusion → segments
├── evaluate.py                     # IoU / P / R / F1 against GT
├── rerank_clip.py                  # Layer 2 CLIP rerank
├── signals/
│   ├── base.py                     # SignalTrack dataclass
│   ├── _util.py                    # ffprobe, audio extraction, norm helpers
│   ├── scene_cuts.py
│   ├── audio_loudness.py
│   ├── black_frames.py
│   ├── repetition.py
│   ├── speech_music.py
│   ├── encoding_discontinuity.py
│   └── clap_audio.py
├── output/
│   ├── clap_emb_<vid>.npz          # cached CLAP audio embeddings
│   ├── clip_img_emb_<vid>.npz      # cached CLIP image embeddings (2 s hop)
│   ├── <vid>.json                  # per-video signal meta + segments + eval
│   ├── segments.md                 # human view — ALL candidates (ad/sub/drop)
│   ├── segments.json               # flat JSON — ALL candidates
│   └── candidates.json             # handoff — ads only (next layer consumes)
├── snapshots/                      # frozen results for comparison
│   ├── baseline_8signals.md
│   └── rerank_clip_detail_8sig.json
└── archive/                        # abandoned experiments (see archive/README.md)
    ├── visual_outlier/             # CLIP image-only outlier signal (rejected)
    ├── ocr_text/                   # RapidOCR+regex (dropped; OCR moved to Layer 3 VLM)
    ├── clap_exploration/           # CLAP prompt/aggregation sweep
    └── panns/                      # PANNs zero-shot (superseded by CLAP)
```

## Signal contract

```python
def extract(video_path: Path, cfg: Config) -> SignalTrack
```

`SignalTrack` holds a fixed-hop `[0,1]` float32 array plus optional events.
All signals share `cfg.hop_seconds = 1.0` so fusion is array arithmetic.

## Usage

```bash
# Layer 1: extract all signals + fuse
python -m experiments.traditional_signals_v1.run --all
python -m experiments.traditional_signals_v1.run --video test_001

# Layer 2: CLIP rerank (reads Layer 1 output JSON)
python -m experiments.traditional_signals_v1.rerank_clip --all
```

Caches in `output/` are reused across runs — delete `clip_img_emb_*.npz` or
`clap_emb_*.npz` to force re-embedding.

## Next steps

Two separate gaps identified above, each has its own follow-up:

**For boundary precision (the F1 drop from 0.75 at IoU≥0.3 down to 0.54 at
IoU≥0.7)** — addressed in [`traditional_signals_v2/`](../traditional_signals_v2/):
Layer 1.5 pixel-level self-match boundary refiner. Trades 2 low-IoU "lucky
coverage" TPs for 8 high-IoU TPs; F1 @ IoU≥0.7 goes 0.36 → 0.53.

**For the Layer 2.5 threshold rejection (the 0.27 coverage→decision gap
at IoU≥0.3)** — still open. Candidates: Layer 3 VLM on the uncertain bucket
(combined ∈ [0, 0.045)) to recover 4 missed ads. Expected input: 4 frames
per segment + OCR text + segment length. Expected output: ad / program /
unsure classification. Not implemented in v2.