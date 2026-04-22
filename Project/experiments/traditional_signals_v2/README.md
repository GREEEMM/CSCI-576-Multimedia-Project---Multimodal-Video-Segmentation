# traditional_signals_v2

v2 adds **frame_match** (pixel-level self-match detector from
`experiments/frame_match_probe/`) to the v1 pipeline as a **boundary
refiner**, not a detection signal.

See [ITERATION.md](ITERATION.md) for the development story (what was
tried, what broke, and why the final design was chosen).

---

## Why v2 exists

An audit of v1's advertised F1=0.75 revealed that it's a loose-IoU metric:
12 of 22 TPs at the IoU ≥ 0.3 threshold have IoU < 0.7 against GT — they
matched only because the predicted segment was wide enough to cover the
true ad. Under IoU ≥ 0.7, v1 F1 drops to 0.36.

The v1 Layer-2 CLIP rerank picked the right segments, but could not
tighten the Layer-1 boundaries — they came from the fuse+merge step and
were often off by 50+ seconds on one side.

Example v1 TPs at low IoU:

| GT span            | v1 predicted span    | width ratio | IoU  |
| ------------------ | -------------------- | ----------- | ---- |
| `[1447, 1477]` 30s | `[1384, 1477]` 93s   | 3.1×        | 0.32 |
| `[151, 196]` 45s   | `[140, 244]` 104s    | 2.3×        | 0.43 |
| `[676, 707]` 30s   | `[675, 744]` 70s     | 2.3×        | 0.64 |

v2 fixes this specific failure mode by using frame_match — which has
sub-second boundary precision — to snap v1's rough boundaries inward to
the actual ad splice points.

---

## Headline result (Layer 2, non-drop)

| metric          | v1   | v2   | Δ     |
| --------------- | ---- | ---- | ----- |
| TP @ IoU ≥ 0.3  | 30   | 28   | −2    |
| TP @ IoU ≥ 0.5  | 27   | 26   | −1    |
| **TP @ IoU ≥ 0.7**  | **18**   | **26**   | **+8**    |
| TP @ IoU ≥ 0.8  | 17   | 22   | +5    |
| **F1 @ IoU ≥ 0.7**  | **0.36** | **0.53** | **+0.17** |
| TP IoU min      | 0.32 | 0.43 | +0.11 |
| TP IoU median   | 0.83 | 0.93 | +0.10 |

v2 trades 2 low-quality "lucky coverage" TPs for 8 high-quality TPs
with tight boundaries. For any downstream use that actually consumes
the predicted boundaries (skipping ads, extracting ads, scoring splice
locations), v2 is strictly more useful.

The 2 lost TPs are test_003's animation ads whose splice points are
visually too close to the surrounding animated content. A future
VLM-based Layer 3 (proposed in v1's README) would likely save them.

---

## Architecture

```
Layer 1: 7-signal weighted-mean fusion        (IDENTICAL to v1)
         → 101 candidate segments, coverage R = 1.00 at IoU ≥ 0.3
Layer 1.5: boundary refine using frame_match  (NEW in v2)
         → same 101 segments, tighter boundaries where FM agrees
Layer 2: CLIP rerank classifies each segment  (IDENTICAL to v1)
         → drop / uncertain / keep
Layer 2.5: combined-score threshold           (IDENTICAL to v1, crude)
         → final ad decisions
```

### Layer 1.5: the only new step

For each v1 segment `[s, e]`:

1. Find the frame_match event with maximum IoU against `[s, e]`.
2. If that max IoU < `min_iou` (default 0.5), skip refine — keep v1.
3. Otherwise: refined segment is the **intersection** of the FM event
   and the v1 segment. `new_s = max(s, fm_s)`, `new_e = min(e, fm_e)`.
4. Safety fallback: if `(new_e − new_s) < min_dur_ratio × (e − s)`
   (default 0.4), keep v1.

Refine never extends beyond v1's span; it only tightens within it.

### Why Layer 1.5 specifically

Three other integration points were tried and rejected (see ITERATION.md):

- **Before L1** (as 8th voting signal): dilutes the other 7 signals,
  drops real ads below threshold.
- **Inside L1** (additive confidence boost): over-merges neighbouring
  bins into wide super-segments, dilutes Layer 2's CLIP margin.
- **After L2.5** (post-filter): too late; L2's margin is already
  computed over bad boundaries.

Layer 1.5 is the unique right place — after the anchor exists, before
any margin/threshold calculation consumes the boundaries.

---

## Configuration

In `config.py`:

```python
# Weighted mean — unchanged from v1 (7 signals, frame_match NOT here).
weights: dict = field(default_factory=lambda: {
    "scene_cuts": 0.20,
    "audio_loudness": 0.05,
    "black_frames": 0.15,
    "repetition": 0.00,
    "speech_music": 0.05,
    "encoding_discontinuity": 0.15,
    "clap_audio": 0.25,
})

frame_match_mode: str = "refine"    # "refine" | "boost"
frame_match_boost: float = 0.0      # used only if mode=="boost"
```

`fusion.py` refine defaults:
- `min_iou = 0.50` — required FM ↔ v1 segment IoU
- `min_dur_ratio = 0.40` — refined segment ≥ 40% of original duration

These are the only new knobs. Other tunables (fuse_threshold,
merge_gap_s, min_segment_s, signal weights) are unchanged from v1.

---

## The frame_match signal module

`signals/frame_match.py` is self-contained; it does **not** import from
`frame_match_probe/`:

1. Sample video at 0.2 s hop with OpenCV sequential read.
2. Compute 16×16 = 256-bit dHash per frame.
3. Pairwise Hamming distance matrix (numpy-vectorized, one matrix
   multiply).
4. Enumerate (i, j) with `H[i,j] ≤ 96`, gap ∈ [5, 300] s, top-K=5 per
   starting frame.
5. Keep those with `contrast = mean(inner H) − H[i,j] ≥ 40`.
6. Greedy NMS by contrast, IoU 0.3.
7. Emit as a `SignalTrack` with `events[]` — each event is one kept
   candidate with `{start, end, contrast, dhash, score}`. The confidence
   track is populated but unused in refine mode — only the event list
   is consumed by Layer 1.5.

Hash cache: `output/frame_match_hash_<vid>_step0.20_h16.npz` (~2 MB per
video). Cold cost ~10 s per video; warm ~0 s.

---

## What's same as v1, what changed

**Byte-for-byte identical**:
- `evaluate.py`, `rerank_clip.py`, `run.py`
- `signals/base.py`, `signals/_util.py`
- All 7 original signal modules (scene_cuts, audio_loudness,
  black_frames, repetition, speech_music, encoding_discontinuity,
  clap_audio)

**Modified**:
- `config.py` — adds `frame_match_mode`, `frame_match_boost`
- `fusion.py` — excludes frame_match from weighted mean; adds
  `_refine_with_frame_match()`; runs refine after segment generation
- `signals/__init__.py` — registers frame_match

**New**:
- `signals/frame_match.py` — the new signal module (~180 lines)

Total delta ≈ 200 lines across 4 files.

---

## Reproducibility

```bash
# from repo root
source .venv/bin/activate

# Layer 1 (extract all signals + fuse + Layer 1.5 refine)
python -m experiments.traditional_signals_v2.run --all

# Layer 2 + Layer 2.5 (CLIP rerank + combined-score threshold)
python -m experiments.traditional_signals_v2.rerank_clip --all
```

Per-video JSON reports land in `output/test_*.json`; cross-video rollup
in `output/segments.json` and `output/candidates.json`.

Delete `output/frame_match_hash_*.npz` / `clip_img_emb_*.npz` /
`clap_emb_*.npz` to force re-extraction of the respective signal.

---

## Limitations and honest caveats

1. **Evaluated on 9 videos, 30 GT ads**. The +8 TP at IoU ≥ 0.7 is a
   real effect; the absolute numbers are fragile to dataset size.
   Validate on a larger corpus before trusting.

2. **Two TPs lost at IoU ≥ 0.3** (test_003 ad2, ad3). Both animation
   content where splice-point frames resemble the surrounding show.
   frame_match picks a misleading candidate inside v1's span; CLIP
   Layer 2 then classifies the narrowed segment as drop. A VLM-based
   Layer 3 is the natural next step for these.

3. **Layer 2.5 threshold (combined ≥ 0.045) is still the crude cutoff
   from v1**. Headline numbers use Layer 2 output (keep everything
   except L2=drop), which is the honest "what can the components
   produce" measure. L2.5 was not re-tuned because its shortcomings
   are orthogonal to boundary refinement.

4. **frame_match's own F1 alone is ~0.35** (see
   `frame_match_probe/README.md`). Its value is in boundary precision,
   not detection. Used as a detector it over-fires; used as a refiner
   on top of v1's anchor candidates, it's strictly additive.
