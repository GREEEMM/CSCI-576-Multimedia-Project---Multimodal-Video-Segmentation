# Frame-match probe  —  closed-out experiment

> Previously `boundary_match_probe/`. Renamed to reflect that pixel-level
> frame matching was the main line and the technique consumed by
> `traditional_signals_v2/`.

This experiment investigated one clean structural idea: **inserted ads splice
frame-exactly into program content, so the program frame just before each ad
and the program frame just after are originally adjacent frames in the source —
near-identical.** If this holds, we can detect ads by finding pairs of matching
frames in the timeline without any model or training.

Over the course of the exploration we validated the hypothesis, built three
increasingly stripped-down detectors, and characterized the ceiling of this
family of methods. This README is the final writeup; the experiment is closed.

---

## TL;DR

- **The hypothesis holds** — for every one of 30 GT ads in all 9 test videos,
  a near-identical program frame pair exists across the ad boundary (probe).
- **Boundary-match is a valid *signal*, but a weak *standalone detector***.
  F1 caps around **0.35–0.40** regardless of which modality we use. Recall
  can be pushed to 1.00, but at 400–500 FPs per 30 ads.
- **Why**: the "bookend + step" structural pattern is not unique to ads.
  Programs naturally contain "static scene → dynamic content → same static
  scene" (talking-head cutaways, B-roll inserts, repeated establishing
  shots). These are structurally identical to spliced ads.
- **Frame-level dHash dominates CLIP** for this task (better boundaries,
  simpler, faster). CLIP self-match is archived.
- **Audio self-match adds little.** Intersection with visual gives only
  ~15% FP reduction at R=1.0 while losing some TPs. Audio at 0.5 s windows
  is too coarse to pinpoint splice points the way pixel dHash can.
- **The one unique advantage boundary-match still has** is
  **sub-second boundary precision** (frame_match R=1.0 median drift 0.3 s
  vs CLIP's 3.1 s). If fed approximate candidates from a higher-recall
  detector, it's an excellent boundary refiner.

---

## Files

```
frame_match_probe/
├── README.md              — this file
├── probe.py               — hypothesis validation (uses GT)
├── frame_match.py         — main line: pixel dHash self-match, 0.2 s hop
├── audio_match.py         — audio log-mel self-match, 0.5 s hop
├── combine.py             — intersection of frame + audio candidates
├── debug_dump.py          — quick utility: dump pre/post frames for eyeball
├── diag_bad_iou.py        — inspect low-IoU TPs (FPs "by lucky coverage")
├── archive/
│   └── clip_exploration/  — superseded CLIP 2 s self-match (self_match.py,
│                            iou_compare.py). See its README.
└── output/                — per-stage caches and summaries (see below)
```

Evaluation is against GT from `Project Material/video_info/*.json` with IoU ≥ 0.3
as the TP criterion (same as traditional_signals).

---

## Line 1  —  `probe.py`: hypothesis validation

**Question**: for a GT ad `[s, e]`, how similar is `frame(s − δ)` vs
`frame(e + δ)`? Is the "splice-exact neighbors" claim true at the pixel level?

**Method**: for each of the 30 GT ads and δ ∈ {0.04, 0.2, 0.5, 1.0} s, extract
the two frames with frame-accurate `ffmpeg` seek, compare with dHash Hamming
distance, grayscale MSE, and grayscale cosine. Also scan ±3 s around GT
boundaries at 0.2 s step to find the best-matching pair (lets GT drift slightly,
which it does — see note on GT precision below).

**Key result** (`output/summary.md`):

| metric                 | positive (pre vs post, scanned best) | negative: program bridge | negative: pre vs mid-ad |
| ---------------------- | ------------------------------------ | ------------------------ | ----------------------- |
| cosine, median         | **0.999**                            | 0.834                    | 0.705                   |
| dHash Hamming, median  | **7.5**                              | 115                      | 123                     |
| MSE, median            | **13**                               | 3 610                    | 8 374                   |

30 / 30 GT ads have best-cos ≥ 0.90; 28 / 30 have ≥ 0.95. **Hypothesis
confirmed** — the signal is present in every sample.

**GT precision bonus**: the scan consistently finds the true splice point
~0.2 s earlier than the GT-recorded `final_video_ad_start_seconds`. This is a
systematic offset from `dataset_builder`'s cumulative `probe_duration`
timestamp computation (the `-c copy` concat is frame-exact, but the GT JSON's
rounded timestamps trail by ~1 frame). The probe detects this; see
`probe.py:summarize`.

---

## Line 2  —  `frame_match.py`: pure pixel-level self-match

**Idea**: drop GT. For every pair of sampled frames `(i, j)` in a video, check
if they are near-identical (low dHash) AND their time gap is a plausible ad
length. Add a "contrast" filter: inside frames must NOT match the endpoints
(true ad content is visually distinct from surrounding program).

**Implementation**:

1. Sample the video at 0.2 s hop with OpenCV streaming read (no ffmpeg seeks).
2. Compute 16×16 = 256-bit dHash per frame (numpy, fast).
3. Full N×N pairwise Hamming matrix:
   `H = ones[:,None] + ones[None,:] - 2 * bits @ bits.T`
4. For each `i`, keep up to top-K `j`'s with lowest `H[i,j]` satisfying
   `gap ∈ [5, 300]` s and `H[i,j] ≤ dhash_max`.
5. Per candidate, also compute `inside_dhash = mean(H[i, inner]) + mean(H[inner, j])`
   and `contrast = inside_dhash − dhash`. Greedy NMS keeps highest-contrast
   non-overlapping.

**Sweep results** (`output/frame_match/summary.md`):

| config                               | TP  | FP    | FN  | P     | R     | F1        |
| ------------------------------------ | --- | ----- | --- | ----- | ----- | --------- |
| `T=8, C=80`  (best F1)               | 14  | 32    | 16  | 0.30  | 0.47  | **0.37**  |
| `T=96, C=40` (R=1.0)                 | 30  | 514   | 0   | 0.02  | 1.00  | 0.10      |
| `T=48, C=60` (balanced, R=0.90)      | 27  | 232   | 3   | 0.10  | 0.90  | 0.19      |

**Boundary precision** (IoU of TPs vs their matched GT):

| config           | IoU median | IoU min | start drift median | start drift max |
| ---------------- | ---------- | ------- | ------------------ | --------------- |
| frame_match best | 0.97       | 0.80    | 1.2 s              | 8.1 s           |
| frame_match R=1  | 0.98       | 0.34    | 0.3 s              | 50.4 s          |

Boundaries are **excellent** on the ads it fires on. The "low-IoU TPs" at R=1
are not precise detections — they are wide predicted segments that happen to
cover a true ad through sheer width (see `diag_bad_iou.py`). This reveals a
deeper truth: the detector finds "pairs of matched frames with different
interior", not "ad splice points". The candidate's `(i, j)` usually fall
inside surrounding static program, not exactly at the splice.

**Why cut-detection filters failed**: we hoped `H[i−1, i]` would flag the
hard visual cut at the splice. But `(i, j)` are rarely at the true splice —
they're two similar frames somewhere in surrounding program, so the local
cut is not visible. The filter killed TPs faster than FPs. Cut-based
reasoning needs a different detector design.

---

## Line 3  —  `audio_match.py` + `combine.py`: audio cross-check

**Idea**: frame FPs mostly come from "static visual bookend around dynamic
interior" patterns in programs. Audio during that interior **continues** the
program soundscape (same BGM, same speaker), whereas a real ad's audio is a
completely different soundscape. So audio step should be uncorrelated with
visual step for FPs but co-occur for TPs.

**Implementation**: log-mel spectrogram (64 bands), pool every 0.5 s into a
64-d embedding, L2-normalize, then exactly the same self-match pipeline as
visual (contrast-based filtering).

**Standalone audio results** (`output/audio_match/summary.md`):

| config                   | TP | FP   | F1   |
| ------------------------ | -- | ---- | ---- |
| strictest (sim=0.96, C=0.20) | 30 | 803  | 0.07 |

Audio alone caps at R=1.0 with F1 = 0.07. Sim distribution is essentially
identical between TP and FP (both median 0.95), so sim is not discriminative.
Contrast separates the bulk (TP med 0.55, FP med 0.24) but with too much tail
overlap. This is a weaker signal than visual.

**Intersection (combine.py)**:

Keep frame candidates iff at least one audio candidate agrees at IoU ≥ 0.3.

| config                                | TP | FP  | F1   |
| ------------------------------------- | -- | --- | ---- |
| `T=24, C=60, a_sim=0.85, a_C=0.15`    | 20 | 101 | 0.26 (best F1) |
| `T=96, C=40, a_sim=0.95, a_C=0.15`    | 30 | 439 | 0.12 (R=1.0)   |

Compared to frame alone:

- At R=1.0: FP drops 514 → 439 (**15% reduction**)
- At best-F1: F1 drops 0.37 → 0.26 (**actively harmful**)

**Why intersection disappoints**: 0.5 s audio pooling is too coarse. Real ad
splices switch audio within one video frame (40 ms); program transitions
evolve over 1–5 s. At 0.5 s windows these look similar. Audio_match has
~2000 loose candidates per video spread everywhere, so every visual
candidate finds *some* audio candidate nearby — intersection is rarely
actually refining.

A finer audio representation (frame-level waveform hashing or CLAP-style
short-window encoding) might recover more, but was not pursued.

---

## What boundary-match can and can't do — the final picture

**What it CAN do**:

1. **Signal the existence of every ad**. R = 1.00 is reachable (30/30) with
   loose thresholds. This is a real, fundamental signal, not a statistical
   artifact. It will work on any dataset where ads are frame-exactly spliced.
2. **Pinpoint boundaries to sub-second precision**. When an ad is correctly
   located, pixel-level self-match locks the start/end to the true splice
   within ~0.3 s median. No other signal in the traditional_signals pipeline
   produces boundaries this precise.

**What it CANNOT do (without help)**:

1. **Distinguish ads from program-internal "bookend" structures.**
   Talking-head cutaways, B-roll inserts, and repeated establishing shots all
   produce the same structural pattern. Visual pixels cannot tell them apart —
   both are "program frame A → different content → program frame A" by
   construction.
2. **Achieve usable standalone F1.** 0.37 at best-F1 config, 0.10 at R=1.0.
   Well below the 0.75 that traditional_signals' seven-signal fusion reaches.

---

## Where this leaves us — the right follow-up

Boundary-match is **not a standalone ad detector**, but it's **the best
boundary refiner we have** and a strong structural signal.

**Recommended next step**: integrate `frame_match` into `traditional_signals`
as one of two things:

- **An 8th fusion signal.** For each time `t`, the per-bin signal is the
  max contrast over `j > t` with `H[t, j]` low — a continuous "this time is
  near an ad splice" score. Weight and fuse with the existing seven.
- **A boundary-refinement post-processor.** For each Layer-1 / Layer-2
  candidate, search the dHash matrix within the candidate span for the
  highest-contrast `(i, j)`. Replace the candidate's loose boundaries with
  the pixel-exact splice points. This is cheap (just matrix indexing on the
  precomputed H) and directly fixes the "candidate over-extends by 10+ s"
  problem that Layer 2 suffers from.

Neither is pursued in this experiment — they belong in `traditional_signals/`.

**Not recommended**:

- Further tuning within this experiment. We've established the ceiling.
- Pursuing finer audio features. The effort-to-reward ratio is poor; the
  audio signal is structurally weaker than visual for this task.
- Going back to CLIP. Frame dHash dominates it on every axis.

---

## Reproducibility

```bash
# activate venv
source ../../.venv/bin/activate

python probe.py          # validate hypothesis on GT (produces hists + table)
python frame_match.py    # main line detector + sweep
python audio_match.py    # audio variant + sweep
python combine.py        # intersection
python diag_bad_iou.py   # diagnose why some TPs have low IoU
```

All caches land under `output/`, all reports under `output/*/summary.md`.
The self-match pipelines re-use cached features if present; delete the
respective `output/*/{hash,aemb}_*.npz` to force recompute.

End of experiment.
