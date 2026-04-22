# v2 Iteration Log

How we got from "add frame_match as the 8th signal" to the final
Layer-1.5 boundary-refine design. Six attempts, five dead ends.

---

## Step 0: audit v1

Before touching anything, we audited v1's 22 final TPs (the ones
contributing to F1=0.75). The TP IoU distribution against GT:

```
min  = 0.32     5%  = 0.43     med  = 0.87     95%  = 0.96     max = 0.96
```

Width ratio (pred_dur / gt_dur):

```
med  = 1.09     95%  = 2.28     max  = 3.09
```

Three specific low-IoU TPs:

| video     | GT span            | v1 predicted span    | width | IoU  |
| --------- | ------------------ | -------------------- | ----- | ---- |
| test_003  | `[1447, 1477]` 30s | `[1384, 1477]` 93s   | 3.1×  | 0.32 |
| test_005  | `[151, 196]` 45s   | `[140, 244]` 104s    | 2.3×  | 0.43 |
| test_009  | `[118, 164]` 45s   | `[97, 181]` 84s      | 1.9×  | 0.55 |

At stricter IoU thresholds v1's Recall drops:

| IoU threshold | v1 R |
| ------------- | ---- |
| ≥ 0.3         | 0.73 (advertised) |
| ≥ 0.5         | 0.67 |
| ≥ 0.7         | **0.53** |
| ≥ 0.8         | 0.53 |

So v1's L2.5 was picking the right segments, but could not tighten
their boundaries. This is exactly what frame_match is designed to do.

**Also checked**: Layer 2 (before L2.5 threshold) has **R = 1.00** in v1
— every GT ad is covered by at least one non-drop segment. So the
pipeline's recall ceiling is already max. The real bottleneck is
boundary quality.

---

## Attempt 1 — frame_match as the 8th voting signal (`weight=0.30`)

Add frame_match to the `weights` dict with weight 0.30, alongside the
7 existing signals. frame_match lays per-bin confidence across each
detected candidate's span; weighted mean computes fused score over all
8 signals.

### Result

| | v1 | v2.1 |
| - | - | - |
| F1 @ IoU≥0.3 | 0.75 | **0.51** |
| P | 0.76 | 0.62 |
| R | 0.73 | 0.43 |

### Why it failed

The weighted mean divides by total weight. Bins where frame_match is
silent contribute `0.30 × 0` in the numerator but `0.30` in the
denominator. The 7 original signals get **diluted** at exactly those
bins — including bins where real ads live.

Worked example for a bin with only CLAP firing at 0.3 and frame_match
silent:
- v1: `(0.25 × 0.3) / 0.85 = 0.088`
- v2.1: `(0.25 × 0.3 + 0.30 × 0) / 1.15 = 0.065`

Threshold-adjacent true ads that used to barely clear the 0.30 fuse
threshold now fall below it.

**Lesson**: adding a signal to a weighted mean doesn't just add
information — it also redistributes weight away from existing signals
at every bin.

---

## Attempt 2 — additive boost (`boost=0.10`)

Compute the 7-signal weighted mean unchanged (frame_match NOT in the
mean). Add `0.10 × frame_match_conf` on top of the fused score before
thresholding. Preserves v1 where frame_match is silent; lifts
threshold-adjacent bins where frame_match fires.

### Result

| | v1 | v2.2 |
| - | - | - |
| F1 @ IoU≥0.3 | 0.75 | **0.69** |
| P | 0.76 | 0.68 |
| R | 0.73 | 0.70 |

Better than Attempt 1, still worse than v1.

### Why it failed

frame_match fires across a wide span (every bin inside a detected
candidate). Combined with `merge_gap_s = 10 s` in Layer 1, the boost
glued neighbouring L1 candidate segments into very wide
super-segments. Layer 2's CLIP margin is then diluted across the
wide span (lots of non-ad frames dragging margin down), and L2.5
rejects true ads it would have kept in v1.

Diagnostic (test_005 ad1 [151, 196]):

| pipeline | predicted span | width | margin  | combined | decision |
| -------- | -------------- | ----- | ------- | -------- | -------- |
| v1       | `[140, 244]`   | 104s  | −0.001  | 0.047    | **ad**   |
| v2.2     | `[76, 245]`    | **169s** | −0.012  | 0.037    | dropped  |

The "widening" is real: frame_match fired on both sides of the v1
segment, merge_gap glued everything together.

**Lesson**: it's not enough to compute the right per-bin score;
downstream merge behavior also matters. Any signal that fires across
wide spans will cause cascading merge effects.

---

## Attempt 3 — refine by highest-contrast FM candidate (unconstrained inside)

Leave Layer 1 fusion identical to v1 (boost=0). After fusion, for each
segment, look for frame_match candidates whose `(t_start, t_end)` lies
inside the segment. Pick the one with highest contrast. Replace the
segment's boundaries with that FM candidate's.

### Result

| | v1 | v2.3 |
| - | - | - |
| F1 @ IoU≥0.3 (L2) | 0.59 | 0.46 |
| F1 @ IoU≥0.7 (L2) | 0.36 | 0.51 |
| L2 Recall  | 1.00 | **0.77** |

Quality improved dramatically (F1 @ IoU≥0.7 went 0.36 → 0.51), but
**7 GT ads dropped out entirely** — L2 recall fell from 1.00 to 0.77.

### Why it failed

High contrast can come from short, coincidental static-scene matches
inside a wide segment. Example: v1 segment `[90, 180]` containing the
real ad. Inside the segment, two frames at t=120 and t=125 happen to
be pixel-identical (program static shot) and both the in-between
content is completely different — contrast = 256 − 0 = 256, huge.

Refine picks that (t=120, t=125) 5-second pair. Refined segment
becomes `[120, 125]`. IoU vs GT `[100, 160]` = 5/60 = 0.08. Doesn't
match GT at the 0.3 threshold → lost TP.

**Lesson**: contrast by itself doesn't know "is this the real ad
boundary". We need an additional signal that tells us the FM candidate
is **positionally consistent** with the v1 segment's estimate.

---

## Attempt 4 — snap boundaries independently within ±2 s

Rather than replace segments with whole FM candidates, refine `start`
and `end` **independently**. For each v1 segment:
- Refined start = nearest FM event's `t_start` within `±2 s` of
  `seg.start`, else keep original.
- Refined end = nearest FM event's `t_end` within `±2 s` of `seg.end`,
  else keep original.
- Safety fallback if refined duration collapses below 50% of original.

### Result

No meaningful improvement over v1.

| | v1 | v2.4 |
| - | - | - |
| TP @ IoU≥0.7 (L2) | 18 | 19 |

### Why it failed

v1 segments are often off from GT by **10–50 seconds** on one side.
The corresponding real FM event (at GT's actual boundary) lies outside
the `±2 s` search window from v1's (wrong) boundary. So refine almost
never fires.

Example: v1 segment `[140.2, 244.0]`, GT `[151.1, 196.1]`.
Real splice points near 151 and 196. FM events near those. But
refine searches within `[138.2, 142.2]` for start and `[242, 246]` for
end — neither range contains a real splice point.

**Lesson**: ±2 s is way too tight for v1's actual boundary error
distribution. Widen to ±30 s and we're back to Attempt 3's problem of
picking misleading static-scene matches.

---

## Attempt 5 — max-IoU FM candidate (no constraint on direction)

Pick the frame_match candidate that has maximum IoU with the v1
segment. Replace v1 segment's boundaries with the chosen FM's boundaries.
Intuition: the "right" FM candidate is the one whose extent overlaps
the v1 segment the most — not one at a random short location inside.

### Result

Regression: some v1 segments became **wider** after refine, not
tighter. Dropped more TPs.

Diagnostic (test_005 ad1):

| | boundaries | width |
| - | - | - |
| v1 segment   | `[139, 244]` | 105 s |
| FM candidate | `[116, 268]` | 152 s |
| IoU v1 vs FM | 105 / 152 = 0.69 (passes) | |
| v2.5 refined | `[116, 268]` | **152 s** (wider!) |

### Why it failed

The max-IoU criterion allows the chosen FM candidate to **extend
beyond** the v1 segment. When we then use the FM candidate's
boundaries as the refined boundaries, we've actually expanded the
segment. This re-creates the Attempt 2 over-merging problem through a
different path.

**Lesson**: refine should always tighten, never extend. Need to force
direction.

---

## Attempt 6 — max-IoU **intersected** with v1 segment (FINAL)

Same max-IoU selection as Attempt 5, but the refined segment is the
**intersection** of the chosen FM candidate and the v1 segment. Never
extends past v1's span. Plus the v1-anchor (IoU ≥ 0.5) and safety
(duration ≥ 40% of original) checks.

```python
best_iou_fm = argmax_over_FMs IoU(fm_span, v1_span)
if best_iou_fm.iou < 0.5:
    keep v1
new_s = max(v1.start, fm.start)     # ← intersection, not replacement
new_e = min(v1.end,   fm.end)
if (new_e - new_s) < 0.4 * (v1.end - v1.start):
    keep v1
else:
    use [new_s, new_e]
```

### Result

**Headline numbers** (Layer 2, non-drop) — final v2:

| metric            | v1   | v2.6 | Δ     |
| ----------------- | ---- | ---- | ----- |
| TP @ IoU ≥ 0.3    | 30   | 28   | −2    |
| TP @ IoU ≥ 0.5    | 27   | 26   | −1    |
| **TP @ IoU ≥ 0.7**    | **18**   | **26**   | **+8**    |
| TP @ IoU ≥ 0.8    | 17   | 22   | +5    |
| **F1 @ IoU ≥ 0.7**    | **0.36** | **0.53** | **+0.17** |
| IoU min (of TPs)  | 0.32 | 0.43 | +0.11 |
| IoU median        | 0.83 | 0.93 | +0.10 |

### Why it works

Three constraints together:

1. **Anchor via v1** (`IoU ≥ 0.5` with v1 segment required). v1's rough
   position is the ground truth for "where's the ad". Refine only
   activates if FM and v1 broadly agree.
2. **Intersection, not replacement**. Guarantees refine only tightens,
   never extends. Preserves v1's span as an upper bound.
3. **Duration safety** (`≥ 40%` of v1 duration). Prevents collapse
   into short static-scene matches (the Attempt 3 failure mode).

Combined, the refine respects v1's judgment and only adjusts boundaries
when there's clear evidence of a better position inside v1's span.

### The remaining 2 lost TPs

test_003 ad2 and ad3 — animation content where splice-point frames are
visually very similar to the surrounding animation. Even the intersect
operation narrows to a sub-region whose margin CLIP Layer 2 reclassifies
as "drop". No amount of refine-tuning will save these; they need
semantic discrimination (VLM).

---

## Summary: what we learned across 6 attempts

1. **Weighted-mean fusion is not simply additive** — a new signal
   dilutes existing signals wherever it's silent. (Attempt 1)

2. **Per-bin confidence interacts with downstream merge** — a signal
   firing across wide spans causes merge_gap to glue unrelated
   segments. (Attempt 2)

3. **Contrast alone doesn't localize ad boundaries** — high-contrast
   matches exist throughout any video wherever static scenes bracket
   dynamic content. Need positional anchor. (Attempt 3)

4. **v1 boundary errors are 10–50 s, not ≤ 2 s** — local refinement
   windows must be either very wide or anchored differently. (Attempt 4)

5. **Max-IoU without direction constraint can expand** — need to
   explicitly force refine to tighten only. (Attempt 5)

6. **Intersection with anchor + IoU threshold + duration floor** is
   the right composition. Each rule individually was tried earlier
   and insufficient; together they form the right guard rails.
   (Attempt 6)

The winning design is not complex — it's ~40 lines. The journey was
about finding which constraints were necessary and why.
