# Archived experiments

Frozen exploration that is **not wired into the main pipeline**. Kept for
reproducibility and to document why approaches were tried/rejected.

These files use relative imports from the parent package (`from ..config`, etc.)
and will not run as-is from their current location. Move back one level to
re-run, or treat them as read-only notebooks.

---

## `visual_outlier/` — CLIP image-only outlier detection

**Hypothesis**: within a single video, program content has a consistent visual
style; ads deviate. Measuring each frame's cosine distance to a robust
program centroid isolates ad segments regardless of modality (works on
animation).

**Result**: strong as a **standalone detector** (test_003 animation F1=0.86 vs
pipeline's 0.14), but **hurts the full pipeline when added to Layer 1 fusion**.
Best full-pipeline F1 with vo added was 0.76, vs 0.79 baseline. Reason: Layer 1
is already R=1.00 on this data, so vo contributes only to score redistribution,
which misaligns the downstream `combined = margin + 0.10 × fused` calibration.

Decision: keep out of production. Revisit if future data has CLAP/OCR failure
modes where vo's modality-agnostic coverage matters.

Files:
- `visual_outlier.py` — signal implementation (CLIP ViT-B/32, robust trimmed
  centroid, 10 s smoothing, p60–p97 normalization)
- `probe_visual_outlier.py` — standalone probe, reports ad-vs-non-ad separation
- `probe_clip_only_eval.py` — CLIP-only detector with merge/min-segment rules
- `probe_layer1_with_vo.py` — adds vo to Layer 1, sweeps weights + stress tests
- `probe_full_with_vo.py` — end-to-end with vo, sweeps combined threshold

The CLIP image embeddings this produced (`output/clip_img_emb_*.npz`) **are
still used by the main pipeline** (`rerank_clip.py`). Do not delete that cache.

---

## `clap_exploration/` — zero-shot CLAP selection

Exploration that led to the `clap_audio` signal in the main pipeline.

Files:
- `probe_clap.py` — first end-to-end CLAP test (single prompt pair)
- `probe_clap_cache.py` — standalone audio-embedding cache builder
  (superseded by self-caching inside `signals/clap_audio.py`)
- `probe_clap_prompts.py` — 6-prompt-set × 3-aggregation × 2-calibration sweep.
  Winner: `v1_acoustic` prompts + max aggregation + median-p95 normalization,
  now hard-coded in `clap_audio.py`.

---

## `ocr_text/` — RapidOCR + regex ad-keyword detector

**Hypothesis**: ads have heavy on-screen text (prices, phone numbers, URLs,
brand names) that would give a clean per-bin ad signal.

**Result**: on 15 ground-truth ads in 5 videos, OCR picked up recognizable text
only twice ("PEPSI" in test_002, "iPhone" in test_001). The regex patterns
target prices / phone / URL / English marketing words — brand names aren't
matched, so `pattern_hits` stays 0 even when text is read. Meanwhile lecture
videos like test_004 produced 171 mid-score events from slide text that had
nothing to do with ads.

Removing the signal entirely (weight 0.10 → 0.00) changed final F1 from 0.79
to 0.80 (neutral) and shifted P/R: recovered 1 extra TP at the cost of 2 FPs.
Decision: drop it. VLM (Qwen3-VL) reads on-screen text directly with much
higher quality — the OCR signal's role is better served at Layer 3.

Files:
- `ocr_text.py` — RapidOCR engine + AD_PATTERNS regex + forward-fill smoothing
- `probe_ocr_check.py` — samples frames at GT ad / non-ad times and dumps raw text

## `panns/` — PANNs zero-shot attempt

**Hypothesis**: PANNs (AudioSet-trained sound event detector) could directly
flag ad-like acoustic events.

**Result**: "Advertisement" is not an AudioSet class; "Jingle (music)" and
"Theme music" rarely fired on real ads. Abandoned in favor of CLAP zero-shot
with custom prompts.

Files:
- `probe_panns.py` — SoundEventDetection over AudioSet 527 classes
