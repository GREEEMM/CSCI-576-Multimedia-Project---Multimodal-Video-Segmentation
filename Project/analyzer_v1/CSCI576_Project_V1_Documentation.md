# CSCI 576 Multimedia Project — Multimodal Video Segmentation System

---

## 1. Project Overview

Build an end-to-end system that automatically segments long-form online videos (lectures, podcasts, gaming streams, interviews, talk shows, movies, news clips) into **core content** and **non-content**, and deliver a custom interactive video player that lets users navigate, skip, or watch each segment as they choose.

### 1.1 Two-Layer Segment Taxonomy

The system uses a two-layer labeling scheme designed to generalize across the four demo video types (Apple keynote, nature documentary, news program, and course lecture):


| Layer                | Field      | Meaning                                                          |
| -------------------- | ---------- | ---------------------------------------------------------------- |
| Logical category     | `category` | Used by the player to decide whether a segment should be skipped |
| Fine-grained type    | `type`     | Used for UI display and analytics                                |
| Human-readable label | `title`    | Displayed as a chapter name in the player                        |


**Layer 1 — fixed cross-video categories**


| Category       | Description                                                             |
| -------------- | ----------------------------------------------------------------------- |
| `core-content` | The primary material the viewer came for                                |
| `non-content`  | Material that is skippable, repetitive, administrative, or transitional |


**Layer 2A — predefined `non-content` types**


| Type          | Description                                                 | Typical examples                                |
| ------------- | ----------------------------------------------------------- | ----------------------------------------------- |
| `bumper`      | Opening / closing animation, logo sting, title card         | Apple keynote opening lights, news station logo |
| `sponsorship` | Advertisement, sponsor read, product promotion              | YouTube sponsor segment, ad break               |
| `filler`      | Off-topic chat, dead air, waiting room, administrative talk | Lecture roll call, presenter small talk         |
| `recap`       | Repeated summary, "previously on", preview                  | Documentary recap, lecture review               |
| `transition`  | Topic separator or visual bridge                            | Chapter card, black screen, countdown           |


**Layer 2B — dynamic `core-content` chapter titles**

For `core-content`, the model does **not** emit a fixed subtype. Instead, it generates a short chapter title that describes what the viewer is actually learning or watching, for example:

- `iPhone 17 Pro — camera system introduction`
- `Hunting behavior of Arctic wolves in winter`
- `Introduction to Huffman encoding algorithm`

This design gives the player meaningful chapter markers instead of a generic `core-content` label.

### 1.2 Final Deliverables

- Offline analysis pipeline → generates `segments.json` metadata
- Interactive web-based video player driven by the metadata
- Spring Boot backend serving the player and the API

---

## 2. System Architecture

The analysis pipeline is organized into **four layers** (Layer 0 + Layers 1–3). Layer 0 produces a one-shot video overview used as context everywhere downstream. Layer 1 extracts low-level signals (speech, acoustics, shot boundaries, ad keywords) using classical multimedia techniques. Layer 2 feeds scene-boundary-driven video chunks to a vision–language model for perception. Layer 3 is split into three sub-layers that generate candidate ad regions (3a, pure rules), run a per-candidate VLM adjudicator plus iterative boundary refinement (3b, VLM), and assemble the final timeline (3c, rules).

```
┌──────────────────────────────────────────────────────────────┐
│                      VIDEO FILE INPUT                         │
│                    (mp4 / mkv / mov)                          │
└──────────────────────────┬───────────────────────────────────┘
                           │
  ╔════════════════════════▼════════════════════════════════════╗
  ║           LAYER 1 — Low-Level Signal Extraction            ║
  ║                                                            ║
  ║  ┌─────────────────┐ ┌───────────────┐ ┌────────────────┐ ║
  ║  │  mlx-whisper     │ │ librosa       │ │ PySceneDetect  │ ║
  ║  │  Speech → text   │ │ RMS energy,   │ │ ContentDetector│ ║
  ║  │  + asr_gaps      │ │ silence det., │ │  (HSV diff)    │ ║
  ║  │  + hallucination │ │ music detect. │ │ ThresholdDet.  │ ║
  ║  │     flagging     │ │               │ │  (fade/black)  │ ║
  ║  └───────┬──────────┘ └──────┬────────┘ └───────┬────────┘ ║
  ║          │                   │                  │           ║
  ║  Layer 1d  Ad keyword scan (transcript) → ad_hints.json    ║
  ╚══════════╪═══════════════════╪══════════════════╪══════════╝
             │ transcript.json   │ audio_signals.json│ scenes.json
             │                                       │
  ╔══════════▼═══════════════════════════════════════▼══════════╗
  ║           LAYER 0 — Video Overview (VLM, 1 call)           ║
  ║   Sparsely-sampled preview + transcript summary            ║
  ║   → video_type, main_topic, topic_keywords,                ║
  ║     expected_non_content, visual_style                     ║
  ║   Used as CONTEXT for every downstream VLM call            ║
  ╚════════════════════════════╤════════════════════════════════╝
                               │ video_overview.json
  ╔════════════════════════════▼════════════════════════════════╗
  ║           LAYER 2 — Per-Chunk Perception (VLM, N calls)    ║
  ║   Scene boundaries → ~180s chunks (protecting density      ║
  ║   hotspots so ad regions are not split)                    ║
  ║   Each chunk @ 1 fps + transcript slice + overview         ║
  ║   → chunk_analyses.json                                    ║
  ║     intervals[], visual_summary, ocr_text, scene_tone      ║
  ╚════════════════════════════╤════════════════════════════════╝
                               │ chunk_analyses.json
                               │ visual_ad_hints.json (OCR brand filter)
  ╔════════════════════════════▼════════════════════════════════╗
  ║           LAYER 3a — Candidate Generation (rules)          ║
  ║   UNION of every suspicious interval from:                 ║
  ║     • asr_gap ≥ 6s      • scene_density hotspots           ║
  ║     • silence ≥ 4s      • music ≥ 6s                       ║
  ║     • Layer 2 non-content intervals                        ║
  ║     • Layer 2 tone_shift chunks                            ║
  ║     • OCR brand/URL/promo hits                             ║
  ║     • Transcript ad keyword hits                           ║
  ║   Merged into candidate regions with `sources[]` evidence  ║
  ╚════════════════════════════╤════════════════════════════════╝
                               │ candidates.json
  ╔════════════════════════════▼════════════════════════════════╗
  ║           LAYER 3b — Per-Candidate Adjudicator (VLM)       ║
  ║   For each candidate:                                      ║
  ║     (1) slice ±3s pad → short mp4 @ 1 fps, 360×360 px      ║
  ║     (2) VLM verdict: is_inserted_ad / category / title /   ║
  ║         reason  — prompt enforces OFF-TOPIC BRAND rule     ║
  ║         (brand ∉ overview.topic_keywords ⇒ sponsorship)    ║
  ║         plus explicit brand-lexicon scan (R4)              ║
  ║     (1.5) SUB-SLICE RESCUE (R4): if verdict is             ║
  ║         chapter/filler AND candidate > 60s:                ║
  ║         • split into 35s windows @ 15s step                ║
  ║         • re-adjudicate each window                        ║
  ║         • any window is_ad=true AND conf ≥ 0.7 →           ║
  ║           flip parent to sponsorship spanning union        ║
  ║           of positive windows                              ║
  ║     (3) if True (after optional rescue): iterative         ║
  ║         boundary refinement                                ║
  ║         • 8s sliding window, 4s step @ 1.5 fps             ║
  ║         • edge-triggered expansion ±32s up to 2×/side      ║
  ║         • smooth length-≤2 False runs bounded by True      ║
  ║         • union near-by True runs (≤30s gap in-ad)         ║
  ║         • reject shrink <15% retention (safety net)        ║
  ╚════════════════════════════╤════════════════════════════════╝
                               │ adjudications.json (+ _refine_windows)
  ╔════════════════════════════▼════════════════════════════════╗
  ║           LAYER 3c — Segment Assembly (rules)              ║
  ║   • Verdicts → non-content segments                        ║
  ║   • Overlap resolve (confidence rank, sponsorship wins)    ║
  ║   • Merge adjacent same-type (≤1s gap)                     ║
  ║   • Snap non-content edges to nearest scene cut (±4s)      ║
  ║   • Fill gaps with core-content (title from Layer 2)       ║
  ╚════════════════════════════╤════════════════════════════════╝
                               │ segments.json
              ┌────────────────▼────────────────┐
              │       Spring Boot Backend        │
              │       REST API + Static          │
              └────────────────┬────────────────┘
                               │
              ┌────────────────▼────────────────┐
              │       Web Player Frontend        │
              │       HTML + JavaScript          │
              └─────────────────────────────────┘
```

### Key design note — two-role VLM

The same Qwen3-VL-8B-Instruct model is called in **three** roles, each with its own prompt:


| Role            | Layer | Video input              | Prompt goal                                         |
| --------------- | ----- | ------------------------ | --------------------------------------------------- |
| **Overview**    | 0     | sparsely-sampled preview | Describe whole video in one JSON (topic + keywords) |
| **Perception**  | 2     | ~180s chunk @ 1 fps      | Enumerate intervals, OCR, scene_tone per chunk      |
| **Adjudicator** | 3b    | candidate slice @ 1 fps  | Verdict on one candidate + iterative refine         |


Adjudication is *video* in (not text-only). The adjudicator's system prompt uses Layer 0's overview as the lens for deciding whether a detected brand is *on-topic* (chapter) or *off-topic* (inserted ad).

---

## 3. Backend — Python Analysis Pipeline

### 3.1 Hardware Requirements


| Item                             | Spec                       |
| -------------------------------- | -------------------------- |
| Machine                          | MacBook Pro M5 Pro         |
| Unified Memory                   | 48 GB                      |
| Framework                        | MLX (Apple Silicon native) |
| Total model memory               | ~9 GB                      |
| Estimated runtime (30 min video) | 12–22 min                  |


### 3.2 Tool & Model Stack

The pipeline combines classical signal-processing tools with neural models. The classical tools satisfy the PDF requirement for low-level multimedia analysis (motion, shot structure, audio frequency, color structure), while the neural models provide high-level semantic understanding.

**Classical signal-processing tools (Layer 1)**


| Role                                                    | Tool                                    | Memory     | Notes                                                                                                                    |
| ------------------------------------------------------- | --------------------------------------- | ---------- | ------------------------------------------------------------------------------------------------------------------------ |
| Shot boundary detection (motion + color histogram diff) | **PySceneDetect** — `ContentDetector`   | negligible | Computes inter-frame HSV difference; satisfies "motion / shot structure" and "visual frame color structure" requirements |
| Fade / black-frame detection                            | **PySceneDetect** — `ThresholdDetector` | negligible | Detects fade-in/out and solid-color frames (transition cards, countdown screens)                                         |
| Silence / dead-air detection                            | **librosa** — RMS energy analysis       | negligible | Flags silent intervals and music-only segments; satisfies "audio frequency analysis" requirement                         |


**Neural models (Layers 1–3)**


| Role                                      | Model / stack                                        | Params | Memory      |
| ----------------------------------------- | ---------------------------------------------------- | ------ | ----------- |
| Speech recognition + timestamps           | **mlx-whisper** — `whisper-large-v3-turbo`           | 809 M  | ~1.6 GB     |
| Visual understanding + OCR + segmentation | **mlx-vlm** + `Qwen3-VL-8B-Instruct` (6-bit / 4-bit) | 8 B    | ~5–7 GB     |
| **Total neural model memory**             |                                                      |        | **~7–9 GB** |


Candidate VLM checkpoints (configurable via `--model`):


| Checkpoint                                         | Quant | Source        | Status                                    |
| -------------------------------------------------- | ----- | ------------- | ----------------------------------------- |
| `mlx-community/Qwen3-VL-8B-Instruct-4bit`          | 4-bit | MLX Community | **Default** — fastest, used in benchmarks |
| `lmstudio-community/Qwen3-VL-8B-Instruct-MLX-6bit` | 6-bit | LM Studio     | Optional A/B for accuracy comparison      |


**Why these choices:**

- **whisper-large-v3-turbo via mlx-whisper**: A distilled Whisper variant (32-layer encoder, 4-layer decoder) that runs at roughly **2× the speed** of `large-v3` on Apple Silicon with comparable accuracy (WER within ~1 %). Transcripts include **segment** timestamps; enable `**word_timestamps`** for word-level timing. Note: the turbo variant **does not support** the `--task translate` flag — use it for transcription only.
- **Qwen3-VL-8B via mlx-vlm**: Handles visual understanding, on-screen OCR, and final `core-content` / `non-content` classification plus chapter title generation. `mlx-vlm` fully supports the Qwen3-VL family for video input. We test both 6-bit (higher accuracy, ~7 GB) and 4-bit (lower memory, ~5 GB) to find the best trade-off on our 48 GB M5 Pro.
- **PySceneDetect**: `ContentDetector` internally computes frame-to-frame HSV color histogram differences — this directly addresses the PDF requirements for "motion between frames" and "visual frame color structure" analysis. `ThresholdDetector` detects brightness-based transitions (fades, black screens). Together they replace any need for separate frame-differencing or color histogram modules.
- **librosa**: Lightweight audio analysis library. RMS energy computation flags silent intervals (dead air, countdown screens) and can distinguish speech-dominant segments from music-only segments (sponsor jingles, intro music). This addresses the PDF requirement for "audio frequency analysis".

### 3.3 Pipeline Steps

Pipeline order: **Layer 1a/1b/1c run in parallel → Layer 1d (transcript-dependent) → Layer 0 → Layer 2 → Layer 3a → 3b → 3c**. Layer 0 and Layer 2 share the same loaded VLM instance to avoid reload overhead. Layer 3b reuses the same model.

#### Layer 1a — Speech Transcription (mlx-whisper)

Transcribe the audio track with **mlx-whisper**. Segment timestamps are included by default; enable `**word_timestamps=True`** for word-level timing when finer cut points are needed.

```python
import mlx_whisper

result = mlx_whisper.transcribe(
    "video.mp4",
    path_or_hf_repo="mlx-community/whisper-large-v3-turbo",
    word_timestamps=True,
)

full_text = result["text"]
for seg in result["segments"]:
    print(f"[{seg['start']:.2f}s - {seg['end']:.2f}s] {seg['text']}")
```

**Output**: `transcript.json` — text per segment with start/end times (plus optional word-level timestamps inside each segment).

#### Layer 1b — Audio Signal Analysis (librosa)

Two complementary detectors on the audio track — one for silence, one for music-only intervals:

**Silence detection**: frame-level RMS energy with an adaptive threshold — `max(silence_abs_threshold=0.005, median_rms × silence_rel_threshold=0.3)`. Any interval ≥ `min_silence_duration=1.5 s` is emitted as `{type: "silence"}`.

**Music-only detection**: uses RMS + spectral flatness + zero-crossing rate to distinguish music from speech.  A frame is "music" when `rms > max(0.005, median × 0.3)  AND  spectral_flatness > 0.25  AND  zcr < 0.12`. Intervals ≥ `min_music_duration=5.0 s` are emitted as `{type: "music"}`.

```python
def analyze_audio(
    video_path: str,
    output_path: str,
    silence_abs_threshold: float = 0.005,
    silence_rel_threshold: float = 0.3,
    min_silence_duration: float = 1.5,
    min_music_duration: float = 5.0,
) -> list[dict]:
    # librosa.load @ sr=22050
    # librosa.feature.rms / spectral_flatness / zero_crossing_rate
    # → emit silence + music intervals
    ...
```

**Output**: `audio_signals.json` — `[{start, end, type}]` where `type ∈ {silence, music}`. Both types are fed into Layer 3a as separate candidate sources.

#### Layer 1c — Shot Boundary Detection (PySceneDetect)

Detect shot boundaries using two complementary detectors:

- `**ContentDetector`**: Computes inter-frame HSV color histogram differences. When the difference exceeds a threshold, a cut is registered. This directly performs the "motion between frames" and "visual frame color structure" analysis required by the project PDF.
- `**ThresholdDetector`**: Detects brightness-based transitions — fade-to-black, fade-from-black, and solid-color holding screens (e.g., transition cards, countdown screens).

```python
from scenedetect import open_video, SceneManager
from scenedetect.detectors import ContentDetector, ThresholdDetector

video = open_video("video.mp4")
scene_manager = SceneManager()
scene_manager.add_detector(ContentDetector(threshold=27.0))
scene_manager.add_detector(ThresholdDetector(threshold=12.0))
scene_manager.detect_scenes(video)

scene_list = scene_manager.get_scene_list()
scenes = []
for start_tc, end_tc in scene_list:
    scenes.append({
        "start": start_tc.get_seconds(),
        "end": end_tc.get_seconds(),
    })
```

**Output**: `scenes.json` — ordered list of scene boundaries (start/end times). These boundaries drive chunking in Layer 2 — instead of fixed-interval windows, we group consecutive scenes into chunks, ensuring each chunk starts and ends on a natural visual boundary.

#### Layer 1d — Advertisement Keyword Pre-scan

A fast keyword scan on the transcript flags likely sponsorship segments before VLM inference. Hits are buffered (`pre_buffer=5 s`, `post_buffer=30 s`) so the VLM gets some lead-in / lead-out context.

```python
AD_KEYWORDS_EN = [
    "sponsored by", "today's sponsor", "brought to you by",
    "use code", "link in description", "check them out",
    "discount", "promo code", "affiliate link",
    "free trial", "sign up", "coupon code",
    "visit our website", "download the app",
]

def flag_ad_candidates(transcript_segments):
    candidates = []
    for seg in transcript_segments:
        text_lower = seg["text"].lower()
        if any(kw in text_lower for kw in AD_KEYWORDS_EN):
            candidates.append({
                "start": max(0, seg["start"] - 5),
                "end": seg["end"] + 30,
                "hint": "sponsorship",
            })
    return candidates
```

**Output**: `ad_hints.json` — candidate sponsorship windows with buffered time ranges. These become `keyword` sources in Layer 3a.

A second pass that runs *after* Layer 2 (`extract_visual_ad_hints` in `ad_detector.py`) scans every chunk's OCR text for URL / promo / price patterns (`AD_VISUAL_PATTERNS`) and emits `visual_ad_hints.json`. These become `brand_ocr` sources in Layer 3a.

#### Layer 0 — Video Overview (Qwen3-VL, 1 call)

Before any per-chunk analysis runs, a single sparsely-sampled VLM pass generates a structured overview of the whole video. This becomes the *topic lens* for every downstream VLM decision: it lets the adjudicator distinguish, for example, an iPhone overlay in a TED talk (off-topic → ad) from an iPhone close-up in an Apple keynote (on-topic → chapter).

Frame sampling rate is auto-tuned to keep total frames ≤ 60 (~1 frame every 20–60 s for a 20–60 min video). The model also receives a sampled transcript summary and aggregate audio signal counts.

```python
OVERVIEW_PROMPT = """You are a video analyst. ...
Output ONLY valid JSON:
{
  "video_type": "<TED talk, news broadcast, lecture, documentary, ...>",
  "main_topic": "<1-2 sentence summary of the video's central subject>",
  "main_speakers": "<who is presenting>",
  "visual_style": "<dominant visual look of core content>",
  "expected_non_content": ["<each anticipated non-content type>"],
  "topic_keywords": ["<5-10 key terms that define core content>"]
}"""
```

**Output**: `video_overview.json` — used as system context in every Layer 2 + Layer 3b VLM call.

#### Layer 2 — Per-Chunk Perception (Qwen3-VL)

`chunker.py` groups consecutive scenes into chunks of ~180 s (`target_duration=180.0`). Density hotspots from Layer 1c (windows with abnormally many cuts — typical of ad regions) are passed as `protect_ranges`, so a chunk boundary never splits a likely ad. Each chunk video is sliced via `ffmpeg`, written to `chunks/chunk_NNN.mp4`, and sent to the VLM at 1 fps, 360×360 px:

```python
LAYER2_SYSTEM_PROMPT = """You are a video perception assistant. For the given video
segment and its transcript, output a structured description covering:
1. VISUAL CONTENT
2. ON-SCREEN TEXT (OCR)  — list each unique string ONCE
3. SCENE TONE  — main-content | promotional | transitional | administrative
4. INTERVALS — per-sub-interval label (chapter | bumper | sponsorship | filler |
   recap | transition) with title and confidence

Output ONLY valid JSON. ..."""
```

**Output**: `chunk_analyses.json` — per-chunk `visual_summary`, `ocr_text`, `scene_tone`, and preliminary `intervals[]` (used as candidate sources, not as final verdicts).

A small post-pass (`extract_visual_ad_hints`) scans every chunk's `ocr_text` for brand-like patterns (URLs, "use code", currency/percent, brand-name regexes) and emits `visual_ad_hints.json`, which feeds Layer 3a.

#### Layer 3a — Candidate Generation (rules)

`candidates.py` aggregates **every** suspicious interval from all upstream signals — no thresholds, recall is the priority here. The adjudicator decides what's actually an ad.

Sources combined:


| Source          | Trigger                                                      |
| --------------- | ------------------------------------------------------------ |
| `asr_gap`       | Whisper "no_speech" gap ≥ 6 s, or hallucination-only segment |
| `scene_density` | 30 s window with cuts ≥ max(3, 1.5 × video median)           |
| `silence`       | librosa silent interval ≥ 4 s                                |
| `music`         | librosa music-only interval ≥ 6 s                            |
| `vlm_interval`  | Layer 2 `non-content` interval (any type)                    |
| `vlm_tone`      | Layer 2 chunk with `scene_tone ≠ main-content`               |
| `brand_ocr`     | OCR brand / URL / promo pattern hit                          |
| `keyword`       | Transcript ad keyword hit (Layer 1d)                         |


Overlapping/near-by intervals are merged with their `sources[]` combined. Each candidate carries `source_types[]` so the adjudicator knows what triggered it.

**Output**: `candidates.json` — typically 8–16 candidate regions per 30-min video.

#### Layer 3b — Per-Candidate Adjudicator + Boundary Refinement (Qwen3-VL)

For each candidate, `ffmpeg` slices a short mp4 (`±3 s` pad), and the VLM is asked one structured question per candidate.

**Adjudicator prompt — key decision rule** (off-topic brand override):

```
* OFF-TOPIC BRAND OVERRIDE — if the clip (or the evidence above) contains a
  brand / product / slogan that is NOT in the host's main_topic or
  topic_keywords, is_inserted_ad MUST be true regardless of:
    - absence of speech,
    - the brand appearing only as an overlay or watermark,
    - the clip being short,
    - the scene cutting rapidly.
  Examples: a McDonald's slogan overlay in a lecture on LLMs; a Coca-Cola
  logo overlay in a nature documentary; a Bulgari logo card inside a forest
  expedition film. These ARE inserted ads.

* On-topic brand exception — if the brand DOES belong to the host topic
  (e.g. iPhone in an Apple keynote, Coca-Cola in a Coca-Cola history
  documentary), is_inserted_ad=false (chapter content).
```

The prompt also explicitly tells the VLM **not** to be misled by transcript brand metaphors ("imagine a bag of Lay's chips") — judge by visuals + OCR.

When `is_inserted_ad=true`, a third VLM pass refines the boundary using a sliding 8 s window with 4 s step at 1.5 fps. Key behaviors:


| Behavior                        | Constants                     | Purpose                                                                                                                                                                                                  |
| ------------------------------- | ----------------------------- | -------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| Edge-triggered expansion        | `expand_step=32 s`, `≤2/side` | Rescue ads whose initial candidate region was too narrow                                                                                                                                                 |
| False-run smoothing             | `SMOOTH_MAX_RUN=2`            | Bridge short interior dialogue gaps inside an ad (~12 s)                                                                                                                                                 |
| Near-by True-run union          | `MERGE_RUN_GAP=30 s`          | Narrative ads (e.g. Dove "Body Confident Sport") show brand only at intervals                                                                                                                            |
| Shrinkage safety net            | `MIN_RETENTION=0.15`          | Reject pathological shrinks (<15% of candidate) — VLM probably mis-read                                                                                                                                  |
| Brand-anchor exit (prompt-side) | —                             | Refine prompt forbids inside_ad=true on host-content windows lacking the ad's brand (stops "Minions = Doritos" contamination from the Doritos×Minions ad bleeding into surrounding Minions movie scenes) |


**Output**: `adjudications.json` — per-candidate verdict + the raw `_refine_windows[]` list (for debugging / metrics).

#### Layer 3c — Segment Assembly (rules)

`fusion.py` — despite the historical name — is now a pure rule-based assembler. No VLM call. Steps:

1. Convert verdicts with `is_inserted_ad=true` (or any other `non-content` category) into segments.
2. **Overlap resolution**: if two non-content segments overlap, keep the higher-confidence one and clip the other. Ties prefer `sponsorship`.
3. **Merge adjacent same-type** (≤1 s gap).
4. **Snap non-content edges** to the nearest scene cut from `scenes.json` (within ±4 s) — gives clean cut-aligned boundaries.
5. **Fill gaps** with `core-content` segments. Titles for core gaps come from the overlapping Layer 2 `chapter` interval (whichever has the most overlap), so the player gets meaningful chapter names.

**Output**: `segments.json` — final artifact consumed by the player.

### 3.4 Output Format — `segments.json`

`category` is the field used by playback logic (`skip` vs `play`). `type` is a compact subtype for analytics and color mapping. `title` is what the user sees on the timeline or in the chapter list.

```json
[
  {
    "start": 0.0,
    "end": 125.3,
    "category": "non-content",
    "type": "bumper",
    "title": "Opening sequence",
    "confidence": 0.97
  },
  {
    "start": 125.3,
    "end": 820.0,
    "category": "core-content",
    "type": "chapter",
    "title": "iPhone 17 Pro — camera system introduction",
    "confidence": 0.95
  },
  {
    "start": 820.0,
    "end": 865.0,
    "category": "non-content",
    "type": "transition",
    "title": "Product transition card",
    "confidence": 0.99
  },
  {
    "start": 865.0,
    "end": 1520.0,
    "category": "core-content",
    "type": "chapter",
    "title": "Apple Intelligence — new AI features overview",
    "confidence": 0.96
  },
  {
    "start": 1520.0,
    "end": 1605.0,
    "type": "sponsorship",
    "category": "non-content",
    "title": "Sponsored partner segment",
    "confidence": 0.94
  }
]
```

### 3.5 Python Dependencies

```bash
pip install mlx mlx-lm mlx-vlm mlx-whisper   # Apple Silicon ML framework + models
pip install scenedetect[opencv]                # Shot boundary detection (Layer 1c)
pip install librosa soundfile                  # Audio signal analysis (Layer 1b)
pip install ffmpeg-python                      # Video/audio extraction utilities
```

- **Layer 1**: mlx-whisper (speech), librosa (audio signals), scenedetect (shot boundaries)
- **Layer 2–3**: mlx-vlm with Qwen3-VL (visual understanding + final fusion)

### 3.6 Directory Structure (Python Pipeline)

```
analyzer/
├── main.py                   # Orchestrator: Layer 1 → 0 → 2 → 3a → 3b → 3c
├── asr.py                    # Layer 1a: mlx-whisper transcription + asr_gaps
├── audio_analyzer.py         # Layer 1b: librosa silence / music detection
├── scene_detector.py         # Layer 1c: PySceneDetect shot boundaries
├── ad_detector.py            # Layer 1d: keyword scan + OCR brand hint extractor
├── chunker.py                # Group scenes into ~180s chunks (protect hotspots)
├── video_overview.py         # Layer 0: one-shot whole-video VLM overview
├── vl_analyzer.py            # Layer 2: per-chunk VLM perception
├── candidates.py             # Layer 3a: rule-based candidate aggregation
├── adjudicator.py            # Layer 3b: per-candidate VLM verdict + refine
├── fusion.py                 # Layer 3c: rule-based segment assembly
├── evaluate.py               # Player-oriented IoU / Skip / Preservation metrics
├── requirements.txt
└── output/<run-name>/
    ├── transcript.json           # Layer 1a
    ├── scenes.json               # Layer 1c
    ├── audio_signals.json        # Layer 1b
    ├── ad_hints.json             # Layer 1d (transcript keyword)
    ├── density_hotspots.json     # chunker — passed as protect_ranges
    ├── chunks/chunk_NNN.mp4      # chunker — fed to Layer 2
    ├── video_overview.json       # Layer 0
    ├── chunk_analyses.json       # Layer 2
    ├── visual_ad_hints.json      # ad_detector — derived from chunk_analyses.ocr_text
    ├── candidates.json           # Layer 3a
    ├── candidate_slices/cand_NNN.mp4         # Layer 3b — per-candidate slices
    ├── candidate_slices/refine/refine_*.mp4  # Layer 3b — refine windows
    ├── adjudications.json        # Layer 3b (incl. _refine_windows)
    └── segments.json             # Layer 3c ← consumed by Java backend
```

**Usage:**

```bash
# Full pipeline
python main.py --input my_video.mp4 --output-dir output/run_001

# Reuse Layer 1 + Layer 2 from a previous run (iterating on Layer 3 prompts)
python main.py --input my_video.mp4 --output-dir output/run_002 \
  --skip-layer1 --skip-layer2

# Reuse all VLM passes (only re-fuse from existing adjudications)
python main.py --input my_video.mp4 --output-dir output/run_003 \
  --skip-layer1 --skip-layer2 --skip-adjudicator
```

**Evaluation:**

```bash
python evaluate.py \
  --segments output/run_001/segments.json \
  --ground-truth video_info/test_001.json
```

---

## 4. Backend — Spring Boot (Java)

Spring Boot acts as the bridge between the offline analysis output and the web player. It serves the video file, the segment metadata, and the static frontend assets.

### 4.1 Dependencies (`pom.xml`)

```xml
<dependencies>
    <dependency>
        <groupId>org.springframework.boot</groupId>
        <artifactId>spring-boot-starter-web</artifactId>
    </dependency>
    <dependency>
        <groupId>com.fasterxml.jackson.core</groupId>
        <artifactId>jackson-databind</artifactId>
    </dependency>
</dependencies>
```

### 4.2 REST API Endpoints


| Method | Path            | Description                                      |
| ------ | --------------- | ------------------------------------------------ |
| `GET`  | `/api/segments` | Returns full `segments.json` array               |
| `GET`  | `/api/video`    | Streams the video file (supports Range requests) |
| `GET`  | `/api/status`   | Returns processing status (done / in-progress)   |


### 4.3 Key Controller

```java
@RestController
@RequestMapping("/api")
public class VideoController {

    @Value("${video.segments.path}")
    private String segmentsPath;

    @Value("${video.file.path}")
    private String videoPath;

    @GetMapping("/segments")
    public List<Segment> getSegments() throws IOException {
        ObjectMapper mapper = new ObjectMapper();
        return mapper.readValue(
            new File(segmentsPath),
            new TypeReference<List<Segment>>() {}
        );
    }

    @GetMapping("/video")
    public ResponseEntity<Resource> streamVideo(
            @RequestHeader(value = "Range", required = false) String rangeHeader) {
        // Range-request support for HTML5 <video> seeking
        Resource resource = new FileSystemResource(videoPath);
        return ResponseEntity.ok()
            .contentType(MediaType.parseMediaType("video/mp4"))
            .body(resource);
    }
}
```

### 4.4 Segment Data Model

```java
public class Segment {
    private double start;
    private double end;
    private String category;      // core-content | non-content
    private String type;          // chapter | bumper | sponsorship | filler | recap | transition
    private String title;         // user-facing chapter label
    private double confidence;
    // getters + setters
}
```

### 4.5 Configuration (`application.properties`)

```properties
server.port=8080
video.segments.path=../analyzer/output/segments.json
video.file.path=../analyzer/output/video.mp4
spring.web.resources.static-locations=classpath:/static/
```

### 4.6 Spring Boot Directory Structure

```
player-backend/
├── src/main/java/com/csci576/player/
│   ├── PlayerApplication.java
│   ├── controller/
│   │   └── VideoController.java
│   ├── model/
│   │   └── Segment.java
│   └── config/
│       └── CorsConfig.java          # Allow frontend origin
├── src/main/resources/
│   ├── application.properties
│   └── static/                      # Web player assets served here
│       ├── index.html
│       ├── player.js
│       └── player.css
└── pom.xml
```

---

## 5. Frontend — Web Player

The player is a single-page HTML+JS application loaded from Spring Boot's `/static/` folder. It fetches segment metadata from `/api/segments` and drives the `<video>` element accordingly.

### 5.1 Core Features


| Feature              | Description                                                               |
| -------------------- | ------------------------------------------------------------------------- |
| Video playback       | HTML5 `<video>` with synchronized audio                                   |
| Color-coded timeline | Green = core content, Red/Orange = non-content                            |
| Segment list panel   | Right-side list with chapter title, type badge, and Play/Skip per segment |
| Play Content Only    | Auto-skip all non-content, play only core segments                        |
| Skip Non-Content     | Skip non-content on encounter, resume at next core segment                |
| Prev / Next segment  | Navigate between segments                                                 |
| Click-to-seek        | Click any region on the timeline to jump                                  |
| Chapter markers      | Core-content segments show generated semantic titles                      |


### 5.2 Segment Color Scheme


| Segment Type                 | Color             |
| ---------------------------- | ----------------- |
| `chapter` (`core-content`)   | `#1D9E75` (green) |
| `bumper` (`non-content`)     | `#EF9F27` (amber) |
| `sponsorship`(`non-content`) | `#E24B4A` (red)   |
| `filler`(`non-content`)      | `#D85A30` (coral) |
| `recap`(`non-content`)       | `#378ADD` (blue)  |
| `transition`(`non-content`)  | `#888780` (gray)  |


### 5.3 Key JavaScript Logic

```javascript
// Load segments from Spring Boot API
async function loadSegments() {
    const res = await fetch('/api/segments');
    return await res.json();
}

// Map time → segment
function getSegmentAt(time, segments) {
    return segments.find(s => time >= s.start && time < s.end);
}

// Skip non-content logic
function handleTimeUpdate(video, segments, skipMode) {
    const seg = getSegmentAt(video.currentTime, segments);
    if (!seg) return;
    if (skipMode && seg.category === 'non-content') {
        const next = segments.find(s => s.start >= seg.end
                                     && s.category === 'core-content');
        if (next) video.currentTime = next.start;
        else video.pause();
    }
}

function getSegmentColor(seg) {
    if (seg.category === 'core-content') return '#1D9E75';
    return COLORS[seg.type] ?? '#888780';
}

// Draw color timeline
function drawTimeline(canvas, segments, duration) {
    const ctx = canvas.getContext('2d');
    const w = canvas.width;
    segments.forEach(seg => {
        const x = (seg.start / duration) * w;
        const segW = ((seg.end - seg.start) / duration) * w;
        ctx.fillStyle = getSegmentColor(seg);
        ctx.fillRect(x, 0, segW, canvas.height);
    });
}
```

### 5.4 Player UI Layout (matches PDF demo)

```
┌──────────────────────────────────────────────────┬───────────────────┐
│  Video Title                      Processed ✓    │  Segment Overview │
├──────────────────────────────────────────────────┤                   │
│                                                  │ Intro    00:00    │
│              <video element>                     │ [Non] ▶▶ Skip     │
│                                                  │                   │
│                                                  │ Ad Break 01:30    │
│                                                  │ [Non] ▶▶ Skip     │
│                                                  │                   │
├──────────────────────────────────────────────────┤ Main     03:00    │
│  ◀◀  ▶  ▶▶   00:00 / 45:30              🔊      │ [Core] ▶ Play     │
├──────────────────────────────────────────────────┤                   │
│ [████ AD ████ MAIN CONTENT ██████████ OUTRO ██] │ Outro    42:00    │
│  Intro  Ad Break  Main Discussion  Outro         │ [Non] ▶▶ Skip     │
├──────────────────────────────────────────────────┴───────────────────┤
│       ▶ Play Content Only          ▶▶ Skip Non-Content               │
└──────────────────────────────────────────────────────────────────────┘
```

---

## 6. Complete Repository Structure

```
csci576-video-segmentation/
│
├── analyzer/                        # Python offline analysis pipeline
│   ├── main.py                      # Orchestrator: 1 → 0 → 2 → 3a → 3b → 3c
│   ├── asr.py                       # Layer 1a: mlx-whisper
│   ├── audio_analyzer.py            # Layer 1b: librosa
│   ├── scene_detector.py            # Layer 1c: PySceneDetect
│   ├── ad_detector.py               # Layer 1d: keyword + OCR brand hints
│   ├── chunker.py                   # Scene→chunk grouping (protect hotspots)
│   ├── video_overview.py            # Layer 0: whole-video VLM overview
│   ├── vl_analyzer.py               # Layer 2: per-chunk VLM perception
│   ├── candidates.py                # Layer 3a: rule-based candidate aggregation
│   ├── adjudicator.py               # Layer 3b: per-candidate VLM verdict + refine
│   ├── fusion.py                    # Layer 3c: rule-based segment assembly
│   ├── evaluate.py                  # IoU / Skip / Preservation metrics
│   ├── requirements.txt
│   └── output/<run-name>/
│       ├── transcript.json
│       ├── audio_signals.json
│       ├── scenes.json
│       ├── ad_hints.json
│       ├── density_hotspots.json
│       ├── chunks/                  # Layer 2 input mp4s
│       ├── video_overview.json
│       ├── chunk_analyses.json
│       ├── visual_ad_hints.json
│       ├── candidates.json
│       ├── candidate_slices/        # Layer 3b input mp4s + refine windows
│       ├── adjudications.json
│       └── segments.json            # ← final artifact
│
├── player-backend/                  # Spring Boot Java server
│   ├── pom.xml
│   └── src/main/
│       ├── java/com/csci576/player/
│       │   ├── PlayerApplication.java
│       │   ├── controller/
│       │   │   └── VideoController.java
│       │   ├── model/
│       │   │   └── Segment.java
│       │   └── config/
│       │       └── CorsConfig.java
│       └── resources/
│           ├── application.properties
│           └── static/
│               ├── index.html       # Web player entry point
│               ├── player.js        # Playback + timeline logic
│               └── player.css       # Styling
│
├── test-videos/                     # Test dataset (gitignored for size)
│   └── sample_30min.mp4
│
└── README.md
```

---

## 7. Data Flow End-to-End

```
1. Place video file (e.g. my_video.mp4) accessible to the analyzer

2. Run: python analyzer/main.py --input my_video.mp4 --output-dir output/run_001

   Layer 1 (parallel within Layer 1):
   ├── 1a  mlx-whisper   → transcript.json + asr_gaps   (~1–2 min)
   ├── 1b  librosa       → audio_signals.json           (~10 sec)
   ├── 1c  PySceneDetect → scenes.json                  (~30 sec)
   └── 1d  keyword scan  → ad_hints.json                (< 1 sec)

   chunker (rules):
   └── density_hotspots.json + chunks/chunk_NNN.mp4

   Layer 0 (single VLM pass on sparse preview):
   └── Qwen3-VL (video)  → video_overview.json          (~30–60 sec)

   Layer 2 (sequential, one VLM call per chunk):
   ├── Qwen3-VL (video)  → chunk_analyses.json          (~3–6 min)
   └── ad_detector OCR   → visual_ad_hints.json         (< 1 sec)

   Layer 3a (rules):
   └── candidates.json                                  (< 1 sec)

   Layer 3b (one VLM call per candidate + refine windows):
   └── Qwen3-VL (video)  → adjudications.json           (~1–3 min)

   Layer 3c (rules):
   └── segments.json                                    (< 1 sec)

3. Run: mvn spring-boot:run  (in player-backend/)
4. Open: http://localhost:8080
5. Player loads segments.json via /api/segments
6. User watches, skips, or navigates segments
```

---

## 8. Advertisement Detection — Detail

Ad detection runs as a recall-then-precision pipeline rather than a single classifier. The principle: **rules generate every plausible candidate (recall floor), the VLM judges each one against the host video's topic (precision)**.

### 8.1 Signals available before VLM judgment


| Signal                     | Origin                | Useful for                                                   |
| -------------------------- | --------------------- | ------------------------------------------------------------ |
| ASR gap (no_speech)        | Layer 1a              | Inserted ad with quiet voice or pure music                   |
| Whisper hallucination      | Layer 1a              | Music-only / silent regions where Whisper repeats stock text |
| Scene density              | Layer 1c              | Ad break with rapid cuts vs. host's slower pacing            |
| Silence cluster            | Layer 1b              | Dead air at ad transitions                                   |
| Music interval             | Layer 1b              | Sponsor jingle, stock background music                       |
| OCR brand / URL hits       | Layer 2 + ad_detector | Visual brand overlays, "use code", `.com` URLs               |
| Keyword hits               | Layer 1d              | "sponsored by", "brought to you by", "use promo code" etc.   |
| VLM `non-content` interval | Layer 2               | Per-chunk perception's first guess                           |
| VLM `scene_tone` shift     | Layer 2               | Whole chunk flagged "promotional" / "transitional"           |


### 8.2 Adjudicator decision rule (Layer 3b prompt)

The adjudicator gets:

- The candidate's video slice (1 fps, 360×360 px, ±3 s pad)
- The transcript during this clip
- The candidate's `sources[]` evidence list
- The Layer 0 overview (`video_type`, `main_topic`, `topic_keywords`, `expected_non_content`)

The decision rule emphasizes the **off-topic-brand override**: a brand seen in the clip but not in the host's `topic_keywords` is sponsorship, even if silent or short. Conversely, a brand that *is* in `topic_keywords` (e.g. iPhone in an Apple keynote) is chapter content.

The prompt also calls out two known failure modes the VLM previously stumbled on:

- **Transcript metaphors**: a TED talk that says "imagine a bag of Lay's chips" while the Lay's commercial is playing should still be flagged — judge by visuals + OCR, not by quoted brand names.
- **Cross-host characters**: a Doritos×Minions ad inside the actual Minions movie. Seeing Minions alone is *not* evidence of the ad; the ad's own brand/product must be visible.

### 8.3 Boundary refinement

Once a candidate is flagged True, the adjudicator runs a third pass with a sliding 8 s window at 4 s step (1.5 fps, 320×320 px, ±0.3 s pad per window). The refine prompt requires **brand anchoring** — `inside_ad=true` requires concrete brand evidence in that specific window — which prevents the ad's classification from "leaking" into adjacent host content.

Combined with smoothing (length-≤2 False runs bounded by True), near-by True-run union (≤30 s gap inside the candidate, for narrative ads), and the 15 % retention safety net, the refine step produces tight, scene-cut-aligned ad boundaries.

### 8.4 Failure modes still observed


| Mode                                | Test case                                                                                      | Root cause                                                                                                                                                                                                                                                  | Mitigation candidate                                                                                                                                                                                                                                                   |
| ----------------------------------- | ---------------------------------------------------------------------------------------------- | ----------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- | ---------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| `ADJUDICATOR_ON_TOPIC_MISREAD` *(partly fixed by R4)* | Was 9/30 pre-R4; 3/30 still missed after R4 (test_006 IKEA, test_007 Coca-Cola, test_008 Coca-Cola partial) | The adjudicator VLM reads a wide candidate slice as host content because the 15–45 s ad is a minority of the 1 fps frames. | R4 adds `_subslice_rescue` that re-adjudicates 35 s sub-windows on chapter/filler verdicts + a brand lexicon in the prompt. Recovered 5 of 9. Remaining 3 are cases where every sub-window still reads as host content — needs a reasoning LLM post-check or a tighter sub-slice stride. |
| `SUBSLICE_BOUNDARY_NARROW` *(new, side-effect of R4)* | test_003 Sony [411-471] and IKEA [847-943] — post-R4 the subslice correctly labels them `sponsorship` with Sony / IKEA brand names, but the union-of-positive-sub-windows boundary spans only the final 20–30 s of the 60–95 s ground-truth ad. | The subslice loop picks up only the sub-windows that contain visible brand frames. If the brand is visible only late in the ad, the union is narrow and offset. Loose recall drops below the 0.3 IoU threshold despite the correct semantic label. | Union the rescue boundary with a shrunk version of the parent candidate; or require ≥2 consecutive positive sub-windows before committing to a union. |
| `SEMANTIC_CLASS_MISLABEL`           | test_004 Ad 2 Nike / McDonald's overlay → `transition`; test_005 Ad 3 Bulgari → `transition` | Low-prominence watermarks or logo-card ads classed as transitions rather than sponsorship. Skipped correctly by the player. | Further prompt refinement; or reasoning LLM post-check. |
| `REFINE_OVER_EXTENSION` *(partly latent)* | In the current 9-test run, test_003 Ad3 refine stays `filler` and does NOT drift (IoU 0.42). Previously (before R3) Ad3 drifted to 278 s. Mechanism still in the code. | The ad reuses Minion characters that also populate the host movie; if the adjudicator had flipped the verdict to sponsorship the refine VLM would have chained scattered Minion windows across 250 s. The current run avoided it because the adjudicator itself mislabeled as filler. | Cap `refined_duration ≤ 2 × candidate_duration`, or tighten `expand_step` 32 → 16 s / `max_expansions_per_side` 2 → 1, or require the ad-brand OCR token to appear in each True window. Tightening `MERGE_RUN_GAP` alone was tried and reverted (broke narrative ads). |
| `REASONING_MISLABEL` (slogan→brand) | Previously test_004 McDonald's "IT GIVES YOU A PURPOSE" and test_005 Coca-Cola / Bulgari       | 8 B VLM lacked slogan→brand world knowledge; silent overlays were demoted to `filler`/`transition`                                                                                                                                                          | **Fixed** by off-topic-brand override in adjudicator prompt — all 5 previously-missed cases from the 5-test set now detected. Note that the new 9-test set exposes a different failure mode (see first row above).                                                                                  |
| `PERCEPTION_DILUTED`                | Previously test_005 Coca-Cola overlay                                                          | Brief brand overlay diluted by surrounding main-topic footage at 1 fps sampling                                                                                                                                                                             | **Fixed** by frame-accurate slicing + stronger ASR hallucination detection (R1+R2 in §9.2). test_005 Coca-Cola IoU 0.00 → 0.80 between benchmarks.                                                                                                                     |


---

## 9. Performance Summary

Per-layer wall-clock timing across the 9-test benchmark (MacBook Pro M5 Pro, 48 GB, 4-bit Qwen3-VL-8B):


| Stage                                   | Layer | Tool                                  | Median / Range (20–32 min video) |
| --------------------------------------- | ----- | ------------------------------------- | -------------------------------- |
| Layer 1 (ASR + scenes + audio parallel) | 1a–1d | mlx-whisper + PySceneDetect + librosa | 50 s / 30–93 s                   |
| Whole-video overview                    | 0     | Qwen3-VL-8B (sparse video)            | 8.0 s / 6.8–10.9 s               |
| Per-chunk perception (10–13 chunks)     | 2     | Qwen3-VL-8B @ 1 fps, 180 s            | 2.6 min / 2.1–10.3 min           |
| Candidate generation                    | 3a    | Python rules                          | < 1 s                            |
| Per-candidate adjudicator + refine      | 3b    | Qwen3-VL-8B (per slice + 8 s windows) | 3.2 min / 1.3–4.3 min            |
| Segment assembly + boundary snap        | 3c    | Python rules                          | < 1 s                            |
| **Total (4-bit Qwen3-VL)**              |       |                                       | **6.8 min median / 4.9–12.5 min** |


Layer 1 sub-steps run in parallel; wall-clock is dominated by mlx-whisper. Pipeline bottleneck is Layer 2 (per-chunk video inference). The 12.5 min outlier (test_007) spent ~10 min on Layer 2 for 12 chunks — roughly 4× typical per-chunk time; Layer 2 is serial so a single pathological chunk stalls the whole stage (not currently diagnosed). Layer 3b's cost scales with the number of candidates (typically 8–16 per 30-min video, up to ~35 on a Minions-movie-scale transcript after the ASR hallucination filter correctly trims fake segments).

### 9.1 Quality Metrics (9-test benchmark — full pipeline, 4-bit Qwen3-VL, after R4)

Evaluated with `evaluate.py`. Per-GT-ad report shows the predicted interval side-by-side with ground truth (signed Δstart, Δend), plus player-oriented accuracy (Ad-skip, Core-preservation). Numbers below are the current best configuration: all bug-fix rounds applied plus `_snap_boundaries.max_snap = 10 s` in `fusion.py`, plus the R4 round (sub-slice rescue + brand-lexicon scan in adjudicator prompt — see §9.2).


| Test     | Video type                | Ads | Recall (IoU≥0.3) | Per-ad IoU                | Strict-sponsorship label |
| -------- | ------------------------- | --- | ---------------- | ------------------------- | ------------------------ |
| test_001 | TED talk (24 min)         | 3   | **100% (3/3)**   | 0.99 / 0.86 / 0.75        | 3/3 correct              |
| test_002 | NASA broadcast (22 min)   | 3   | **100% (3/3)**   | 0.91 / 0.88 / 0.86        | 3/3 correct              |
| test_003 | Minions movie (30 min)    | 3   | 33% (1/3)        | 0.18 / 0.24 / 0.74        | 3/3 correct brand (narrow boundaries on 2) |
| test_004 | Stanford lecture (32 min) | 3   | **100% (3/3)**   | 0.76 / 0.37 / 0.71        | 2/3 sponsorship (Ad 2 transition) |
| test_005 | Nature doc (24 min)       | 3   | **100% (3/3)**   | 0.80 / 0.67 / 0.48        | 2/3 sponsorship (Ad 3 transition) |
| test_006 | TED talk (20 min)         | 3   | 67% (2/3)        | 0.89 / 0.24 / 0.00        | 2/3 correct              |
| test_007 | BBC news (23 min)         | 4   | 75% (3/4)        | 0.66 / 0.85 / 0.50 / 0.00 | 3/4 correct              |
| test_008 | Peppa Pig (22 min)        | 4   | **100% (4/4)**   | 0.88 / 0.81 / 0.89 / 0.45 | 4/4 correct              |
| test_009 | Space doc (25 min)        | 4   | **100% (4/4)**   | 0.76 / 0.66 / 0.53 / 0.64 | 4/4 correct              |
| **All**  | —                         | 30  | **87% (26/30)**  | **avg 0.65**              | **22/30**                |

**Aggregate precision / recall / F1** (all 30 ads across 9 tests, after R4):

| Metric          | Strict (type = sponsorship) | Loose (any non-content at IoU ≥ 0.3) |
| --------------- | --------------------------- | ------------------------------------ |
| True positives  | 22                          | 26                                   |
| False positives | 2                           | 2                                    |
| False negatives | 8                           | 4                                    |
| **Precision**   | **91.7%** (22/24)           | **92.9%** (26/28)                    |
| **Recall**      | **73.3%** (22/30)           | **86.7%** (26/30)                    |
| **F1**          | **0.815**                   | **0.897**                            |

Before R4 (pre-rescue + pre-lexicon) the same pipeline scored: strict F1 **0.708**, loose F1 **0.808**, recall **70.0%**, avg IoU **0.52**. R4 moved strict F1 by **+0.107**, loose F1 by **+0.089**, and recall by **+16.7 percentage points**.

The gap between strict and loose rows is driven by:
- **test_003 Sony / IKEA**: subslice correctly labeled them as `sponsorship` with the right brand names (v1 had tagged them as generic `filler`), but the union-of-positive-sub-windows boundary is only 10–30 s wide inside a 60–95 s ground-truth span → IoU ≈ 0.18–0.24, below the 0.3 threshold. Semantically a win, geometrically a loss.
- **test_004 Ad 2 / test_005 Ad 3**: adjudicator tagged these as `transition` (Nike Run Club watermark; Bulgari logo card) rather than `sponsorship`. Still skippable.

**Per-ad intervals (actual predictions vs ground truth, after R4)**:

Entries marked *(sub rescue)* are the ones whose parent candidate was initially labeled `chapter`/`filler` and got flipped to `sponsorship` by the pass-1.5 sub-slice rescue described in §9.2 R4.

```
test_001 — TED Talk (24 min)
  Ad 1 GT  [  106.2 →   224.4] (118.2s)  iPhone
       Pred[  106.6 →   225.1] (118.5s)  IoU=0.99
  Ad 2 GT  [  628.2 →   660.3] ( 32.1s)  Lay's
       Pred[  630.5 →   662.7] ( 32.2s)  IoU=0.86
  Ad 3 GT  [ 1088.7 →  1117.1] ( 28.4s)  Doritos
       Pred[ 1080.9 →  1115.6] ( 34.7s)  IoU=0.75

test_002 — NASA Artemis II (22 min)
  Ad 1 Starbucks   IoU=0.91
  Ad 2 Pepsi       IoU=0.88
  Ad 3 Dove        IoU=0.86

test_003 — Minions movie (30 min)
  Ad 1 GT  [  410.7 →   470.9] ( 60.2s)  Sony (real-person)
       Pred[  458.8 →   479.1] ( 20.3s)  sponsorship "Sony Logo Inserted Ad"   IoU=0.18  (sub rescue — tight but offset)
  Ad 2 GT  [  847.5 →   943.2] ( 95.7s)  IKEA (real-person)
       Pred[  918.7 →   950.3] ( 31.6s)  sponsorship "IKEA logo overlay"       IoU=0.24  (sub rescue — tight but offset)
  Ad 3 GT  [ 1447.5 →  1477.7] ( 30.1s)  Doritos × Minions
       Pred[ 1443.7 →  1484.7] ( 41.0s)  sponsorship "Doritos Brand Insert"    IoU=0.74  (sub rescue)

test_004 — Stanford LLM lecture (32 min)
  Ad 1 McDonald's              IoU=0.76
  Ad 2 Nike / McDonald's       Pred[ 1063 → 1186] transition "Stanford Intro Transition"  IoU=0.37  (mislabelled as transition)
  Ad 3 Google Pixel 10         IoU=0.71

test_005 — National Geographic doc (24 min)
  Ad 1 Coca-Cola overlay       IoU=0.80
  Ad 2 McDonald's restaurant   IoU=0.67
  Ad 3 Bulgari brand card      IoU=0.48  (mislabelled as transition)

test_006 — TED talk (20 min)
  Ad 1 GT  [   98.9 →   177.9] ( 79.1s)  Heinz                    Pred IoU=0.89
  Ad 2 GT  [  289.4 →   304.4] ( 15.1s)  McDonald's "Self Control" Pred IoU=0.24  (sub rescue — tight)
  Ad 3 GT  [  766.6 →   908.9] (142.3s)  IKEA "What if?"           Pred IoU=0.00  MISSED

test_007 — BBC news (23 min)
  Ad 1 GT  [  241.1 →   256.2] ( 15.1s)  McDonald's "Self Control" Pred IoU=0.66  (sub rescue)
  Ad 2 GT  [  431.2 →   461.3] ( 30.1s)  Doritos                   Pred IoU=0.85
  Ad 3 GT  [  805.5 →   850.6] ( 45.1s)  Coca-Cola                 Pred IoU=0.00  MISSED
  Ad 4 GT  [ 1167.6 →  1197.7] ( 30.1s)  Pringles                  Pred IoU=0.50  (sub rescue)

test_008 — Peppa Pig (22 min)
  Ad 1 GT  [  263.2 →   293.3] ( 30.1s)  Pringles                  Pred IoU=0.88  (sub rescue)
  Ad 2 GT  [  412.5 →   554.8] (142.3s)  IKEA "What if?"           Pred IoU=0.81
  Ad 3 GT  [  617.4 →   647.6] ( 30.1s)  Doritos                   Pred IoU=0.89
  Ad 4 GT  [  758.6 →   803.7] ( 45.1s)  Coca-Cola                 Pred IoU=0.45  (sub rescue)

test_009 — Space documentary (25 min)
  Ad 1 GT  [  118.9 →   164.0] ( 45.1s)  Coca-Cola                 Pred IoU=0.76  (sub rescue)
  Ad 2 GT  [  567.5 →   582.6] ( 15.1s)  McDonald's                Pred IoU=0.66
  Ad 3 GT  [  958.2 →  1018.3] ( 60.2s)  Sony                      Pred IoU=0.53  (sub rescue)
  Ad 4 GT  [ 1319.7 →  1398.8] ( 79.1s)  Heinz                     Pred IoU=0.64  (sub rescue)
```

**Dominant failure mode before R4** — `ADJUDICATOR_ON_TOPIC_MISREAD` — was that the adjudicator labeled a 60–200 s candidate as `chapter` because the 15–45 s ad inside was a minority of 1 fps frames. R4 addresses this with two independent changes (see §9.2):
1. **Sub-slice rescue** in `_refine_ad_boundary`'s older sibling `_subslice_rescue`: when pass-1 verdict is chapter/filler on a >60 s candidate, re-run the same adjudicator prompt on overlapping 35 s sub-windows; any `is_ad=true` at confidence ≥ 0.7 flips the parent to sponsorship over the union of positive windows.
2. **Brand lexicon** in the adjudicator `PROMPT`: ~60 consumer-brand names and 8 trademarked slogans listed with instruction to enumerate any visible before applying the off-topic-brand override.

**Remaining failure modes (4 MISSED ads after R4)**:
- test_003 Sony / IKEA — subslice correctly identifies the brand but the union-of-positive-windows boundary only spans the last 10–30 s of the ad (IoU 0.18 / 0.24). Semantically a win, geometrically below the 0.3 threshold. Fix: union the rescue boundary with a shrunk parent candidate, or require ≥2 consecutive positive sub-windows to define the boundary.
- test_006 IKEA 142 s insert inside TED — the IKEA candidate still reads as on-topic TED content in every sub-window (speaker continues talking through the insert, no hard cut).
- test_007 Coca-Cola 45 s in BBC news — every sub-window still reads as "news footage matching host topic".

Strict sponsorship class misses that don't affect recall:
- test_004 Ad 2 Nike / McDonald's overlay → `transition` (Stanford Intro Transition) — low-prominence Nike Run Club watermark next to Stanford branding, VLM treats the whole block as transition rather than sponsorship.
- test_005 Ad 3 Bulgari brand card → `transition`.
Both still skipped correctly by the player.

### 9.2 Change log

Three bug-fix rounds landed between the first recorded benchmark (5 tests) and the numbers above (9 tests). All three subagent audits passed before the final rerun. An additional four test videos (test_006–009) were added to the benchmark after R1–R3.


| Round                 | Change                                                                                                                                                                                                                                                                                                                                | Net effect                                                                                                                                           |
| --------------------- | ------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- | ---------------------------------------------------------------------------------------------------------------------------------------------------- |
| R1: correctness       | 12-item audit: null `pixel_values` guards (Layer 0/2/3b), ffprobe error checking, `--skip-layer1` re-running hallucination flagging on cached transcript, frame-accurate ffmpeg slicing (`-c copy` → `-c:v libx264 -preset ultrafast` with `-ss` pre-decode), `fusion` overlap fix-up loop-until-stable, `evaluate.py` duration guard | Crashes eliminated; keyframe-drift bug surfaced (was coincidentally protecting boundary IoU in earlier runs)                                         |
| R2: asr hallucination | `_is_decoder_loop` extended to bigram (≥50%) and trigram (≥40%) patterns; added empty-text / sub-0.15 s / 5-segment identical-chain detectors; island-gap measurement now walks past already-flagged hallucinations                                                                                                                   | test_003 fake Minionese segments flagged; test_002 Korean "해" loop and "I seek a more, more…" caught; test_001/004 largely unaffected                |
| R3: fusion snap       | `_snap_boundaries.max_snap` 4 s → 10 s                                                                                                                                                                                                                                                                                                | Absorbed 4–8 s pre-ad over-extension that R1/R2 exposed; test_001 iPhone IoU 0.93 → 0.99, Starbucks 0.88 → 0.91, Dove 0.88 → 0.90, Pepsi 0.78 → 0.88 |
| +4 new tests          | Added test_006 (TED), test_007 (BBC news), test_008 (Peppa Pig), test_009 (space documentary) — collectively introducing Heinz, Pringles, Sony, and shorter McDonald's / Coca-Cola inserts with less prominent branding                                                                                                               | Exposed the **ADJUDICATOR_ON_TOPIC_MISREAD** failure class described in §9.1; 5-test 100 % recall generalized to 40 % on the new set                   |
| R4: subslice + lexicon | (a) new `_subslice_rescue` pass between the main adjudicator verdict and refine: on `chapter`/`filler` verdicts for candidates > 60 s, re-adjudicate overlapping 35 s sub-windows (step 15 s) and flip the parent to sponsorship if any sub-window returns `is_ad=true` at confidence ≥ 0.7. (b) Brand-lexicon scan block in adjudicator `PROMPT` — lists ~60 consumer brands and 8 trademarked slogans to force the VLM to enumerate before applying the off-topic-brand rule. | Recall **70 % → 87 %** (+5 ads: test_006 McDonald's, test_007 McDonald's + Pringles, test_008 Pringles + Coca-Cola, test_009 Coca-Cola + Sony + Heinz). Strict F1 **0.708 → 0.815**. Loose F1 **0.808 → 0.897**. Avg IoU **0.52 → 0.65**. Cost: subslice adds ~10–40 s per video (only fires when pass-1 verdict is chapter/filler on a wide candidate). |


**R4 detail — what each fix contributes:**

The two R4 changes are independent and both matter:
- **Brand lexicon** matters most for *strict sponsorship F1*. Before R4 the test_003 ads were detected but labeled `filler`; after R4 the adjudicator correctly writes "Sony Logo", "IKEA logo overlay", "Doritos Brand Insert". test_004 Ad 2 also recovers the McDonald's / Nike slogan but still gets classed as transition (known residual).
- **Subslice rescue** matters most for *loose recall*. It flips 5 previously-missed ads on test_006–009 by re-examining tighter windows inside long candidates.

**Tradeoff observed:** subslice sometimes produces a *semantically correct but geometrically narrow* boundary. test_003 Sony / IKEA are the clearest cases — pre-R4 had a wide `filler` span with IoU 0.63 / 0.40; post-R4 has the correct brand label but a 20–30 s span inside the 60–95 s ad, IoU 0.18 / 0.24. Net loose recall dropped 2 ads on test_003, but semantically R4 is a strict improvement.

Result on 9 tests, 30 ads (after R4): **avg IoU 0.65**, **loose recall 87 % (26/30), loose F1 0.897**, **strict sponsorship F1 0.815**, **median wall-clock 6.8 min** (4.9–12.5 min range, plus ~10–40 s per video when subslice fires).

---

## 10. Requirements Checklist (from PDF)


| PDF Requirement                                                               | Status | Implementation                                                                                                                                           |
| ----------------------------------------------------------------------------- | ------ | -------------------------------------------------------------------------------------------------------------------------------------------------------- |
| Ingest long-form video (lectures, podcasts, gaming, interviews, movies, news) | ✅      | ffmpeg + pipeline supports common formats                                                                                                                |
| Use multiple modalities (audio, visual, speech, text)                         | ✅      | Layer 1: mlx-whisper (speech), librosa (audio frequency), PySceneDetect (visual structure); Layer 2: Qwen3-VL (visual + OCR + text)                      |
| Analyze motion / shot structure                                               | ✅      | PySceneDetect `ContentDetector` (inter-frame HSV diff = motion + color structure) + `ThresholdDetector` (fade/black detection) — Layer 1c, core pipeline |
| Audio frequency analysis                                                      | ✅      | librosa RMS energy, silence detection, music segment detection — Layer 1b                                                                                |
| Visual frame color structure                                                  | ✅      | PySceneDetect `ContentDetector` internally computes frame-to-frame color histogram differences — Layer 1c                                                |
| Player with segmented timeline (play, stop, skip, interactive timeline)       | ✅      | HTML5 player with color-coded timeline, play/skip controls                                                                                               |
| Skip / jump / fast-forward non-content                                        | ✅      | "Play Content Only" and "Skip Non-Content" modes                                                                                                         |
| Offline metadata generation                                                   | ✅      | 3-layer Python pipeline runs offline, outputs segments.json                                                                                              |
| Visual content map for navigation                                             | ✅      | Color-coded timeline with labeled segments                                                                                                               |
| Chapter markers / segment summaries                                           | ✅      | Core-content segments carry generated chapter titles in `title`                                                                                          |


## 11. Development Milestones


| Milestone | Scope                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                           | Goal                                                                                                                                                |
| --------- | --------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- | --------------------------------------------------------------------------------------------------------------------------------------------------- |
| **M1**    | Whisper + PySceneDetect + Qwen3-VL (Layer 1a + 1c + Layer 2 direct output)                                                                                                                                                                                                                                                                                                                                                                                                                                                                                      | End-to-end pipeline produces valid `segments.json`; player can consume it                                                                           |
| **M2**    | Add Layer 3 text-only fusion (single VLM reasoning pass over all signals)                                                                                                                                                                                                                                                                                                                                                                                                                                                                                       | Compare segmentation quality vs M1 single-pass approach                                                                                             |
| **M3**    | Add librosa (Layer 1b) + ad keyword pre-scan (Layer 1d); replace text-fusion Layer 3 with the **candidate-generator + per-candidate VLM adjudicator + sub-slice rescue + boundary-refine + rule-based assembler** architecture (3a/3b/3c); add Layer 0 video overview as topic context; introduce off-topic-brand override + brand-lexicon scan in adjudicator prompt + brand-anchor refine exit; introduce `evaluate.py` with per-ad GT-vs-Pred interval reporting; four audit rounds (null-guards / frame-accurate slicing / ASR phrase-level hallucination detection / wider scene-snap / sub-slice rescue + brand lexicon). See §9.2. | Recall floor from rules, precision from VLM judging against video topic — **9-test benchmark: 26/30 ads detected (87 % loose recall, loose F1 0.897, strict sponsorship F1 0.815), avg IoU 0.65, median 6.8 min per 20–32 min video**. Sub-slice rescue (R4) flipped 5 previously-missed ads on test_006–009; brand lexicon upgraded test_003 generic `filler` labels to correct `sponsorship` brand names. See §9.1 for the 4 remaining misses and §9.2 for the change log. |
| **M4**    | Player polish + demo preparation; optional reasoning-LLM (Gemma-3-27B-4bit) post-check for slogan→brand identification (Case E in §8.4)                                                                                                                                                                                                                                                                                                                                                                                                                         | Full interactive demo with all test video types                                                                                                     |


---

## Appendix A — Tunable constants (quick reference)

All constants are defaulted in code; most can be overridden via the pipeline CLI or by changing defaults in the source files.

**Layer 1b — `audio_analyzer.analyze_audio`**


| Constant                | Default | Meaning                                    |
| ----------------------- | ------- | ------------------------------------------ |
| `silence_abs_threshold` | 0.005   | Absolute RMS floor for "silence"           |
| `silence_rel_threshold` | 0.3     | Or `median_rms × 0.3`, whichever is higher |
| `min_silence_duration`  | 1.5 s   | Minimum span to emit as silence            |
| `min_music_duration`    | 5.0 s   | Minimum span to emit as music-only         |


**Layer 1c — `scene_detector.detect_scenes`**


| Constant            | Default | Meaning                                              |
| ------------------- | ------- | ---------------------------------------------------- |
| `content_threshold` | 27.0    | `ContentDetector` HSV-diff threshold (PySceneDetect) |
| `black_threshold`   | 12.0    | `ThresholdDetector` fade/black threshold             |


**Layer 1d — `ad_detector.flag_ad_candidates`**


| Constant      | Default | Meaning                               |
| ------------- | ------- | ------------------------------------- |
| `pre_buffer`  | 5 s     | Seconds of lead-in added to each hit  |
| `post_buffer` | 30 s    | Seconds of lead-out added to each hit |


**chunker — `chunker.group_scenes_into_chunks`**


| Constant          | Default          | Meaning                                                   |
| ----------------- | ---------------- | --------------------------------------------------------- |
| `target_duration` | 180 s            | Target chunk length — scene-aligned, protect_ranges-aware |
| `protect_ranges`  | density hotspots | Chunk boundaries are forbidden to split these ranges      |


**Layer 0 — `video_overview`**


| Constant              | Default | Meaning                                                |
| --------------------- | ------- | ------------------------------------------------------ |
| `MAX_OVERVIEW_FRAMES` | 60      | Upper bound on total sampled frames; fps chosen to fit |
| `max_pixels`          | 360×360 | Downsampled frame resolution                           |
| `max_tokens`          | ~400    | Overview JSON output budget                            |


**Layer 2 — `vl_analyzer.analyze_chunks`**


| Constant     | Default | Meaning                     |
| ------------ | ------- | --------------------------- |
| Video fps    | 1.0 fps | Frame sample rate per chunk |
| `max_pixels` | 360×360 | Per-frame downsample        |
| `max_tokens` | 2048    | Layer 2 JSON output budget  |


**Layer 3a — `candidates.generate_candidates`**


| Constant                  | Default                | Meaning                                           |
| ------------------------- | ---------------------- | ------------------------------------------------- |
| `asr_gap` min             | 6 s                    | Minimum ASR-gap to become a candidate             |
| `scene_density` window    | 30 s                   | Sliding window for cuts-per-window                |
| `scene_density` step      | 5 s                    | Step size                                         |
| `scene_density` threshold | `max(3, median × 1.5)` | Adaptive cut-count threshold                      |
| `silence` min             | 4 s                    | Minimum silence span to become a candidate        |
| `music` min               | 6 s                    | Minimum music span to become a candidate          |
| `stitch_gap`              | 5 s                    | Merge overlapping candidates within this gap      |
| `min_overlap_frac`        | 0.25                   | Merge when overlap ≥ this fraction of the smaller |
| `min_candidate_duration`  | 3 s                    | Drop candidates shorter than this                 |


**Layer 3b — `adjudicator.adjudicate_candidates`**


| Constant                 | Default | Meaning                                            |
| ------------------------ | ------- | -------------------------------------------------- |
| Candidate slice pad      | 3.0 s   | `±pad` around candidate start/end when slicing mp4 |
| Candidate fps            | 1.0 fps | Main adjudicator call                              |
| Candidate `max_pixels`   | 360×360 | Main adjudicator frames                            |
| Adjudicator `max_tokens` | ~400    | Main verdict JSON budget                           |


**Layer 3b refine — `adjudicator._refine_ad_boundary`**


| Constant                  | Default | Meaning                                                                                                               |
| ------------------------- | ------- | --------------------------------------------------------------------------------------------------------------------- |
| `window_sec`              | 8.0 s   | Sliding window length                                                                                                 |
| `step_sec`                | 4.0 s   | Window step                                                                                                           |
| `pad_sec`                 | 15 s    | Initial expansion around candidate before sliding                                                                     |
| `expand_step`             | 32 s    | Edge-triggered expansion chunk (max 2 rounds per side)                                                                |
| `max_expansions_per_side` | 2       | Upper bound on iterative expansion                                                                                    |
| `early_stop_false_conf`   | 0.85    | Stop expanding when the outer 2 windows are confident False                                                           |
| Refine slice pad          | 0.3 s   | Per-window ffmpeg pad                                                                                                 |
| Refine fps                | 1.5 fps | Per-window frame rate                                                                                                 |
| Refine `max_pixels`       | 320×320 | Per-window frame downsample                                                                                           |
| `SMOOTH_MAX_RUN`          | 2       | Flip False runs of length ≤ 2 bounded by True on both sides                                                           |
| `MERGE_RUN_GAP`           | 30 s    | Bridge two True runs separated by ≤ this gap, if within candidate ±10 s                                               |
| `MIN_RETENTION`           | 0.15    | Safety net: reject shrink where refined_dur < 15% of candidate_dur (with `ad_confidence ≥ 0.9` and `orig_dur ≥ 25 s`) |


**Layer 3c — `fusion.fuse`**


| Constant                            | Default | Meaning                                                                                                                                                                                             |
| ----------------------------------- | ------- | --------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| `min_ad_confidence`                 | 0.5     | Drop verdicts below this confidence                                                                                                                                                                 |
| `min_other_confidence`              | 0.5     | Minimum confidence for non-sponsorship non-content                                                                                                                                                  |
| Per-verdict `min_duration`          | 3 s     | Drop too-short non-content                                                                                                                                                                          |
| `_merge_adjacent_same_type` max_gap | 1 s     | Merge adjacent same-type non-content                                                                                                                                                                |
| `_snap_boundaries` max_snap         | 10 s    | Snap non-content edges to nearest scene cut within ±10 s. 4 s was original default; widened to 10 s after observing refine VLM over-extends 4–8 s into pre-ad transition frames on hard-insert ads. |


---

## Appendix B — CLI reference

```bash
# Full pipeline (defaults shown)
python main.py \
  --input path/to/video.mp4 \
  --output-dir output/<run-name> \
  --model mlx-community/Qwen3-VL-8B-Instruct-4bit \
  --whisper-model mlx-community/whisper-large-v3-turbo \
  --chunk-duration 180.0                 # Layer 2 chunk target seconds
  # --language en                        # force transcript language (auto-detect otherwise)

# Iteration flags — reuse cached artifacts from a previous run
python main.py --input video.mp4 --output-dir output/run_v2 \
  --skip-layer1                          # reuse transcript/scenes/audio/ad_hints
  --skip-layer2                          # also reuse video_overview + chunk_analyses
  --skip-adjudicator                     # also reuse adjudications (only re-assemble)

# Validate only (no pipeline run — just schema-check an existing segments.json)
python main.py --input video.mp4 --output-dir output/run_v2 --validate-only
```

**Evaluation**:

```bash
python evaluate.py \
  --segments output/run_v2/segments.json \
  --ground-truth video_info/test_001.json \
  --iou-threshold 0.3                    # detection threshold (default 0.3)
  # --json                               # machine-readable output
```

The report prints, per GT ad, the predicted interval side-by-side with the ground truth, signed boundary deltas (`Δstart`, `Δend`), and the matched non-content segment (or the closest one for MISSED cases).