# Multimodal Video Content Map Player — Demo Release Guide

USC CSCI-576 Spring 2026 final project. This guide is for **team members
downloading the release ZIP** to run the demo on their own machines.

You have two ways to use this project:

| Path | What it does | Hardware needed |
|---|---|---|
| **Demo mode (recommended for showcase)** | Spring Boot frontend + pre-baked segments JSON | Any laptop with Java 17 + a browser. **No GPU.** |
| **Full analyzer mode** | End-to-end VLM pipeline that produces the segments JSON itself | Apple Silicon Mac (16GB+) for the reference build, **OR** a Windows / Linux box with NVIDIA GPU after porting MLX → PyTorch (see §3) |

For the demo presentation you only need **demo mode**. The pre-baked
`segments.json` files in this release are produced by the full analyzer
running cold on a M3 Pro (8 videos, sponsorship F1 ≈ 0.91 @ IoU≥0.7
across cold runs; this release ships a 0.958 roll). The architecture is
described in §4.

### What's new in 1.0.2

- **Cross-platform layout — no more `/Users/mulin/...` hard-coded paths.**
  On first start the jar creates `videos/` and `segments/` next to itself
  (or one level up if the jar lives in `target/`). Mac, Linux, and Windows
  all just work without env vars. Demo users can drop the jar in
  `~/Downloads/` and run it — uploads land at `~/Downloads/videos/`,
  segments at `~/Downloads/segments/`. Override via `BASE_DIR` env var.
- **Analyzer decoupled from frontend storage.** `analyzer_v3.run` accepts
  `--video-path <abs>` and `--segments-out <abs>`; the frontend passes
  both so analyzer doesn't need to know about the jar's videos/ layout.
  Mechanism: `--video-path` registers the abs path in a process-level
  override dict in `analyzer_v3/config.py:set_video_path_override`, and
  `video_path(video_id)` checks the registry before falling back to the
  legacy `VIDEOS_DIRS` search. So every internal caller of `video_path()`
  (ad pipeline, ts signals, content subdivider, etc.) picks up the
  override automatically — no per-layer plumbing needed.
- **No more stub-GT scaffolding.** Eval skips gracefully when the GT JSON
  is missing (frontend uploads have no GT), so we no longer need to write
  a fake `Project Material/video_info_uploaded/<id>.json` stub just to
  keep eval from crashing.
- **Python bin auto-detected per OS** (mac/linux: `<project-root>/.venv/bin/python`,
  Windows: `<project-root>/.venv/Scripts/python.exe`). Override via `PYTHON_BIN`.
- **Internal cleanup**: `Stage2Config.fix_d_novelty_min` →
  `novelty_score_ref` (the field name was a leftover from the pre-unified
  `_dual_novelty_rescue` Fix-D era; it's just the per-novelty-term
  reference value now). UI's segment-card "Note" no longer says
  "Fix-C / Fix-D rescue" — reads as "signal reviewer (unified score
  ≥ 4.7) kept it" instead.

### What's new in 1.0.1

- **Quality selector now offers 3 models** (was 2): `fast` (4B-4bit) /
  `standard` (8B-4bit, default) / `high` (8B-6bit). Same selector,
  same persistence — just one more option in the dropdown.
- **Demo segments refreshed** from a fresh 8B-4bit cold run (macro F1 =
  0.958 vs the 1.0.0 ship's 0.923 — pure VLM-roll variance, same
  architecture).
- **Adjudicator refactor**: 3 independent rescue sub-tests (`_dual_novelty`
  / `_multi_signal` / `_near_miss_combined`) collapsed into one unified
  signal score with a single LOO-CV-tuned threshold (`UNIFIED_SIGNAL_THRESHOLD = 4.7`).
  Selector behaviour byte-identical on dev (verified across two
  independent verdict sets); easier to tune as the test set grows.

---

## 1. Quick start (demo mode, no GPU)

### Prerequisites

- **Java 17** (Temurin / Oracle / OpenJDK all work)
  - Verify: `java --version` prints `17.x.x`
- **Maven 3.6+** (or use the included build artifact, see "Skip the build" below)
  - Verify: `mvn --version`
- A modern browser (Chrome, Safari, Edge, Firefox)
- The 8 source mp4 files in `Project Material/videos_with_ads/test_001.mp4 … test_008.mp4`
  - These are course-provided videos; **NOT included in the GitHub release** due to
    copyright. Get them from the course Slack / shared drive and drop them in
    that directory before starting the server.

### Steps

```bash
# 1) Build the frontend JAR (one-time)
cd Project/frontend
mvn -DskipTests package

# 2) Start the server
java -jar target/player-1.0.2.jar
# wait for "Started PlayerApplication in N seconds"

# 3) Open browser
open http://localhost:8080      # macOS
# or just paste http://localhost:8080 into your browser
```

### Demo workflow (in the browser)

1. **Click "Upload Video"** → select all 8 test mp4 files at once (multi-select supported).
   They become `upload_00001` … `upload_00008` and start playing immediately.
2. **Click "Upload Metadata JSON"** → select all 8 demo JSONs at once from
   `Project Material/demo_segments/test_001.json … test_008.json`. They get
   matched by filename (`test_001.mp4` ↔ `test_001.json`), persisted to the
   server, and the dropdown loses every "· raw" suffix.
3. Use the dropdown to switch between videos. Each shows:
   - Color-coded segment timeline (sponsorship / intro / outro / chapter / ...)
   - Per-segment expandable cards on the right with VLM verdict reason
   - "processed in M:SS" badge (the real cold-run time when the JSON was generated)
   - CC subtitles via Whisper transcript (if available)
   - Hover the timeline anywhere to see a YouTube-style thumbnail
4. **Optional: click "Process Videos"** if you want to actually re-run the
   analyzer on a video. Only works if you have the full analyzer setup (§2).

### Skip the build

If your team's release attached a pre-built `player-1.0.2.jar`, just:

```bash
java -jar player-1.0.2.jar
```

Same browser flow as above.

### Troubleshooting

- **"Address already in use" port 8080** → another process is on 8080. Run
  with `java -jar player-1.0.2.jar --server.port=8090` and open `:8090`.
- **Video doesn't play** → check the file actually exists at
  `Project Material/videos_with_ads/test_NNN.mp4`. Filename must match
  exactly (case-sensitive on Linux).
- **JSON upload says "Invalid JSON"** → make sure you grabbed the file from
  `demo_segments/`, not `video_info/` (the latter is GT, different schema).

---

## 2. Full analyzer mode (Apple Silicon)

Reference setup. Used by the maintainer to produce the demo JSONs.

### Prerequisites

- **Apple Silicon Mac** (M1/M2/M3/M4), 16GB+ RAM (8B VLM in 6-bit quant ≈ 8GB)
- macOS 14+
- **Python 3.11+**
- **ffmpeg** in PATH (`brew install ffmpeg`)
- ~30GB free disk for model weights + caches

### Setup

```bash
cd Project
python3.11 -m venv .venv
.venv/bin/pip install -r requirements.txt   # mlx, mlx-vlm, mlx-whisper, etc.
# First run also auto-downloads:
#   - lmstudio-community/Qwen3-VL-8B-Instruct-MLX-6bit  (~6 GB)
#   - openai/clip-vit-base-patch32                      (~600 MB)
#   - mlx-community/whisper-large-v3-mlx                 (~3 GB)
```

### Run

```bash
.venv/bin/python -m analyzer_v3.run test_001 test_002 … test_008
# outputs: analyzer_v3/output/<id>/{segments.json, eval.json}
# cold run: ~3-13 min per video (test_007 is the slowest at 11 min)
```

The Spring Boot frontend (§1) auto-discovers these outputs via the
`/api/segments/{id}` endpoint.

---

## 3. Full analyzer on Windows / Linux + NVIDIA GPU

The reference analyzer uses **MLX** (Apple-only). To run on CUDA you have to
swap the model backends. Below is the porting path — **not yet officially
supported**; treat as a sketch.

### Hardware

- NVIDIA GPU with **≥ 12 GB VRAM** (Qwen3-VL-8B in 4-bit fits in 8 GB; in
  fp16 needs 16-20 GB)
- CUDA 12.1+ + cuDNN
- 16-32 GB system RAM

### What needs replacing

| MLX module | CUDA replacement |
|---|---|
| `mlx`, `mlx.core` | `torch` (PyTorch 2.2+ with CUDA build) |
| `mlx_vlm` | `transformers` + `accelerate` + `bitsandbytes` (4-bit quant) |
| `mlx_whisper` | `faster-whisper` (CT2 backend) or `openai-whisper` |

### Files to edit

1. **`Project/analyzer_v3/vlm.py`** — replaces the entire module.
   Currently uses `mlx_vlm.generate` + `mx.array`. Replace with:
   ```python
   from transformers import AutoModelForVision2Seq, AutoProcessor
   import torch
   model = AutoModelForVision2Seq.from_pretrained(
       "Qwen/Qwen3-VL-8B-Instruct",
       torch_dtype=torch.float16,
       device_map="cuda",
       load_in_4bit=True,    # via bitsandbytes
   )
   processor = AutoProcessor.from_pretrained("Qwen/Qwen3-VL-8B-Instruct")
   # ... call model.generate(do_sample=False, temperature=0)
   ```
2. **`Project/analyzer_v3/asr.py`** — replace `import mlx_whisper` with:
   ```python
   from faster_whisper import WhisperModel
   model = WhisperModel("large-v3", device="cuda", compute_type="float16")
   segments, info = model.transcribe(audio_path, beam_size=5)
   ```
3. **`Project/analyzer_v3/signals/clip_*.py`, `clap_*.py`** — these use
   `mlx.core` + `mlx_vlm` for embeddings. Replace with:
   ```python
   from transformers import CLIPModel, CLIPProcessor
   clip = CLIPModel.from_pretrained("openai/clip-vit-base-patch32").to("cuda")
   # ... batch frames, model.get_image_features(...)
   ```
   Same idea for CLAP.
4. **`requirements.txt`** — replace `mlx*` lines with:
   ```
   torch>=2.2.0
   transformers>=4.45
   accelerate>=0.30
   bitsandbytes>=0.43
   faster-whisper>=1.0
   ```

### Determinism gotcha

The reference build pins `temperature=0` + `mx.random.seed(0)` for byte-stable
output. PyTorch CUDA equivalent:

```python
import torch
torch.manual_seed(0)
torch.cuda.manual_seed_all(0)
torch.use_deterministic_algorithms(True)   # may need CUBLAS_WORKSPACE_CONFIG=:4096:8
# in generate(): do_sample=False  (greedy / argmax)
```

Even with all of this, CUDA cuBLAS + Flash Attention have non-deterministic
reductions for some kernels. Cross-process determinism is unrealistic on
NVIDIA without much more effort. Same-process re-runs should be stable.

### Effort estimate

A fluent PyTorch user can finish the port in **half a day** of focused work
+ a few hours of testing. Most logic (the candidate generation, decision
table, intro/outro detector) is pure-Python and unaffected.

---

## 4. Architecture summary (what the analyzer does)

The analyzer is a 4-pass pipeline. Order matches what the frontend's stage
badge shows; each pass writes its output for the next to consume.

```
┌──────────────────────────────────────────────────────────────────┐
│  Pass 1 — cheap deterministic detectors (no VLM, no GPU)         │
├──────────────────────────────────────────────────────────────────┤
│  • silence_black: ffmpeg blackdetect ∩ silencedetect             │
│  • repetition:    pHash + FFT audio cross-correlation            │
│  → list of (start, end, type) for non-content already certain    │
└──────────────────────────────────────────────────────────────────┘
                               │
                               ▼
┌──────────────────────────────────────────────────────────────────┐
│  Pass 2 — Whisper transcript + intro/outro VLM                   │
├──────────────────────────────────────────────────────────────────┤
│  • Whisper-large-v3-turbo (mlx_whisper) on full audio            │
│  • intro:  VLM 3s sub-window scan over [0, 90s]                  │
│  • outro:  VLM 3s sub-window scan over [last_speech, duration]   │
│  → adds intro / outro to the non-content list                    │
│  (Whisper transcript is also kept for the frontend's CC overlay) │
└──────────────────────────────────────────────────────────────────┘
                               │
                               ▼
┌──────────────────────────────────────────────────────────────────┐
│  Pass 3 — Ad pipeline (the meat: candidate generation + VLM)     │
├──────────────────────────────────────────────────────────────────┤
│  3a. Signal extraction — per-video, cached at analyzer_v3/cache/ │
│      • 7 traditional signals: scene_cuts, audio_loudness,        │
│        black_frames, repetition, speech_music, encoding_disc,    │
│        clap_audio                                                │
│      • 2 video-adaptive novelty signals: clip_novelty +          │
│        clap_novelty (per-video CLIP/CLAP centroid)               │
│      • Layer 1.5: frame_match boundary refinement (dHash)        │
│      → fused into windowed candidates {ad, sub, drop}            │
│                                                                  │
│  3b. VLM adjudication (Qwen3-VL)                                 │
│      • Overview pass: sparse-sample whole video →                │
│        {video_type, main_topic, topic_keywords, …}               │
│      • Per-candidate pass: ±2s padded clip →                     │
│        {is_ad, ad_confidence, brand_hint, reason}                │
│                                                                  │
│  3c. filter_kept_ads — two-reviewer ensemble                     │
│      • VLM reviewer:    is_ad=True AND ad_confidence ≥ 0.5       │
│      • Signal reviewer: dec='ad' I-dunno bypass, OR              │
│                         _signal_score ≥ 4.7 (5-term unified      │
│                         score; LOO-CV optimum, gap < 3%)         │
│      • OR vote keeps the candidate                               │
│      • Structural veto on signal-score path when VLM cites a     │
│        generic non-ad category (credit / intro / outro / …)      │
│                                                                  │
│  3d. Outward boundary refinement (CLIP+CLAP walk past fades)     │
│  → kept ads added to non-content list                            │
└──────────────────────────────────────────────────────────────────┘
                               │
                               ▼
┌──────────────────────────────────────────────────────────────────┐
│  Pass 4 — Chapter generation for the remaining content gaps      │
├──────────────────────────────────────────────────────────────────┤
│  • Compute "gaps" left by Pass 1-3 (regions still un-typed)      │
│  • Subdivide each gap on topic boundaries (CLIP + sentence-      │
│    transformer max), VLM titler on each subdivision              │
│  → assembled into segments.json covering [0, duration] with      │
│    {start, end, type, title, confidence, processingMs}           │
└──────────────────────────────────────────────────────────────────┘
```

Frontend reads `segments.json`, color-codes the timeline, lets the user
play/scrub/skip-non-content/etc. The stage badge in the player corresponds
1:1 to the four passes above (silence_black → repetition → Whisper +
intro/outro → ad pipeline → chapter titler).

### Sponsorship F1 (8-video dev set, IoU ≥ 0.7)

| video | F1 | TP/FP/FN |
|---|---|---|
| test_001 | 1.000 | 3/0/0 |
| test_002 | 1.000 | 3/0/0 |
| test_003 | 0.857 | 3/1/0 |
| test_004 | 1.000 | 3/0/0 |
| test_005 | 1.000 | 3/0/0 |
| test_006 | 0.571 | 2/1/2 (over-wide candidate, known) |
| test_007 | 0.857 | 3/0/1 (Instacart cold-run noise) |
| test_008 | 1.000 | 3/0/0 |
| **MACRO** | **0.911** | |

VLM has cold-run-to-cold-run variance of ±1 candidate on close calls. Same
cache → byte-stable. Different cache (e.g. test_001 vs upload_00001) →
small variance. We address this via the rescue paths but can't fully
eliminate it.

---

## 5. Source repository

Full source: <https://github.com/GREEEMM/CSCI-576-Multimedia-Project---Multimodal-Video-Segmentation>

Per-module deep dives:
- [Project/analyzer_v3/README.md](Project/analyzer_v3/README.md) — analyzer internals + decision table
- [Project/analyzer_v3/ITERATION_LOG.md](Project/analyzer_v3/ITERATION_LOG.md) — full iteration history
- [Project/frontend/README.md](Project/frontend/README.md) — REST API + frontend functionality
