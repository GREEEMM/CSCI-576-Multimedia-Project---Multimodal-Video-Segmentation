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
running cold on a M3 Pro (8 videos, sponsorship F1 ≈ 0.91-0.93 macro
@ IoU≥0.7 across cold runs; the 1.0.3 ship is a **0.927 roll** — see
§4 for per-video breakdown). The architecture is described in §4.

### What's new in 1.0.3

- **Pass 1+2 parallel pre-process.** silence_black + repetition + Whisper
  transcription now run concurrently in a 3-worker `ThreadPoolExecutor`
  (Pass 1+2 in the architecture diagram). The three are read-only on the
  same mp4 and don't share state; Whisper releases the GIL during MLX
  inference so CPU-bound ffmpeg work overlaps. Saves ~40-90 s per video
  on cold runs (≈ 6-12 min total over 8 dev videos). Frontend stage
  badge shows "Pre-process (silence_black + repetition + whisper,
  parallel)" during this phase. Set `DISABLE_PARALLEL_PREPROCESS=1` env
  var to fall back to fully serial.
- **Repetition false-positive fix.** The detector previously matched
  ref/copy windows that overlapped in time — e.g. `[454, 823]` "matched"
  by `[484, 853]` (offset only 30 s, windows share ~92% of audio
  samples) — and audio cross-correlation trivially read 1.0 from the
  overlap. Added an explicit `if copy_start < ref_end: continue` guard
  in `find_repetitions()`. Real test_008 cold run: 9923 raw pHash
  candidates → 0 surviving (was 2 spurious 6-min false positives).
- **Frontend "processed in M:SS" badge stays in sync.** Two fixes:
  (1) `refreshCatalog()` is now atomic — both `/api/uploads` and
  `/api/jobs` must succeed to commit a state update, so a transient
  network blip on either endpoint can't clobber `state.allJobs` /
  `state.catalog` to `[]`. (2) `pollJobs()` now calls `renderHeader()`
  on every tick when a video is loaded, so freshly-arrived processingMs
  always lands in the badge — not just on the segments empty→non-empty
  transition.
- **Frontend VLM verdict panel auto-fills after job completes.** The
  pollJobs auto-attach branch was fetching segments + transcript but
  not verdicts, so the "VLM verdict / brand_hint / signal contributions"
  section in the segment cards stayed empty until manual page refresh.
  Now fetches verdicts alongside segments.
- **Frontend stage badge state machine.** During the parallel pre-process
  block, worker threads still emit `[silence_black]` / `[repetition]` /
  `[intro_outro] transcript` lines that would otherwise flicker the
  badge through those labels. `AnalyzerRunner` now tracks an
  `inParallel` flag — while in parallel mode, those three stage
  transitions are swallowed; the badge stays on "Pre-process (parallel)"
  until the first real next-stage marker (e.g. `[intro_outro] candidate`,
  `[ads]`).
- **Demo segments refreshed** from a 1.0.3 cold-run snapshot:
  macro F1 = **0.927** @ IoU ≥ 0.7 (24 TP / 3 FP / 1 FN), total
  43.1 min for 8 videos (5.4 min/video avg) on a M3 Pro. Per-video
  breakdown in §4 below. test_003's 2 cartoon-FP and test_006's
  over-wide Pringles candidate remain known unsolved structural FPs.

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
java -jar target/player-1.0.3.jar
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

If your team's release attached a pre-built `player-1.0.3.jar`, just:

```bash
java -jar player-1.0.3.jar
```

Same browser flow as above.

### Troubleshooting

- **"Address already in use" port 8080** → another process is on 8080. Run
  with `java -jar player-1.0.3.jar --server.port=8090` and open `:8090`.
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

See [`WINDOWS_CUDA_PORT.md`](WINDOWS_CUDA_PORT.md) for the dedicated porting
guide (≥ 12 GB VRAM, CUDA 12.1+; only 2 files need rewriting since CLIP and
CLAP are already PyTorch-based and auto-detect CUDA). Frontend is OS-agnostic.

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

### Sponsorship F1 (8-video dev set, IoU ≥ 0.7) — 1.0.3 cold

8B-4bit, parallel pre-process, repetition-overlap fix on. Per-video
processingMs is the wall clock for the full Pass 1-4 pipeline (frontend
upload mode, jar-spawned subprocess).

| video | F1 | TP/FP/FN | processingMs | notes |
|---|---|---|---|---|
| test_001 | 1.000 | 3/0/0 | 226.7 s | |
| test_002 | 1.000 | 3/0/0 | 192.0 s | |
| test_003 | 0.750 | 3/2/0 | 269.9 s | 2 FPs at [41.9, 59.0] + [1744.5, 1771.5] (animation/cartoon — known) |
| test_004 | 1.000 | 3/0/0 | 247.6 s | |
| test_005 | 1.000 | 3/0/0 | 232.6 s | |
| test_006 | 0.667 | 2/1/1 | 371.2 s | over-wide [35, 94.5] candidate (known structural) |
| test_007 | 1.000 | 4/0/0 | 692.8 s | (53-min Linus Tech Tips PC build, longest video) |
| test_008 | 1.000 | 3/0/0 | 352.1 s | (rep-overlap fix removed 2 spurious 6-min segs) |
| **MACRO** | **0.927** | | **2585 s ≈ 43 min total / 5.4 min avg** | |

VLM has cold-run-to-cold-run variance of ±1 candidate on close calls
(MLX lazy graph + 4-bit quantization). Same cache → byte-stable. Different
cache (e.g. test_001 vs upload_00001) → small variance.

---

## 5. Source repository

Full source: <https://github.com/GREEEMM/CSCI-576-Multimedia-Project---Multimodal-Video-Segmentation>

Per-module deep dives:
- [Project/analyzer_v3/README.md](Project/analyzer_v3/README.md) — analyzer internals + decision table
- [Project/analyzer_v3/ITERATION_LOG.md](Project/analyzer_v3/ITERATION_LOG.md) — full iteration history
- [Project/frontend/README.md](Project/frontend/README.md) — REST API + frontend functionality
