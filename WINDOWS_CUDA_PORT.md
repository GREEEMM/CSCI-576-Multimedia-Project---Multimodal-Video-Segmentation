# Windows + NVIDIA CUDA porting guide

Reference build runs on Apple Silicon via [MLX](https://github.com/ml-explore/mlx).
This guide covers what to change for a Windows machine with an NVIDIA GPU.

**Scope is small.** Most of the analyzer is already framework-agnostic
PyTorch / NumPy / ffmpeg. The only MLX-specific code lives in two files:

| File | What it does | What you replace it with |
|---|---|---|
| [`Project/analyzer_v3/vlm.py`](Project/analyzer_v3/vlm.py) | Loads Qwen3-VL via `mlx_vlm`, exposes `call_vlm_video()` | `transformers` + `bitsandbytes` 4-bit on CUDA |
| [`Project/analyzer_v3/asr.py`](Project/analyzer_v3/asr.py) | Whisper transcription via `mlx_whisper` | `faster-whisper` (CT2 backend) on CUDA |

Everything else (CLIP rerank, CLAP audio, sentence-transformers, scene
detection, ffmpeg, fusion, adjudicator, frontend) is already
PyTorch/HuggingFace-based and auto-detects `cuda` when available — no edits
needed.

---

## 1. Hardware + OS

- **GPU**: NVIDIA with **≥ 12 GB VRAM** (Qwen3-VL-8B in 4-bit fits in ~6-7
  GB; in fp16 needs ~16 GB). RTX 3060 12GB or better recommended.
- **CUDA**: 12.1 or newer (driver + toolkit).
- **OS**: Windows 10/11 (or any Linux distro — same instructions apply).
- **RAM**: 16 GB system minimum, 32 GB comfortable (Whisper + CLIP + CLAP
  + Qwen3-VL all loaded simultaneously is ~10 GB CPU/GPU mixed).
- **Disk**: ~30 GB free for model weights + analyzer caches.

---

## 2. Environment setup

### Python

Install **Python 3.11** from python.org (3.12 / 3.13 also fine, but pin
to one). Add Python to PATH during installation.

### ffmpeg

Required by all detectors. Either:

```powershell
# Option A — Chocolatey
choco install ffmpeg

# Option B — Scoop
scoop install ffmpeg

# Option C — Manual: download from gyan.dev/ffmpeg, extract, add bin/ to PATH
```

Verify: `ffmpeg -version` should print version info.

### CUDA drivers

Install latest NVIDIA driver from nvidia.com (it bundles the CUDA runtime
that PyTorch needs). Verify: `nvidia-smi` should list the GPU.

### Project + venv

```powershell
git clone https://github.com/GREEEMM/CSCI-576-Multimedia-Project---Multimodal-Video-Segmentation.git
cd CSCI-576-Multimedia-Project---Multimodal-Video-Segmentation\Project

python -m venv .venv
.venv\Scripts\activate
python -m pip install --upgrade pip
```

### Install dependencies (CUDA-flavored)

There's no committed `requirements.txt` for the CUDA path; install
explicitly:

```powershell
# PyTorch with CUDA 12.1 wheels
pip install torch==2.4.0 torchvision torchaudio --index-url https://download.pytorch.org/whl/cu121

# VLM stack
pip install transformers>=4.45 accelerate>=0.30 bitsandbytes>=0.43

# ASR (replaces mlx_whisper)
pip install faster-whisper>=1.0

# Embeddings (CLIP + CLAP + sentence-transformers — all PyTorch already)
pip install sentence-transformers

# Misc dependencies the analyzer imports
pip install opencv-python scenedetect numpy librosa imagehash Pillow
pip install ffmpeg-python decord

# Skip these — they're MLX-only and won't install on Windows anyway:
#   mlx, mlx-vlm, mlx-whisper
```

### Model weights

First run will auto-download ~10 GB. To pre-download:

```powershell
huggingface-cli download Qwen/Qwen3-VL-8B-Instruct
huggingface-cli download openai/clip-vit-base-patch32
huggingface-cli download laion/larger_clap_general
huggingface-cli download sentence-transformers/all-MiniLM-L6-v2
```

`faster-whisper` downloads its CT2-converted Whisper weights on first call.

---

## 3. Code changes

Two files to rewrite. The public function signatures stay identical so the
rest of the analyzer needs no edits.

### 3.1 `Project/analyzer_v3/vlm.py`

Replace the entire file:

```python
"""Qwen3-VL load + generate wrapper — CUDA build (transformers + bitsandbytes).

Drop-in replacement for the MLX version. Same public API:
  - get_vlm()          → (model, processor)
  - call_vlm_video()   → (parsed_dict, raw_text, gen_seconds, input_tokens)
  - parse_json()       → unchanged
"""
from __future__ import annotations
import json
import logging
import re
import time
from functools import lru_cache
from pathlib import Path

import torch
from transformers import (
    AutoModelForVision2Seq,
    AutoProcessor,
    BitsAndBytesConfig,
)
from qwen_vl_utils import process_vision_info  # `pip install qwen-vl-utils`

from .config import VLM_MODEL

logger = logging.getLogger(__name__)


@lru_cache(maxsize=1)
def get_vlm(model_id: str = VLM_MODEL):
    """Load the VLM once per process. Returns (model, processor)."""
    # The mlx-community / lmstudio-community model IDs from config.py are
    # MLX-only — map them to the upstream HF repo.
    hf_id = _map_to_hf(model_id)
    quant = BitsAndBytesConfig(
        load_in_4bit=True,
        bnb_4bit_compute_dtype=torch.float16,
        bnb_4bit_quant_type="nf4",
    )
    t0 = time.time()
    logger.info(f"[vlm] loading {hf_id} (4-bit on CUDA)")
    model = AutoModelForVision2Seq.from_pretrained(
        hf_id,
        device_map="cuda",
        quantization_config=quant,
        torch_dtype=torch.float16,
        trust_remote_code=True,
    ).eval()
    processor = AutoProcessor.from_pretrained(hf_id, trust_remote_code=True)
    logger.info(f"[vlm] loaded in {time.time() - t0:.1f}s")
    return model, processor


def _map_to_hf(mlx_id: str) -> str:
    """Map MLX-community model IDs to upstream HF repos."""
    if "Qwen3-VL-8B-Instruct" in mlx_id:
        return "Qwen/Qwen3-VL-8B-Instruct"
    if "Qwen3-VL-4B-Instruct" in mlx_id:
        return "Qwen/Qwen3-VL-4B-Instruct"
    return mlx_id  # assume already a valid HF id


def parse_json(text: str) -> dict | None:
    """Best-effort JSON extraction from VLM output. Identical to MLX version."""
    if not text:
        return None
    s = text.strip()
    s = re.sub(r"^```(?:json)?\s*", "", s)
    s = re.sub(r"\s*```\s*$", "", s)
    try:
        v = json.loads(s)
        return v if isinstance(v, dict) else None
    except json.JSONDecodeError:
        pass
    m = re.search(r"\{[\s\S]*\}", s)
    if m:
        try:
            v = json.loads(m.group())
            return v if isinstance(v, dict) else None
        except json.JSONDecodeError:
            pass
    return None


def call_vlm_video(
    system_prompt: str,
    user_text: str,
    video_path: str | Path,
    max_pixels: int = 360 * 360,
    fps: float = 1.0,
    max_tokens: int = 1024,
) -> tuple[dict | None, str, float, int]:
    """Single VLM call with one video input. Returns (parsed, raw, secs, tin)."""
    model, processor = get_vlm()

    messages = [
        {"role": "system", "content": [{"type": "text", "text": system_prompt}]},
        {"role": "user", "content": [
            {"type": "video", "video": str(video_path),
             "max_pixels": max_pixels, "fps": fps},
            {"type": "text", "text": user_text},
        ]},
    ]
    text = processor.apply_chat_template(
        messages, tokenize=False, add_generation_prompt=True
    )
    image_inputs, video_inputs = process_vision_info(messages)
    inputs = processor(
        text=[text], images=image_inputs, videos=video_inputs,
        padding=True, return_tensors="pt",
    ).to(model.device)

    # Determinism — see "Determinism gotcha" in §4.
    torch.manual_seed(0)
    torch.cuda.manual_seed_all(0)

    t0 = time.time()
    with torch.no_grad():
        output_ids = model.generate(
            **inputs,
            max_new_tokens=max_tokens,
            do_sample=False,        # greedy / argmax = temperature=0
            temperature=1.0,        # ignored when do_sample=False, but explicit
        )
    dt = time.time() - t0

    # Strip the input prompt; only decode the new tokens.
    new_tokens = output_ids[:, inputs["input_ids"].shape[1]:]
    raw = processor.batch_decode(new_tokens, skip_special_tokens=True)[0]
    parsed = parse_json(raw)
    tin = int(inputs["input_ids"].shape[1])
    return parsed, raw, dt, tin
```

Also: `pip install qwen-vl-utils` (provides `process_vision_info`, the
video-frame extractor that mlx-vlm bundled internally).

### 3.2 `Project/analyzer_v3/asr.py`

Replace the `mlx_whisper` import + the `transcribe()` body. Keep
`get_transcript()` and the cache logic unchanged.

```python
# Top of file: replace
#   import mlx_whisper
# with:
from faster_whisper import WhisperModel

DEFAULT_MODEL = "large-v3"   # was "mlx-community/whisper-large-v3-turbo"

# ... keep get_transcript() unchanged ...

# Replace the transcribe() body:
@lru_cache(maxsize=1)
def _get_whisper():
    model = WhisperModel(DEFAULT_MODEL, device="cuda", compute_type="float16")
    return model


def transcribe(video_path: str, output_path: str,
                video_duration: float | None = None,
                model_id: str = DEFAULT_MODEL) -> dict:
    """Run Whisper, persist to output_path, return the transcript dict."""
    t0 = time.time()
    model = _get_whisper()

    # faster-whisper iterates segments lazily; collect into a list so we
    # can mirror the mlx_whisper output shape exactly.
    segments, info = model.transcribe(
        video_path,
        beam_size=5,
        language=None,                  # auto-detect
        vad_filter=True,                # builtin VAD trims long silences
        word_timestamps=False,
    )
    out_segments = []
    for s in segments:
        out_segments.append({
            "id": s.id,
            "start": float(s.start),
            "end": float(s.end),
            "text": s.text,
            "no_speech_prob": float(s.no_speech_prob),
            "avg_logprob": float(s.avg_logprob),
        })

    # Detect ASR gaps the same way the MLX path does (≥ 8 s of no segment).
    asr_gaps = []
    if video_duration is not None:
        cursor = 0.0
        for s in out_segments:
            if s["start"] - cursor >= 8.0:
                asr_gaps.append({"start": round(cursor, 2),
                                  "end": round(s["start"], 2)})
            cursor = max(cursor, s["end"])
        if video_duration - cursor >= 8.0:
            asr_gaps.append({"start": round(cursor, 2),
                              "end": round(video_duration, 2)})

    # Same hallucination-detection heuristic as the MLX version (if any
    # — copy from the original asr.py).
    output = {
        "text": " ".join(s["text"] for s in out_segments),
        "language": info.language,
        "segments": out_segments,
        "asr_gaps": asr_gaps,
    }
    Path(output_path).parent.mkdir(parents=True, exist_ok=True)
    Path(output_path).write_text(json.dumps(output, indent=2))
    elapsed = time.time() - t0
    logger.info(f"[asr] transcribed {len(out_segments)} segments, "
                 f"{len(asr_gaps)} ASR gap(s), {elapsed:.1f}s")
    return output
```

Look at the original [asr.py](Project/analyzer_v3/asr.py) for any
hallucination-detection / segment-filtering rules and port them verbatim
— they operate on the dict shape, not on MLX tensors.

### 3.3 `Project/analyzer_v3/config.py` — VLM_MODEL default

Change the default away from the MLX-community ID:

```python
VLM_MODEL = os.environ.get(
    "VLM_MODEL",
    "Qwen/Qwen3-VL-8B-Instruct",   # was: mlx-community/Qwen3-VL-8B-Instruct-4bit
)
```

The frontend's quality selector (`fast` / `standard` / `high`) still works
— `_map_to_hf()` in the new `vlm.py` translates the MLX-community IDs to
the upstream HF repos. Or update `AnalyzerRunner.vlmModelFor()` in the Java
frontend to emit HF IDs directly:

```java
// Project/frontend/src/main/java/edu/usc/csci576/player/service/AnalyzerRunner.java
private static String vlmModelFor(String quality) {
    if ("fast".equalsIgnoreCase(quality))     return "Qwen/Qwen3-VL-4B-Instruct";
    if ("high".equalsIgnoreCase(quality))     return "Qwen/Qwen3-VL-8B-Instruct";  // no 6-bit on HF
    return "Qwen/Qwen3-VL-8B-Instruct";   // standard (4-bit via bitsandbytes)
}
```

(8B-6bit is MLX-only; on CUDA the natural quants are 4-bit (bitsandbytes
NF4) or fp16. So the `high` slot becomes "same model, fp16 instead of
4-bit" — lower throughput, marginally higher precision.)

---

## 4. Determinism gotcha

The reference build pins `temperature=0` + `mx.random.seed(0)` for
byte-stable output across cold runs. PyTorch CUDA equivalent:

```python
import torch
torch.manual_seed(0)
torch.cuda.manual_seed_all(0)
torch.use_deterministic_algorithms(True, warn_only=True)
# Also set this env var BEFORE importing torch:
#   CUBLAS_WORKSPACE_CONFIG=:4096:8
```

Even with all of this, **CUDA cuBLAS + Flash Attention have non-deterministic
reductions for some kernels**. Cross-process determinism on NVIDIA is
unrealistic without much more effort (and often a perf hit). Same-process
re-runs should be stable enough for the analyzer's needs.

If your sponsorship F1 numbers vary by ±1 ad across cold runs, that's the
same VLM cascade non-determinism we see on MLX too — it's not your port's
fault.

---

## 5. Frontend changes

**Java side already auto-detects Windows.** [AnalyzerProperties.java](Project/frontend/src/main/java/edu/usc/csci576/player/config/AnalyzerProperties.java)
picks `<project-root>\.venv\Scripts\python.exe` on Windows automatically
(no edit needed). The jar-relative `videos/` and `segments/` dirs work
identically on all OSes.

Just build + run:

```powershell
cd Project\frontend
mvn -DskipTests package
java -jar target\player-1.0.2.jar
# open http://localhost:8080
```

Override paths via env vars if needed:

```powershell
$env:BASE_DIR = "D:\demo_data"
$env:PYTHON_BIN = "D:\my-other-venv\Scripts\python.exe"
java -jar target\player-1.0.2.jar
```

---

## 6. Smoke test

Run one video end-to-end before declaring victory:

```powershell
cd Project
.venv\Scripts\python -m analyzer_v3.run test_001
```

Expected: ~3-10 minutes, ends with:
```
wrote: analyzer_v3\output\test_001\segments.json (~12-15 segments)
total: 187.3s
```

Eval should produce sponsorship F1 within ~0.05 of the macOS baseline (0.91
macro). If it's far below, the most likely causes:

| Symptom | Likely cause |
|---|---|
| F1 in 0.0-0.3 range | VLM not producing JSON output → `call_vlm_video` returns `parsed=None`. Check raw text in logs; `apply_chat_template` may be using the wrong template for the upstream HF repo. |
| All "VLM voted not_ad" | Generation hyperparams off — verify `do_sample=False`. |
| Whisper produces empty transcripts | `faster-whisper` model didn't download or wrong device. Check GPU memory + `nvidia-smi`. |
| OOM | Drop to 4-bit quant (already default) or use Qwen3-VL-4B instead of 8B. |
| Different segments than mac | Expected within ±2 candidates per video. CUDA kernels aren't bit-identical to MLX. |

---

## 7. What you do NOT need to change

These all just work on CUDA with `device="cuda"` auto-detected:

- `analyzer_v3/signals/clip_rerank.py` — uses `transformers.CLIPModel` already, branches on `cuda > mps > cpu`
- `analyzer_v3/signals/clap_audio.py` — uses `transformers.ClapModel` already
- `analyzer_v3/signals/clip_novelty.py` + `clap_novelty.py` — read from cache files; embeddings are produced by the CLIP/CLAP code above
- `analyzer_v3/signals/frame_match.py` — pure NumPy + pHash, CPU only
- `analyzer_v3/signals/{fusion,pipeline,_util,base}.py` — math + I/O
- `analyzer_v3/signals/scene_cuts.py` — PySceneDetect (CPU)
- `analyzer_v3/signals/silence_black.py` + `audio_loudness.py` + `speech_music.py` + `encoding_disc.py` + `repetition.py` — ffmpeg + NumPy
- `analyzer_v3/detectors/*.py` — orchestration; only intro_outro/content call into vlm.py (already abstracted)
- `analyzer_v3/adjudicator.py` + `ad_pipeline.py` + `eval.py` + `run.py` + `overview.py` — pure-Python logic
- `analyzer_v3/shots.py` — PySceneDetect
- Whole frontend (`Project/frontend/`) — Java, OS-agnostic

So the porting work is ~150 lines of code in 2 files, plus dependency setup.

---

## 8. Effort estimate

A fluent PyTorch user: **half a day** for the rewrites, plus a few hours
for dependency wrangling on Windows + smoke testing one video end-to-end.

If you hit walls, the [reference MLX implementation](Project/analyzer_v3/vlm.py)
is the truth source for the exact prompt structure / parsing — port the
inputs to PyTorch tensors and the rest mirrors exactly.
