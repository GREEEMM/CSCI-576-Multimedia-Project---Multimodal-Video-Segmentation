"""Qwen3-VL load + generate wrapper for analyzer_v2.

Single source of truth for VLM I/O. Handles:
  - lazy model load (one global instance, cached)
  - JSON parsing with code-fence strip + regex fallback
  - both image-list and video-input call shapes
"""
from __future__ import annotations
import json
import logging
import re
import time
from functools import lru_cache
from pathlib import Path

import mlx.core as mx
from mlx_vlm import generate as _mlx_generate, load as _mlx_load
from mlx_vlm.video_generate import process_vision_info

from .config import VLM_MODEL

logger = logging.getLogger(__name__)


@lru_cache(maxsize=1)
def get_vlm(model_id: str = VLM_MODEL):
    """Load the VLM once per process. Returns (model, processor)."""
    t0 = time.time()
    logger.info(f"[vlm] loading {model_id}")
    model, processor = _mlx_load(model_id)
    logger.info(f"[vlm] loaded in {time.time() - t0:.1f}s")
    return model, processor


def parse_json(text: str) -> dict | None:
    """Best-effort JSON extraction from VLM output."""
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


def _build_kwargs(processor, messages: list[dict]):
    """Run processor on chat messages with mixed image/video content."""
    text = processor.apply_chat_template(
        messages, tokenize=False, add_generation_prompt=True
    )
    image_inputs, video_inputs, _ = process_vision_info(
        messages, return_video_kwargs=True
    )
    inputs = processor(
        text=[text], images=image_inputs, videos=video_inputs,
        padding=True, return_tensors="pt",
    )
    pv = inputs.get("pixel_values_videos", inputs.get("pixel_values"))
    if pv is None:
        raise ValueError("Processor returned no pixel values — corrupt input?")
    kwargs = {
        "input_ids": mx.array(inputs["input_ids"]),
        "pixel_values": mx.array(pv),
        "mask": mx.array(inputs["attention_mask"]),
    }
    if inputs.get("video_grid_thw") is not None:
        kwargs["video_grid_thw"] = mx.array(inputs["video_grid_thw"])
    if inputs.get("image_grid_thw") is not None:
        kwargs["image_grid_thw"] = mx.array(inputs["image_grid_thw"])
    return text, kwargs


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
        {
            "role": "user",
            "content": [
                {
                    "type": "video",
                    "video": str(video_path),
                    "max_pixels": max_pixels,
                    "fps": fps,
                },
                {"type": "text", "text": user_text},
            ],
        },
    ]
    text, kwargs = _build_kwargs(processor, messages)
    kwargs["video"] = [str(video_path)]
    # Explicit determinism knobs. mlx-vlm's DEFAULT_TEMPERATURE is already 0.0
    # (greedy / argmax sampling), but we set it here for intent + safety against
    # future default changes. Reset MLX's PRNG too — protects any video-frame
    # subsampling / dropout path that might pull from mx.random.
    kwargs.setdefault("temperature", 0.0)
    kwargs.setdefault("top_p", 1.0)
    mx.random.seed(0)
    t0 = time.time()
    result = _mlx_generate(
        model, processor, prompt=text, max_tokens=max_tokens, verbose=False,
        **kwargs,
    )
    dt = time.time() - t0
    raw = result.text if hasattr(result, "text") else str(result)
    parsed = parse_json(raw)
    tin = int(kwargs["input_ids"].shape[1])
    return parsed, raw, dt, tin
