from __future__ import annotations

import json
import logging
import re
import time
from functools import lru_cache
from pathlib import Path

import torch
from transformers import AutoModelForImageTextToText, AutoProcessor, BitsAndBytesConfig
from qwen_vl_utils import process_vision_info

from .config import VLM_MODEL

logger = logging.getLogger(__name__)

def _map_to_hf(model_id: str) -> str:
    """Map MLX-community model IDs to upstream HuggingFace repos."""
    if "Qwen3-VL-4B-Instruct" in model_id:
        return "Qwen/Qwen3-VL-4B-Instruct"
    if "Qwen3-VL-8B-Instruct" in model_id:
        return "Qwen/Qwen3-VL-8B-Instruct"
    return model_id


@lru_cache(maxsize=1)


def get_vlm(model_id: str = VLM_MODEL):
    """
    Load the VLM once per process. Returns (model, processor).

    Windows/CUDA port:
    - Original code used mlx_vlm + mlx.core.
    - This version uses Hugging Face Transformers + PyTorch CUDA.
    """
    hf_id = _map_to_hf(model_id)

    t0 = time.time()
    logger.info(f"[vlm] loading {hf_id}")

    processor = AutoProcessor.from_pretrained(
        hf_id,
        trust_remote_code=True,
    )

    quantization_config = BitsAndBytesConfig(
        load_in_4bit=True,
        bnb_4bit_quant_type="nf4",
        bnb_4bit_compute_dtype=torch.float16,
        bnb_4bit_use_double_quant=True,
    )

    try:
        model = AutoModelForImageTextToText.from_pretrained(
            hf_id,
            torch_dtype=torch.float16,
            device_map="auto",
            quantization_config=quantization_config,
            trust_remote_code=True,
        )
    except (TypeError, ValueError) as e:
        logger.warning(
            "[vlm] 4-bit load failed: %s; falling back to fp16. "
            "This may OOM on 12GB VRAM.",
            e,
        )
        model = AutoModelForImageTextToText.from_pretrained(
            hf_id,
            torch_dtype=torch.float16,
            device_map="auto",
            trust_remote_code=True,
        )

    model.eval()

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


def _build_inputs(processor, messages: list[dict]):
    text = processor.apply_chat_template(
        messages,
        tokenize=False,
        add_generation_prompt=True,
    )

    image_inputs, video_inputs = process_vision_info(messages)

    if not video_inputs:
        raise ValueError(
            "process_vision_info returned empty video_inputs. "
            "Check whether the video clip path exists and is readable."
        )

    inputs = processor(
        text=[text],
        images=image_inputs if image_inputs else None,
        videos=video_inputs,
        padding=True,
        return_tensors="pt",
    )

    return inputs


def _inputs_to_device(inputs, model):
    """
    Move tensor inputs to the same device as the model.

    With device_map='auto', model.device is usually available for single-GPU use.
    If not, fall back to cuda:0.
    """
    try:
        device = model.device
    except Exception:
        device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")

    return inputs.to(device)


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
                    "min_pixels": 16 * 16,
                    "max_pixels": max_pixels,
                    "fps": fps,
                },
                {"type": "text", "text": user_text},
            ],
        },
    ]

    inputs = _build_inputs(processor, messages)
    inputs = _inputs_to_device(inputs, model)

    tin = int(inputs["input_ids"].shape[1])

    # Determinism knobs, PyTorch equivalent of the old MLX seed path.
    torch.manual_seed(0)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(0)

    t0 = time.time()

    with torch.inference_mode():
        generated_ids = model.generate(
            **inputs,
            max_new_tokens=max_tokens,
            do_sample=False,
            temperature=None,
            top_p=None,
        )

    dt = time.time() - t0

    # Trim prompt tokens, matching the official Qwen3-VL Transformers pattern.
    generated_ids_trimmed = [
        out_ids[len(in_ids):]
        for in_ids, out_ids in zip(inputs["input_ids"], generated_ids)
    ]

    raw = processor.batch_decode(
        generated_ids_trimmed,
        skip_special_tokens=True,
        clean_up_tokenization_spaces=False,
    )[0].strip()

    parsed = parse_json(raw)
    return parsed, raw, dt, tin