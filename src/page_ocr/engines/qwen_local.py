"""page_ocr.engines.qwen_local — Qwen3.5-9B page OCR (local HF fallback).

Prefer Modal (``PAGE_OCR_BACKEND=modal`` + ``PAGE_OCR_ENGINE=qwen``) which runs
**llama.cpp Q8_0 on T4** by default. Local HF needs recent ``transformers`` and
enough VRAM for the full weights (not the GGUF path).
"""
from __future__ import annotations

import re
from typing import Any

from PIL import Image

_DEFAULT_MODEL = "Qwen/Qwen3.5-9B"
_DEFAULT_PROMPT = (
    "Convert this document page to Markdown. "
    "Preserve reading order, tables as Markdown tables, and formulas as LaTeX. "
    "Output only the Markdown — no preamble or commentary."
)


def recognition_predictor(*, model: str = _DEFAULT_MODEL) -> dict[str, Any]:
    """Load Qwen3.5 processor + model once per run (HF, not GGUF)."""
    import torch
    from transformers import AutoModelForImageTextToText, AutoProcessor

    dtype = torch.bfloat16 if torch.cuda.is_available() else torch.float32
    processor = AutoProcessor.from_pretrained(model, trust_remote_code=True)
    recognizer = AutoModelForImageTextToText.from_pretrained(
        model,
        torch_dtype=dtype,
        device_map="auto",
        trust_remote_code=True,
    )
    recognizer.eval()
    return {"model_id": model, "processor": processor, "model": recognizer}


def ocr_pil(
    picture: Image.Image,
    *,
    manager: dict[str, Any] | None = None,
    model: str = _DEFAULT_MODEL,
    prompt: str | None = None,
) -> dict[str, Any]:
    """Run Qwen3.5-9B on one RGB PIL image; return markdown / lines."""
    import torch

    if picture.mode != "RGB":
        picture = picture.convert("RGB")
    # Local HF path uses the Transformers checkpoint id, not the GGUF repo.
    hf_model = model
    if "GGUF" in model.upper() or model.startswith("prithivMLmods/"):
        hf_model = _DEFAULT_MODEL
    handle = manager or recognition_predictor(model=hf_model)
    processor = handle["processor"]
    recognizer = handle["model"]
    model_id = handle.get("model_id") or hf_model
    text_prompt = (prompt or _DEFAULT_PROMPT).strip()

    messages = [
        {
            "role": "user",
            "content": [
                {"type": "image", "image": picture},
                {"type": "text", "text": text_prompt},
            ],
        }
    ]
    try:
        inputs = processor.apply_chat_template(
            messages,
            tokenize=True,
            add_generation_prompt=True,
            return_dict=True,
            return_tensors="pt",
            enable_thinking=False,
        )
    except TypeError:
        inputs = processor.apply_chat_template(
            messages,
            tokenize=True,
            add_generation_prompt=True,
            return_dict=True,
            return_tensors="pt",
        )
    inputs = {
        key: value.to(recognizer.device) if hasattr(value, "to") else value
        for key, value in inputs.items()
    }
    with torch.inference_mode():
        generated = recognizer.generate(
            **inputs,
            max_new_tokens=8192,
            do_sample=False,
        )
    prompt_len = inputs["input_ids"].shape[-1]
    completion = generated[0][prompt_len:]
    markdown = _strip_thinking(
        processor.decode(completion, skip_special_tokens=True)
    )
    lines = [ln.rstrip() for ln in markdown.splitlines()]
    html = "<div>" + "<br/>".join(_escape_html(ln) for ln in lines) + "</div>"
    return {
        "model": model_id,
        "markdown": markdown,
        "lines": lines,
        "blocks": [{"html": html, "skipped": False}],
    }


def _strip_thinking(text: str) -> str:
    cleaned = re.sub(r"<think>.*?</think>", "", text, flags=re.DOTALL | re.IGNORECASE)
    return cleaned.strip()


def _escape_html(text: str) -> str:
    return (
        text.replace("&", "&amp;")
        .replace("<", "&lt;")
        .replace(">", "&gt;")
    )
