"""page_ocr.engines.chandra_local — Chandra OCR 2 engine (local HF).

Prefer Modal (``PAGE_OCR_BACKEND=modal`` + ``PAGE_OCR_ENGINE=chandra``) for batch
work; local needs ``chandra-ocr[hf]`` and a GPU (or slow CPU/MPS).
"""
from __future__ import annotations

from typing import Any

from PIL import Image

_DEFAULT_MODEL = "datalab-to/chandra-ocr-2"


def recognition_predictor(*, model: str = _DEFAULT_MODEL) -> object:
    """Boot Chandra ``InferenceManager`` (HF method)."""
    from chandra.model import InferenceManager

    # model id is fixed by the installed weights / HF cache for method=hf
    _ = model
    return InferenceManager(method="hf")


def ocr_pil(
    picture: Image.Image,
    *,
    manager: object | None = None,
    model: str = _DEFAULT_MODEL,
) -> dict[str, Any]:
    """Run Chandra OCR 2 on one RGB PIL image; return markdown / html / lines."""
    from chandra.model.schema import BatchInputItem

    if picture.mode != "RGB":
        picture = picture.convert("RGB")
    recognizer = manager or recognition_predictor(model=model)
    result = recognizer.generate(
        [BatchInputItem(image=picture, prompt_type="ocr_layout")]
    )[0]
    markdown = getattr(result, "markdown", None) or ""
    html = getattr(result, "html", None) or ""
    lines = [ln.rstrip() for ln in str(markdown).splitlines()]
    blocks: list[dict[str, Any]] = []
    if html:
        blocks.append({"html": html, "skipped": False})
    elif lines:
        joined = "<br/>".join(
            ln.replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;")
            for ln in lines
        )
        blocks.append({"html": f"<div>{joined}</div>", "skipped": False})
    return {
        "model": model,
        "method": "hf",
        "markdown": markdown,
        "html": html,
        "lines": lines,
        "blocks": blocks,
    }
