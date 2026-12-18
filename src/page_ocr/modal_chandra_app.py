"""page_ocr.modal_chandra_app — Modal-hosted Chandra OCR 2 (Datalab).

Separate ``modal.App`` from Surya (``modal_app.PageOcr``) and MinerU.

Deploy:
  PAGE_OCR_ENGINE=chandra modal deploy -m page_ocr.modal_chandra_app
  # or: page-ocr deploy --engine chandra

Uses HuggingFace local inference (``method=hf``) so the Modal worker does not
nest Docker for ``chandra_vllm``. Official HF path is **BF16 only** (~18+ GB
VRAM) — use **A10G** or larger. T4 OOMs on full book pages.

Note: do **not** use ``from __future__ import annotations`` here — Modal's
``modal.parameter()`` needs real runtime types.
"""
import io
import os
import time
from typing import Any

import modal


def _require_env(name: str) -> str:
    value = (os.environ.get(name) or "").strip()
    if not value:
        raise RuntimeError(f"{name} must be set before deploying Chandra Modal OCR")
    return value


_APP_NAME = _require_env("PAGE_OCR_CHANDRA_MODAL_APP")
_GPU = (os.environ.get("PAGE_OCR_CHANDRA_MODAL_GPU") or _require_env("PAGE_OCR_MODAL_GPU")).strip()
_MODEL = (os.environ.get("PAGE_OCR_CHANDRA_MODEL") or "datalab-to/chandra-ocr-2").strip()
_CACHE = "/cache"
_DEPLOY_REV = "chandra-ocr-2-hf-bf16-a10g-3"
# Tighter than Chandra's default (3072×2048) so vision tokens stay within A10G.
_MAX_IMAGE_SIZE = (2048, 1536)

if _GPU.lower() in {"none", "cpu", "off", "0"}:
    raise RuntimeError(
        "PAGE_OCR_CHANDRA_MODAL_GPU / PAGE_OCR_MODAL_GPU must be a Modal GPU id "
        "(A10G or larger; T4 OOMs)."
    )

_image = (
    modal.Image.from_registry(
        "nvidia/cuda:12.8.0-devel-ubuntu24.04",
        add_python="3.11",
    )
    .apt_install(
        "curl",
        "ca-certificates",
        "build-essential",
        "gcc",
        "g++",
        "libgomp1",
        "libgl1",
        "libglib2.0-0",
    )
    .pip_install(
        # chandra-ocr[hf] wants torch>=2.8 / transformers>=5.2
        "torch==2.8.0",
        "torchvision==0.23.0",
        index_url="https://download.pytorch.org/whl/cu128",
    )
    .pip_install(
        "chandra-ocr[hf]",
        "Pillow>=10.2,<11",
        "numpy",
        "huggingface_hub",
        "compressed-tensors",
    )
    .env(
        {
            "HF_HOME": _CACHE,
            "HUGGINGFACE_HUB_CACHE": f"{_CACHE}/huggingface",
            "HF_HUB_CACHE": f"{_CACHE}/huggingface/hub",
            "CC": "gcc",
            "CXX": "g++",
            "PAGE_OCR_DEPLOY_REV": _DEPLOY_REV,
            "PAGE_OCR_CHANDRA_MODAL_APP": _APP_NAME,
            "PAGE_OCR_CHANDRA_MODAL_GPU": _GPU,
            "PAGE_OCR_CHANDRA_MODEL": _MODEL,
            "PAGE_OCR_CHANDRA_METHOD": "hf",
            # Chandra settings (pydantic) — HF checkpoint + BF16 path
            "MODEL_CHECKPOINT": _MODEL,
            "TORCH_DEVICE": "cuda",
        }
    )
)

_volume = modal.Volume.from_name("page-ocr-chandra-cache", create_if_missing=True)

app = modal.App(_APP_NAME, image=_image)


@app.cls(
    gpu=_GPU,
    timeout=1800,
    scaledown_window=300,
    volumes={_CACHE: _volume},
)
class ChandraOcr:
    """Warm Chandra OCR 2 recognizer on Modal GPU (separate from Surya / MinerU)."""

    @modal.enter()
    def load(self) -> None:
        from chandra.model import InferenceManager
        from chandra.settings import settings

        self.model_id = (os.environ.get("PAGE_OCR_CHANDRA_MODEL") or _MODEL).strip()
        self.method = (os.environ.get("PAGE_OCR_CHANDRA_METHOD") or "hf").strip().lower()
        self.deploy_rev = os.environ.get("PAGE_OCR_DEPLOY_REV", _DEPLOY_REV)
        self.gpu = os.environ.get("PAGE_OCR_CHANDRA_MODAL_GPU", _GPU)
        self.quant = "bf16"
        # Ensure pydantic settings see the deployed checkpoint.
        settings.MODEL_CHECKPOINT = self.model_id
        settings.TORCH_DEVICE = "cuda"
        # Eager-load HF weights into the volume on first container start.
        self.manager = InferenceManager(method=self.method)

    @modal.method()
    def ocr_page(self, image_bytes: bytes) -> dict[str, Any]:
        """OCR a single page image; returns HTML blocks + Markdown for the client."""
        from chandra.model.schema import BatchInputItem
        from chandra.model.util import scale_to_fit
        from PIL import Image

        t0 = time.perf_counter()
        picture = Image.open(io.BytesIO(image_bytes))
        if picture.mode != "RGB":
            picture = picture.convert("RGB")
        picture = scale_to_fit(picture, max_size=_MAX_IMAGE_SIZE)
        result = self.manager.generate(
            [BatchInputItem(image=picture, prompt_type="ocr_layout")]
        )[0]
        markdown = getattr(result, "markdown", None) or ""
        html = getattr(result, "html", None) or ""
        elapsed_ms = int((time.perf_counter() - t0) * 1000)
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
            "engine": "chandra",
            "model": self.model_id,
            "method": self.method,
            "quant": self.quant,
            "deploy_rev": self.deploy_rev,
            "gpu": self.gpu,
            "elapsed_ms": elapsed_ms,
            "markdown": markdown,
            "html": html,
            "lines": lines,
            "blocks": blocks,
        }

    @modal.method()
    def health(self) -> dict[str, Any]:
        return {
            "engine": "chandra",
            "model": self.model_id,
            "method": self.method,
            "quant": self.quant,
            "deploy_rev": self.deploy_rev,
            "gpu": self.gpu,
            "status": "ok",
        }
