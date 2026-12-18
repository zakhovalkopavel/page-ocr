"""page_ocr.modal_mineru_app — Modal-hosted MinerU pipeline OCR (Russian / Cyrillic).

Separate ``modal.App`` from Surya (``modal_app.PageOcr``) and Chandra.

Deploy:
  PAGE_OCR_ENGINE=mineru modal deploy -m page_ocr.modal_mineru_app
  # or: page-ocr deploy --engine mineru

Configured for ``backend=\"pipeline\"`` with DocLayout-YOLO + UniMERNet + PP-OCR.
Default language hint is ``ru`` (resolved to MinerU ``east_slavic``).

Note: do **not** use ``from __future__ import annotations`` here — Modal's
``modal.parameter()`` needs real runtime types.
"""
import io
import os
import tempfile
import time
from pathlib import Path
from typing import Any

import modal

# Keep lang mapping inline so the Modal worker does not depend on importing
# the rest of ``page_ocr`` at runtime (same pattern as ``modal_app`` / Surya).
_MINERU_LANG_ALIASES = {
    "ru": "east_slavic",
    "russian": "east_slavic",
    "uk": "east_slavic",
    "ukrainian": "east_slavic",
    "be": "east_slavic",
    "belarusian": "east_slavic",
    "east_slavic": "east_slavic",
    "cyrillic": "cyrillic",
    "en": "ch",
    "english": "ch",
    "ch": "ch",
    "chinese": "ch",
}


def _resolve_mineru_lang(lang: str) -> str:
    key = (lang or "").strip().lower().replace("-", "_")
    if not key:
        return "east_slavic"
    return _MINERU_LANG_ALIASES.get(key, key)


def _require_env(name: str) -> str:
    value = (os.environ.get(name) or "").strip()
    if not value:
        raise RuntimeError(f"{name} must be set before deploying MinerU Modal OCR")
    return value


_APP_NAME = _require_env("PAGE_OCR_MINERU_MODAL_APP")
_GPU = (os.environ.get("PAGE_OCR_MINERU_MODAL_GPU") or _require_env("PAGE_OCR_MODAL_GPU")).strip()
_LANG = (os.environ.get("PAGE_OCR_LANG") or "ru").strip()
_CACHE = "/cache"
_DEPLOY_REV = "mineru-pipeline-east-slavic-3"

if _GPU.lower() in {"none", "cpu", "off", "0"}:
    raise RuntimeError(
        "PAGE_OCR_MINERU_MODAL_GPU / PAGE_OCR_MODAL_GPU must be a Modal GPU id (e.g. T4)."
    )

# Pin MinerU 3.x so ``backend=pipeline`` (DocLayout-YOLO + UniMERNet + PP-OCR) stays available.
# MinerU 4.x restructured extras away from the classic pipeline API.
_image = (
    modal.Image.from_registry(
        "nvidia/cuda:12.8.0-runtime-ubuntu24.04",
        add_python="3.11",
    )
    .apt_install(
        "curl",
        "ca-certificates",
        "libgomp1",
        "libgl1",
        "libglib2.0-0",
        "libxcb1",
        "libsm6",
        "libxext6",
        "libxrender1",
    )
    .pip_install(
        "torch==2.6.0",
        "torchvision==0.21.0",
        index_url="https://download.pytorch.org/whl/cu124",
    )
    .pip_install(
        # mineru[pipeline] requires Pillow>=11 (do not pin <11 like Surya).
        # ``six`` is imported by MinerU's pytorchocr ops but not declared as a dep.
        'mineru[pipeline]>=2.5,<4',
        "Pillow>=11",
        "six",
        "numpy",
        "huggingface_hub",
    )
    .env(
        {
            "HF_HOME": _CACHE,
            "HUGGINGFACE_HUB_CACHE": f"{_CACHE}/huggingface",
            "HF_HUB_CACHE": f"{_CACHE}/huggingface/hub",
            "MINERU_MODEL_SOURCE": "huggingface",
            "PAGE_OCR_DEPLOY_REV": _DEPLOY_REV,
            "PAGE_OCR_MINERU_MODAL_APP": _APP_NAME,
            "PAGE_OCR_MINERU_MODAL_GPU": _GPU,
            "PAGE_OCR_LANG": _LANG,
        }
    )
)

_volume = modal.Volume.from_name("page-ocr-mineru-cache", create_if_missing=True)

app = modal.App(_APP_NAME, image=_image)


@app.cls(
    gpu=_GPU,
    timeout=1800,
    scaledown_window=300,
    volumes={_CACHE: _volume},
)
class MinerUOcr:
    """Warm MinerU ``pipeline`` recognizer on Modal GPU (separate from Surya)."""

    lang: str = modal.parameter(default=_LANG)

    @modal.enter()
    def load(self) -> None:
        # Import once so pipeline model weights land in the volume on first warm.
        # MinerU 3.4+ replaced ``doc_analyze`` with ``doc_analyze_streaming``.
        from mineru.backend.pipeline.pipeline_analyze import (  # noqa: F401
            doc_analyze_streaming as pipeline_doc_analyze_streaming,
        )
        from mineru.cli.common import do_parse  # noqa: F401

        self.lang_hint = (self.lang or _LANG).strip() or "ru"
        self.mineru_lang = _resolve_mineru_lang(self.lang_hint)
        self.deploy_rev = os.environ.get("PAGE_OCR_DEPLOY_REV", _DEPLOY_REV)
        self.gpu = os.environ.get("PAGE_OCR_MINERU_MODAL_GPU", _GPU)
        self.backend = "pipeline"

    @modal.method()
    def ocr_page(self, image_bytes: bytes) -> dict[str, Any]:
        """Parse one page image → Markdown (tables + LaTeX formulas preserved)."""
        t0 = time.perf_counter()
        markdown = _parse_page_image(
            image_bytes,
            lang=self.mineru_lang,
            parse_method="ocr",
        )
        elapsed_ms = int((time.perf_counter() - t0) * 1000)
        lines = [ln.rstrip() for ln in markdown.splitlines()]
        # One HTML block so the shared client can still flatten via lines_from_prediction
        # when callers ignore the ``markdown`` / ``lines`` fields.
        html = "<div>" + "<br/>".join(_escape_html(ln) for ln in lines) + "</div>"
        return {
            "engine": "mineru",
            "backend": self.backend,
            "lang": self.lang_hint,
            "mineru_lang": self.mineru_lang,
            "deploy_rev": self.deploy_rev,
            "gpu": self.gpu,
            "elapsed_ms": elapsed_ms,
            "markdown": markdown,
            "lines": lines,
            "blocks": [{"html": html, "skipped": False}],
        }

    @modal.method()
    def health(self) -> dict[str, Any]:
        return {
            "engine": "mineru",
            "backend": self.backend,
            "lang": self.lang_hint,
            "mineru_lang": self.mineru_lang,
            "deploy_rev": self.deploy_rev,
            "gpu": self.gpu,
            "status": "ok",
        }


def _escape_html(text: str) -> str:
    return (
        text.replace("&", "&amp;")
        .replace("<", "&lt;")
        .replace(">", "&gt;")
    )


def _parse_page_image(image_bytes: bytes, *, lang: str, parse_method: str) -> str:
    """Run MinerU pipeline on a single raster page; return Markdown text."""
    from mineru.cli.common import do_parse, read_fn
    from mineru.utils.enum_class import MakeMode
    from PIL import Image

    with tempfile.TemporaryDirectory(prefix="page-ocr-mineru-") as tmp:
        tmp_path = Path(tmp)
        image_path = tmp_path / "page.png"
        picture = Image.open(io.BytesIO(image_bytes))
        if picture.mode != "RGB":
            picture = picture.convert("RGB")
        picture.save(image_path, format="PNG")

        # read_fn accepts images and returns bytes the pipeline can analyze.
        # MinerU 3.4+ exposes ``do_parse`` / ``doc_analyze_streaming`` (not ``doc_analyze``).
        pdf_bytes = read_fn(image_path)
        out_dir = tmp_path / "out"
        do_parse(
            output_dir=str(out_dir),
            pdf_file_names=["page"],
            pdf_bytes_list=[pdf_bytes],
            p_lang_list=[lang],
            backend="pipeline",
            parse_method=parse_method,
            formula_enable=True,
            table_enable=True,
            f_draw_layout_bbox=False,
            f_draw_span_bbox=False,
            f_dump_md=True,
            f_dump_middle_json=False,
            f_dump_model_output=False,
            f_dump_orig_pdf=False,
            f_dump_content_list=False,
            f_make_md_mode=MakeMode.MM_MD,
        )
        md_path = out_dir / "page" / parse_method / "page.md"
        if not md_path.is_file():
            return ""
        return md_path.read_text(encoding="utf-8")
