"""page_ocr.engines.mineru_local — MinerU pipeline engine (local).

Prefer Modal (``PAGE_OCR_BACKEND=modal`` + ``PAGE_OCR_ENGINE=mineru``) for batch
work; local is for smoke tests on a machine with ``mineru[pipeline]`` installed.
"""
from __future__ import annotations

import tempfile
from pathlib import Path
from typing import Any

from PIL import Image

from page_ocr.lang import resolve_mineru_lang


def recognition_predictor(*, lang: str = "ru") -> dict[str, str]:
    """Return a small handle; MinerU loads models on first ``ocr_pil`` call."""
    return {"lang": lang, "backend": "pipeline"}


def ocr_pil(
    picture: Image.Image,
    *,
    lang: str = "ru",
    predictor: dict[str, str] | None = None,
) -> dict[str, Any]:
    """Run MinerU ``pipeline`` on one RGB PIL image; return markdown + lines."""
    hint = (predictor or {}).get("lang") or lang or "ru"
    mineru_lang = resolve_mineru_lang(hint)
    if picture.mode != "RGB":
        picture = picture.convert("RGB")

    from mineru.cli.common import do_parse, read_fn
    from mineru.utils.enum_class import MakeMode

    parse_method = "ocr"
    with tempfile.TemporaryDirectory(prefix="page-ocr-mineru-local-") as tmp:
        tmp_path = Path(tmp)
        image_path = tmp_path / "page.png"
        picture.save(image_path, format="PNG")
        pdf_bytes = read_fn(image_path)
        out_dir = tmp_path / "out"
        # MinerU 3.4+ uses ``do_parse`` / ``doc_analyze_streaming`` (not ``doc_analyze``).
        do_parse(
            output_dir=str(out_dir),
            pdf_file_names=["page"],
            pdf_bytes_list=[pdf_bytes],
            p_lang_list=[mineru_lang],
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
        markdown = md_path.read_text(encoding="utf-8") if md_path.is_file() else ""
        lines = [ln.rstrip() for ln in markdown.splitlines()]
        return {
            "lang": hint,
            "mineru_lang": mineru_lang,
            "backend": "pipeline",
            "markdown": markdown,
            "lines": lines,
            "blocks": [
                {
                    "html": "<div>"
                    + "<br/>".join(
                        ln.replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;")
                        for ln in lines
                    )
                    + "</div>",
                    "skipped": False,
                }
            ],
        }
