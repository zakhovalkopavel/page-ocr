"""page_ocr — generic page image OCR (local container or cloud).

Engines (``PAGE_OCR_ENGINE``): ``surya`` (default), ``mineru`` (Russian pipeline),
``chandra`` (Chandra OCR 2), ``qwen`` (Qwen3.5-9B). Each Modal engine is a
**separate** ``modal.App``.
"""
from page_ocr.config import OcrConfig, load_ocr_config, modal_tokens_present
from page_ocr.backend import ocr_page_image, prepare_local_predictor
from page_ocr.lines import lines_from_prediction, table_html_to_lines
from page_ocr.page_dump import dump_pages, dump_pdftotext, ensure_renderable
from page_ocr.render import render_page

__all__ = [
    "OcrConfig",
    "load_ocr_config",
    "modal_tokens_present",
    "ocr_page_image",
    "prepare_local_predictor",
    "lines_from_prediction",
    "table_html_to_lines",
    "render_page",
    "dump_pages",
    "dump_pdftotext",
    "ensure_renderable",
]
