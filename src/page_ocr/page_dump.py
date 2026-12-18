"""Batch page OCR → ``report_dir/ocr/page-NNNN.{txt,ocr.json,pdftotext.txt}``.

Shared by host domain scripts (NSRDS, staging, heat-treatment, …).
"""

from __future__ import annotations

import json
import shutil
import subprocess
import tempfile
from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np

from page_ocr.backend import ocr_page_image, prepare_local_predictor
from page_ocr.config import load_ocr_config
from page_ocr.render import render_page

_IMAGE_SUFFIXES = {".png", ".jpg", ".jpeg", ".tif", ".tiff", ".webp", ".bmp", ".gif"}
_RENDERABLE_SUFFIXES = {".pdf", ".djvu"} | _IMAGE_SUFFIXES


def dump_pdftotext(
    pdf: Path,
    page: int,
    out_path: Path,
    *,
    best_effort: bool = False,
) -> None:
    """Write Poppler text for one PDF page (debug only; not dataset authority)."""
    try:
        result = subprocess.run(
            [
                "pdftotext",
                "-layout",
                "-f",
                str(page),
                "-l",
                str(page),
                str(pdf),
                "-",
            ],
            check=True,
            capture_output=True,
            text=True,
        )
        out_path.write_text(result.stdout, encoding="utf-8")
    except (subprocess.CalledProcessError, FileNotFoundError) as exc:
        if not best_effort:
            raise
        out_path.write_text(f"[pdftotext unavailable: {exc}]\n", encoding="utf-8")


def ensure_renderable(source: Path) -> tuple[Path, Path | None]:
    """Return a path ``render_page`` accepts; temp ``.pdf`` copy if extensionless."""
    suffix = source.suffix.lower()
    if suffix in _RENDERABLE_SUFFIXES:
        return source, None
    tmp_dir = Path(tempfile.mkdtemp(prefix="page-ocr-"))
    tmp = tmp_dir / f"{source.name}.pdf"
    shutil.copy2(source, tmp)
    return tmp, tmp_dir


def dump_pages(
    *,
    source: Path,
    report_dir: Path,
    pages: Sequence[int],
    dpi: int = 300,
    force: bool = False,
    quant: str | None = None,
    images: Sequence[Path] | None = None,
    summary_extra: Mapping[str, Any] | None = None,
    write_pdftotext: bool = True,
    pdftotext_best_effort: bool = False,
) -> dict[str, Any]:
    """OCR ``pages`` of ``source`` (or ordered ``images``) into ``report_dir/ocr/``.

    Writes ``page-NNNN.txt``, ``page-NNNN.ocr.json``, optional ``.pdftotext.txt``,
    and ``summary.json``. Existing ``page-NNNN.txt`` dumps are skipped unless
    ``force`` is true.

    Returns the summary dict (also written to disk).
    """
    page_list = sorted({int(p) for p in pages})
    if not page_list:
        raise ValueError("pages must be a non-empty sequence of 1-based page numbers")

    image_list = list(images) if images else []
    if image_list:
        for img in image_list:
            if not img.is_file():
                raise FileNotFoundError(f"image not found: {img}")
        if max(page_list) > len(image_list):
            raise ValueError(
                f"page {max(page_list)} exceeds image count {len(image_list)}"
            )
    elif not source.is_file():
        raise FileNotFoundError(f"source not found: {source}")

    ocr_dir = report_dir / "ocr"
    ocr_dir.mkdir(parents=True, exist_ok=True)

    cfg = load_ocr_config(quant_override=quant)
    predictor = None
    cfg_label = (
        cfg.summary()
        if hasattr(cfg, "summary")
        else f"backend={cfg.backend} engine={cfg.engine}"
    )
    if cfg.backend == "local":
        print(f"preparing local predictor ({cfg_label})", flush=True)
        predictor = prepare_local_predictor(cfg)
    else:
        print(f"using {cfg_label}", flush=True)

    cleanup: Path | None = None
    render_source = source
    if not image_list:
        render_source, cleanup = ensure_renderable(source)

    results: list[dict[str, Any]] = []
    try:
        for page in page_list:
            text_path = ocr_dir / f"page-{page:04d}.txt"
            raw_path = ocr_dir / f"page-{page:04d}.ocr.json"
            layer_path = ocr_dir / f"page-{page:04d}.pdftotext.txt"

            if text_path.is_file() and not force:
                print(f"skip page {page} (exists; use --force)", flush=True)
                entry: dict[str, Any] = {
                    "pdfPage": page,
                    "skipped": True,
                    "text": str(text_path),
                    "raw": str(raw_path),
                }
                if write_pdftotext:
                    entry["pdftotext"] = str(layer_path)
                results.append(entry)
                continue

            print(f"OCR page {page}…", flush=True)
            if image_list:
                image = np.array(
                    render_page(
                        image_list[page - 1],
                        1,
                        dpi=dpi,
                        cache_dir=ocr_dir / "cache",
                    )
                )
                layer_source: Path | None = None
            else:
                image = np.array(
                    render_page(
                        render_source,
                        page,
                        dpi=dpi,
                        cache_dir=ocr_dir / "cache",
                    )
                )
                layer_source = render_source

            lines = ocr_page_image(
                image,
                config=cfg,
                predictor=predictor,
                raw_dump_path=raw_path,
                dpi=dpi,
            )
            text_path.write_text("\n".join(lines) + "\n", encoding="utf-8")

            entry = {
                "pdfPage": page,
                "skipped": False,
                "lines": len(lines),
                "text": str(text_path),
                "raw": str(raw_path),
            }
            if (
                write_pdftotext
                and layer_source is not None
                and layer_source.suffix.lower() == ".pdf"
            ):
                dump_pdftotext(
                    layer_source,
                    page,
                    layer_path,
                    best_effort=pdftotext_best_effort,
                )
                entry["pdftotext"] = str(layer_path)
            results.append(entry)
    finally:
        if cleanup is not None:
            shutil.rmtree(cleanup, ignore_errors=True)

    summary: dict[str, Any] = {
        "backend": cfg.backend,
        "engine": cfg.engine,
        "dpi": dpi,
        "source": str(source),
        "pages": results,
    }
    model = getattr(cfg, "model", None)
    if model:
        summary["model"] = model
    if cfg.engine in {"surya", "qwen"}:
        summary["quant"] = getattr(cfg, "quant", None)
    lang = getattr(cfg, "lang", None)
    if lang:
        summary["lang"] = lang
    if summary_extra:
        summary = {**summary_extra, **summary}

    summary_path = ocr_dir / "summary.json"
    summary_path.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print(
        json.dumps(
            {
                "ocrPages": len(results),
                "ran": sum(1 for r in results if not r.get("skipped")),
                "skipped": sum(1 for r in results if r.get("skipped")),
                "summary": str(summary_path),
            },
            indent=2,
        )
    )
    return summary
