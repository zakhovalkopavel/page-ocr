"""page_ocr.backend — Dispatch full-page OCR to local engine or Modal cloud."""
from __future__ import annotations

import io
import json
import time
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import numpy as np
from PIL import Image

from page_ocr.config import OcrConfig, load_ocr_config, modal_tokens_present
from page_ocr.lines import lines_from_prediction


def ocr_page_image(
    image: np.ndarray,
    *,
    config: OcrConfig | None = None,
    predictor: object | None = None,
    raw_dump_path: Path | str | None = None,
    modal_dump_path: Path | str | None = None,
    dpi: int | None = None,
) -> list[str]:
    """OCR one page image with the configured backend; return reading-order lines.

    When ``raw_dump_path`` is set, write the backend payload as JSON (same shape
    for local and Modal: ``blocks`` with ``html`` / ``skipped``, plus provenance).
    ``modal_dump_path`` is accepted as an alias of ``raw_dump_path``.
    ``dpi`` is recorded in the raw dump when provided (render resolution).
    """
    dump = raw_dump_path if raw_dump_path is not None else modal_dump_path
    cfg = config or load_ocr_config()
    if cfg.backend == "modal":
        return _ocr_page_modal(image, cfg, raw_dump_path=dump, dpi=dpi)
    return _ocr_page_local(
        image, cfg, predictor=predictor, raw_dump_path=dump, dpi=dpi,
    )


def prepare_local_predictor(config: OcrConfig | None = None) -> object:
    """Boot local recognizer. Used once per parse run when backend=local."""
    cfg = config or load_ocr_config()
    if cfg.backend != "local":
        raise ValueError("prepare_local_predictor only applies when PAGE_OCR_BACKEND=local")
    if cfg.engine == "surya":
        from page_ocr.engines.surya_local import (
            apply_surya_quant,
            ensure_llama_env,
            recognition_predictor,
        )

        _apply_local_model_env(cfg)
        apply_surya_quant(cfg.quant)
        ensure_llama_env()
        return recognition_predictor()
    if cfg.engine == "chandra":
        from page_ocr.engines.chandra_local import recognition_predictor

        return recognition_predictor(model=cfg.model)
    if cfg.engine == "qwen":
        from page_ocr.engines.qwen_local import recognition_predictor

        return recognition_predictor(model=cfg.model)
    if cfg.engine == "mineru":
        from page_ocr.engines.mineru_local import recognition_predictor

        return recognition_predictor(lang=cfg.lang)
    raise ValueError(f"unsupported PAGE_OCR_ENGINE={cfg.engine!r}")


def _apply_local_model_env(cfg: OcrConfig) -> None:
    import os

    os.environ["PAGE_OCR_MODEL"] = cfg.model
    if cfg.model.rstrip("/") in {
        "datalab-to/surya-ocr-2.5-gguf",
        "datalab-to/surya-ocr-2.5",
    }:
        return
    os.environ["SURYA_HF_REPO"] = cfg.model


def _ocr_page_local(
    image: np.ndarray,
    cfg: OcrConfig,
    *,
    predictor: object | None,
    raw_dump_path: Path | str | None = None,
    dpi: int | None = None,
) -> list[str]:
    if cfg.engine == "surya":
        return _ocr_page_local_surya(
            image, cfg, predictor=predictor, raw_dump_path=raw_dump_path, dpi=dpi,
        )
    if cfg.engine == "chandra":
        return _ocr_page_local_chandra(
            image, cfg, predictor=predictor, raw_dump_path=raw_dump_path, dpi=dpi,
        )
    if cfg.engine == "qwen":
        return _ocr_page_local_qwen(
            image, cfg, predictor=predictor, raw_dump_path=raw_dump_path, dpi=dpi,
        )
    if cfg.engine == "mineru":
        return _ocr_page_local_mineru(
            image, cfg, predictor=predictor, raw_dump_path=raw_dump_path, dpi=dpi,
        )
    raise ValueError(f"unsupported PAGE_OCR_ENGINE={cfg.engine!r}")


def _ocr_page_local_surya(
    image: np.ndarray,
    cfg: OcrConfig,
    *,
    predictor: object | None,
    raw_dump_path: Path | str | None,
    dpi: int | None,
) -> list[str]:
    from page_ocr.engines.surya_local import ensure_llama_env, recognition_predictor

    _apply_local_model_env(cfg)
    ensure_llama_env()
    picture = _as_rgb_pil(image)
    recognizer = predictor or recognition_predictor()
    t0 = time.perf_counter()
    prediction = recognizer([picture], full_page=True)[0]
    elapsed_ms = int((time.perf_counter() - t0) * 1000)
    if raw_dump_path is not None:
        payload: dict[str, Any] = {
            "backend": "local",
            "engine": cfg.engine,
            "model": cfg.model,
            "quant": cfg.quant,
            "elapsed_ms": elapsed_ms,
            "elapsed_s": round(elapsed_ms / 1000.0, 3),
            "blocks": _blocks_payload(prediction),
        }
        if dpi is not None:
            payload["dpi"] = int(dpi)
        _write_raw_dump(raw_dump_path, payload)
    return lines_from_prediction(prediction)


def _ocr_page_local_chandra(
    image: np.ndarray,
    cfg: OcrConfig,
    *,
    predictor: object | None,
    raw_dump_path: Path | str | None,
    dpi: int | None,
) -> list[str]:
    from page_ocr.engines.chandra_local import ocr_pil, recognition_predictor

    picture = _as_rgb_pil(image)
    recognizer = predictor or recognition_predictor(model=cfg.model)
    t0 = time.perf_counter()
    result = ocr_pil(picture, manager=recognizer)
    elapsed_ms = int((time.perf_counter() - t0) * 1000)
    lines = list(result.get("lines") or [])
    if raw_dump_path is not None:
        payload = {
            "backend": "local",
            "engine": "chandra",
            "model": cfg.model,
            "elapsed_ms": elapsed_ms,
            "elapsed_s": round(elapsed_ms / 1000.0, 3),
            **result,
        }
        if dpi is not None:
            payload["dpi"] = int(dpi)
        _write_raw_dump(raw_dump_path, payload)
    return lines or _lines_from_modal_result(result)


def _ocr_page_local_qwen(
    image: np.ndarray,
    cfg: OcrConfig,
    *,
    predictor: object | None,
    raw_dump_path: Path | str | None,
    dpi: int | None,
) -> list[str]:
    from page_ocr.engines.qwen_local import ocr_pil, recognition_predictor

    picture = _as_rgb_pil(image)
    recognizer = predictor or recognition_predictor(model=cfg.model)
    t0 = time.perf_counter()
    result = ocr_pil(picture, manager=recognizer, model=cfg.model)
    elapsed_ms = int((time.perf_counter() - t0) * 1000)
    lines = list(result.get("lines") or [])
    if raw_dump_path is not None:
        payload = {
            "backend": "local",
            "engine": "qwen",
            "model": cfg.model,
            "elapsed_ms": elapsed_ms,
            "elapsed_s": round(elapsed_ms / 1000.0, 3),
            **result,
        }
        if dpi is not None:
            payload["dpi"] = int(dpi)
        _write_raw_dump(raw_dump_path, payload)
    return lines or _lines_from_modal_result(result)


def _ocr_page_local_mineru(
    image: np.ndarray,
    cfg: OcrConfig,
    *,
    predictor: object | None,
    raw_dump_path: Path | str | None,
    dpi: int | None,
) -> list[str]:
    from page_ocr.engines.mineru_local import ocr_pil, recognition_predictor

    picture = _as_rgb_pil(image)
    recognizer = predictor or recognition_predictor(lang=cfg.lang)
    t0 = time.perf_counter()
    result = ocr_pil(picture, lang=cfg.lang, predictor=recognizer)
    elapsed_ms = int((time.perf_counter() - t0) * 1000)
    lines = list(result.get("lines") or [])
    if raw_dump_path is not None:
        payload = {
            "backend": "local",
            "engine": "mineru",
            "lang": cfg.lang,
            "elapsed_ms": elapsed_ms,
            "elapsed_s": round(elapsed_ms / 1000.0, 3),
            **result,
        }
        if dpi is not None:
            payload["dpi"] = int(dpi)
        _write_raw_dump(raw_dump_path, payload)
    return lines or _lines_from_modal_result(result)


def _ocr_page_modal(
    image: np.ndarray,
    cfg: OcrConfig,
    *,
    raw_dump_path: Path | str | None = None,
    dpi: int | None = None,
) -> list[str]:
    if not modal_tokens_present():
        raise RuntimeError(
            "PAGE_OCR_BACKEND=modal requires MODAL_TOKEN_ID and MODAL_TOKEN_SECRET "
            "in the environment (never commit them)."
        )
    try:
        import modal
    except ImportError as exc:
        raise RuntimeError(
            'modal package is not installed; pip install "modal>=1.6,<2"'
        ) from exc
    except RuntimeError as exc:
        if "3.14" in str(exc):
            raise RuntimeError(
                'modal 0.x does not support Python 3.14; install "modal>=1.6,<2"'
            ) from exc
        raise

    png = _image_to_png_bytes(image)
    Cls = modal.Cls.from_name(cfg.modal_app, cfg.modal_class)
    worker = _modal_worker(Cls, cfg)
    t0 = time.perf_counter()
    result: dict[str, Any] = worker.ocr_page.remote(png)
    client_elapsed_ms = int((time.perf_counter() - t0) * 1000)
    if raw_dump_path is not None:
        payload = dict(result)
        payload.setdefault("backend", "modal")
        payload.setdefault("engine", cfg.engine)
        payload.setdefault("model", cfg.model)
        if cfg.engine in {"surya", "qwen"}:
            payload.setdefault("quant", cfg.quant)
        if cfg.lang:
            payload.setdefault("lang", cfg.lang)
        if dpi is not None:
            payload["dpi"] = int(dpi)
        if payload.get("elapsed_ms") is not None:
            payload["elapsed_s"] = round(float(payload["elapsed_ms"]) / 1000.0, 3)
        payload["client_elapsed_ms"] = client_elapsed_ms
        payload["client_elapsed_s"] = round(client_elapsed_ms / 1000.0, 3)
        _write_raw_dump(raw_dump_path, payload)
    elapsed = result.get("elapsed_ms")
    if elapsed is not None:
        print(
            f"[page-ocr] modal OCR {elapsed}ms "
            f"(engine={cfg.engine} app={cfg.modal_app} "
            f"gpu={result.get('gpu')} rev={result.get('deploy_rev')})",
            flush=True,
        )
    return _lines_from_modal_result(result)


def _modal_worker(Cls: Any, cfg: OcrConfig) -> Any:
    """Instantiate the Modal class with engine-specific parameters."""
    if cfg.engine == "surya":
        # Dual-quant deploy: PageOcr(quant=…) selects which warm GGUF worker to hit.
        return Cls(quant=cfg.quant)
    if cfg.engine == "qwen":
        # Dual-quant deploy: QwenOcr(quant=q8|bf16); default q8 → Q8_0 on T4.
        return Cls(quant=cfg.quant or "q8")
    if cfg.engine == "mineru":
        return Cls(lang=cfg.lang or "ru")
    return Cls()


def _lines_from_modal_result(result: dict[str, Any]) -> list[str]:
    """Prefer explicit lines / markdown; fall back to Surya-style HTML blocks."""
    lines = result.get("lines")
    if isinstance(lines, list) and lines:
        return [str(ln) for ln in lines]
    markdown = result.get("markdown")
    if isinstance(markdown, str) and markdown.strip():
        return [ln.rstrip() for ln in markdown.splitlines()]
    html = result.get("html")
    if isinstance(html, str) and html.strip():
        return lines_from_prediction(
            SimpleNamespace(blocks=[SimpleNamespace(html=html, skipped=False)])
        )
    blocks = [
        SimpleNamespace(html=b.get("html"), skipped=bool(b.get("skipped")))
        for b in (result.get("blocks") or [])
    ]
    return lines_from_prediction(SimpleNamespace(blocks=blocks))


def _blocks_payload(prediction: object) -> list[dict[str, Any]]:
    out: list[dict[str, Any]] = []
    for block in getattr(prediction, "blocks", []) or []:
        out.append(
            {
                "html": getattr(block, "html", None),
                "skipped": bool(getattr(block, "skipped", False)),
            }
        )
    return out


def _write_raw_dump(path: Path | str, payload: dict[str, Any]) -> None:
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(
        json.dumps(payload, ensure_ascii=False, indent=1) + "\n",
        encoding="utf-8",
    )


def _as_rgb_pil(image: np.ndarray) -> Image.Image:
    picture = Image.fromarray(
        image if image.ndim == 2 else np.asarray(Image.fromarray(image).convert("RGB"))
    )
    if picture.mode != "RGB":
        picture = picture.convert("RGB")
    return picture


def _image_to_png_bytes(image: np.ndarray) -> bytes:
    picture = _as_rgb_pil(image)
    buf = io.BytesIO()
    picture.save(buf, format="PNG")
    return buf.getvalue()
