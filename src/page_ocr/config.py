"""page_ocr.config — Backend / model settings from the environment.

Env: ``PAGE_OCR_*`` / ``PAGE_OCR_MODAL_*`` / ``MODAL_TOKEN_*`` only.
"""
from __future__ import annotations

import os
from dataclasses import dataclass

SUPPORTED_ENGINES = frozenset({"surya", "mineru", "chandra", "qwen"})
SURYA_QUANTS = frozenset({"bf16", "q8"})
QWEN_QUANTS = frozenset({"bf16", "q8"})  # q8 → GGUF Q8_0 (default T4)


@dataclass(frozen=True)
class OcrConfig:
    """Resolved OCR settings for one run."""

    backend: str  # local | modal
    engine: str  # surya | mineru | chandra | qwen
    model: str
    quant: str  # bf16 | q8 for surya / qwen; unused otherwise
    lang: str  # hint for MinerU (ru → east_slavic); unused by Surya
    modal_app: str
    modal_class: str
    modal_gpu: str

    def summary(self) -> str:
        parts = [
            f"backend={self.backend}",
            f"engine={self.engine}",
            f"model={self.model}",
        ]
        if self.engine in {"surya", "qwen", "chandra"} and self.quant:
            parts.append(f"quant={self.quant}")
        if self.engine == "mineru" and self.lang:
            parts.append(f"lang={self.lang}")
        if self.backend == "modal":
            parts.append(f"modal_app={self.modal_app}")
            parts.append(f"modal_class={self.modal_class}")
            parts.append(f"modal_gpu={self.modal_gpu}")
        return " ".join(parts)


def _env(name: str) -> str:
    value = (os.environ.get(name) or "").strip()
    if not value:
        raise ValueError(
            f"{name} must be set in the environment (see page-ocr README / .env.example)"
        )
    return value


def _env_optional(name: str, default: str = "") -> str:
    return (os.environ.get(name) or default).strip()


def load_ocr_config(*, quant_override: str | None = None) -> OcrConfig:
    """Load OCR config; ``quant_override`` wins over env quant (Surya / Qwen)."""
    backend = _env("PAGE_OCR_BACKEND").lower()
    if backend not in {"local", "modal"}:
        raise ValueError(f"PAGE_OCR_BACKEND must be 'local' or 'modal', got {backend!r}")
    engine = (_env_optional("PAGE_OCR_ENGINE", "surya")).lower()
    if engine not in SUPPORTED_ENGINES:
        raise ValueError(
            f"PAGE_OCR_ENGINE must be one of {sorted(SUPPORTED_ENGINES)}, got {engine!r}"
        )

    lang = _env_optional("PAGE_OCR_LANG", "ru" if engine == "mineru" else "")
    model, quant = _resolve_model_and_quant(engine, quant_override)
    modal_app = modal_class = modal_gpu = ""
    if backend == "modal":
        modal_app, modal_class, modal_gpu = _resolve_modal_target(engine)

    return OcrConfig(
        backend=backend,
        engine=engine,
        model=model,
        quant=quant,
        lang=lang,
        modal_app=modal_app,
        modal_class=modal_class,
        modal_gpu=modal_gpu,
    )


def _resolve_model_and_quant(
    engine: str,
    quant_override: str | None,
) -> tuple[str, str]:
    if engine == "surya":
        model = _env("PAGE_OCR_MODEL")
        quant = (quant_override or _env("PAGE_OCR_QUANT")).strip().lower()
        if quant not in SURYA_QUANTS:
            raise ValueError(f"PAGE_OCR_QUANT must be 'bf16' or 'q8', got {quant!r}")
        return model, quant
    if engine == "chandra":
        # Official HF path is BF16 only (no PAGE_OCR_CHANDRA_QUANT switch).
        model = _env_optional("PAGE_OCR_CHANDRA_MODEL", "datalab-to/chandra-ocr-2")
        return model, "bf16"
    if engine == "qwen":
        model = _env_optional(
            "PAGE_OCR_QWEN_MODEL",
            "prithivMLmods/Qwen3.5-9B-f32-GGUF",
        )
        quant = (
            quant_override
            or _env_optional("PAGE_OCR_QWEN_QUANT", "q8")
        ).strip().lower()
        if quant not in QWEN_QUANTS:
            raise ValueError(
                f"PAGE_OCR_QWEN_QUANT must be 'bf16' or 'q8' (Q8_0), got {quant!r}"
            )
        return model, quant
    # mineru — model weights are managed by MinerU itself
    return _env_optional("PAGE_OCR_MODEL", "mineru-pipeline"), ""


def _resolve_modal_target(engine: str) -> tuple[str, str, str]:
    """Pick the Modal app/class/GPU for the selected engine (separate containers)."""
    if engine == "surya":
        return (
            _env("PAGE_OCR_MODAL_APP"),
            _env("PAGE_OCR_MODAL_CLASS"),
            _env("PAGE_OCR_MODAL_GPU"),
        )
    if engine == "mineru":
        return (
            _env("PAGE_OCR_MINERU_MODAL_APP"),
            _env_optional("PAGE_OCR_MINERU_MODAL_CLASS", "MinerUOcr"),
            _env_optional("PAGE_OCR_MINERU_MODAL_GPU") or _env("PAGE_OCR_MODAL_GPU"),
        )
    if engine == "chandra":
        return (
            _env("PAGE_OCR_CHANDRA_MODAL_APP"),
            _env_optional("PAGE_OCR_CHANDRA_MODAL_CLASS", "ChandraOcr"),
            _env_optional("PAGE_OCR_CHANDRA_MODAL_GPU") or _env("PAGE_OCR_MODAL_GPU"),
        )
    # qwen — dedicated app; default T4 for Q8_0 GGUF
    return (
        _env("PAGE_OCR_QWEN_MODAL_APP"),
        _env_optional("PAGE_OCR_QWEN_MODAL_CLASS", "QwenOcr"),
        _env_optional("PAGE_OCR_QWEN_MODAL_GPU")
        or _env_optional("PAGE_OCR_MODAL_GPU", "T4"),
    )


def modal_tokens_present() -> bool:
    """True when both Modal token env vars are non-empty (values never logged)."""
    tid = (os.environ.get("MODAL_TOKEN_ID") or "").strip()
    secret = (os.environ.get("MODAL_TOKEN_SECRET") or "").strip()
    return bool(tid and secret)
