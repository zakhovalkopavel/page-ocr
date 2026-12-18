"""page_ocr.modal_qwen_app — Modal-hosted Qwen3.5-9B page OCR (llama.cpp GGUF).

Separate ``modal.App`` from Surya, MinerU, and Chandra.

Deploy:
  PAGE_OCR_ENGINE=qwen modal deploy -m page_ocr.modal_qwen_app
  # or: page-ocr deploy --engine qwen

Default: **Q8_0** GGUF + mmproj on a **T4** (~10 GB weights fit 16 GB VRAM).
``QwenOcr`` is parameterized by ``quant`` (``q8`` | ``bf16``); the client picks
at call time. ``bf16`` needs a larger GPU (e.g. A10G).

Note: do **not** use ``from __future__ import annotations`` here — Modal's
``modal.parameter()`` needs real runtime types.
"""
import base64
import io
import json
import os
import re
import subprocess
import time
import urllib.error
import urllib.request
from pathlib import Path
from typing import Any

import modal

# HF GGUF repo (text backbone + mmproj). Default quant is Q8_0 for T4.
QUANT_FILES = {
    "q8": ("Qwen3.5-9B.Q8_0.gguf", "Qwen3.5-9B.mmproj-q8_0.gguf"),
    "bf16": ("Qwen3.5-9B.BF16.gguf", "Qwen3.5-9B.mmproj-bf16.gguf"),
}
SUPPORTED_QUANTS = tuple(QUANT_FILES)

_DEFAULT_PROMPT = (
    "Convert this document page to Markdown. "
    "Preserve reading order, tables as Markdown tables, and formulas as LaTeX. "
    "Output only the Markdown — no preamble or commentary."
)
_DEFAULT_GGUF_REPO = "prithivMLmods/Qwen3.5-9B-f32-GGUF"
_SERVER_HOST = "127.0.0.1"
_SERVER_PORT = 8080
_CTX = 8192


def _require_env(name: str) -> str:
    value = (os.environ.get(name) or "").strip()
    if not value:
        raise RuntimeError(f"{name} must be set before deploying Qwen Modal OCR")
    return value


_APP_NAME = _require_env("PAGE_OCR_QWEN_MODAL_APP")
_GPU = (
    os.environ.get("PAGE_OCR_QWEN_MODAL_GPU")
    or os.environ.get("PAGE_OCR_MODAL_GPU")
    or "T4"
).strip()
_MODEL = (
    os.environ.get("PAGE_OCR_QWEN_MODEL") or _DEFAULT_GGUF_REPO
).strip()
_QUANT = (os.environ.get("PAGE_OCR_QWEN_QUANT") or "q8").strip().lower()
_PROMPT = (os.environ.get("PAGE_OCR_QWEN_PROMPT") or _DEFAULT_PROMPT).strip()
_LLAMA_RELEASE = (
    os.environ.get("PAGE_OCR_QWEN_LLAMA_RELEASE")
    or os.environ.get("PAGE_OCR_MODAL_LLAMA_RELEASE")
    or ""
).strip()
_LLAMA_FLAVOR = (
    os.environ.get("PAGE_OCR_QWEN_LLAMA_FLAVOR")
    or os.environ.get("PAGE_OCR_MODAL_LLAMA_FLAVOR")
    or ""
).strip()
_CACHE = "/cache"
_DEPLOY_REV = "qwen3.5-9b-llamacpp-q8-t4-1"

if not _LLAMA_RELEASE or not _LLAMA_FLAVOR:
    raise RuntimeError(
        "Set PAGE_OCR_MODAL_LLAMA_RELEASE and PAGE_OCR_MODAL_LLAMA_FLAVOR "
        "(or PAGE_OCR_QWEN_LLAMA_*) before deploying Qwen Modal OCR"
    )

if _QUANT not in QUANT_FILES:
    raise RuntimeError(
        f"PAGE_OCR_QWEN_QUANT must be one of {sorted(QUANT_FILES)}, got {_QUANT!r}"
    )

if _GPU.lower() in {"none", "cpu", "off", "0"}:
    raise RuntimeError(
        "PAGE_OCR_QWEN_MODAL_GPU must be a Modal GPU id (default T4 for Q8_0)."
    )

_LLAMA_TAR = f"llama-{_LLAMA_RELEASE}-bin-{_LLAMA_FLAVOR}.tar.gz"
_CUDART_TAR = f"cudart-llama-{_LLAMA_RELEASE}-bin-{_LLAMA_FLAVOR}.tar.gz"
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
    )
    .pip_install(
        "Pillow>=10.2,<11",
        "numpy",
        "huggingface_hub",
    )
    .run_commands(
        f"curl -fsSL "
        f"https://github.com/ggml-org/llama.cpp/releases/download/{_LLAMA_RELEASE}/{_LLAMA_TAR} "
        f"| tar -xz -C /opt && "
        f"curl -fsSL "
        f"https://github.com/ggml-org/llama.cpp/releases/download/{_LLAMA_RELEASE}/{_CUDART_TAR} "
        f"| tar -xz -C /opt && "
        f"rm -rf /opt/llama-cpp && "
        f"mv /opt/llama-{_LLAMA_RELEASE} /opt/llama-cpp && "
        f"cp -a /opt/cudart-llama-{_LLAMA_RELEASE}-bin-{_LLAMA_FLAVOR}/. /opt/llama-cpp/ && "
        f"rm -rf /opt/cudart-llama-{_LLAMA_RELEASE}-bin-{_LLAMA_FLAVOR} && "
        f"ln -sf /opt/llama-cpp/llama-server /usr/local/bin/llama-server && "
        f"llama-server --version",
    )
    .env(
        {
            "LLAMA_CPP_BINARY": "/opt/llama-cpp/llama-server",
            "LD_LIBRARY_PATH": "/opt/llama-cpp:/usr/local/cuda/lib64",
            "HF_HOME": _CACHE,
            "HUGGINGFACE_HUB_CACHE": f"{_CACHE}/huggingface",
            "HF_HUB_CACHE": f"{_CACHE}/huggingface/hub",
            "PAGE_OCR_DEPLOY_REV": _DEPLOY_REV,
            "PAGE_OCR_QWEN_MODAL_APP": _APP_NAME,
            "PAGE_OCR_QWEN_MODAL_GPU": _GPU,
            "PAGE_OCR_QWEN_MODEL": _MODEL,
            "PAGE_OCR_QWEN_QUANT": _QUANT,
            "PAGE_OCR_QWEN_PROMPT": _PROMPT,
            "PAGE_OCR_MODAL_LLAMA_RELEASE": _LLAMA_RELEASE,
            "PAGE_OCR_MODAL_LLAMA_FLAVOR": _LLAMA_FLAVOR,
        }
    )
)

_volume = modal.Volume.from_name("page-ocr-qwen-cache", create_if_missing=True)

app = modal.App(_APP_NAME, image=_image)


@app.cls(
    gpu=_GPU,
    timeout=1800,
    scaledown_window=300,
    volumes={_CACHE: _volume},
)
class QwenOcr:
    """Warm Qwen3.5-9B llama.cpp OCR on Modal GPU (default Q8_0 / T4)."""

    quant: str = modal.parameter(default=_QUANT)

    @modal.enter()
    def load(self) -> None:
        from huggingface_hub import hf_hub_download

        quant = (self.quant or _QUANT).strip().lower()
        if quant not in QUANT_FILES:
            raise ValueError(
                f"PAGE_OCR_QWEN_QUANT must be one of {sorted(QUANT_FILES)}, got {quant!r}"
            )
        model_repo = (os.environ.get("PAGE_OCR_QWEN_MODEL") or _MODEL).strip()
        weight_name, mmproj_name = QUANT_FILES[quant]
        weight_path = hf_hub_download(repo_id=model_repo, filename=weight_name)
        mmproj_path = hf_hub_download(repo_id=model_repo, filename=mmproj_name)

        binary = os.environ.get("LLAMA_CPP_BINARY") or "/opt/llama-cpp/llama-server"
        self.model_id = model_repo
        self.quant_id = quant
        self.weight_file = weight_name
        self.mmproj_file = mmproj_name
        self.prompt = (os.environ.get("PAGE_OCR_QWEN_PROMPT") or _PROMPT).strip()
        self.deploy_rev = os.environ.get("PAGE_OCR_DEPLOY_REV", _DEPLOY_REV)
        self.gpu = os.environ.get("PAGE_OCR_QWEN_MODAL_GPU", _GPU)
        self.api_base = f"http://{_SERVER_HOST}:{_SERVER_PORT}/v1"

        self._proc = subprocess.Popen(
            [
                binary,
                "--model",
                weight_path,
                "--mmproj",
                mmproj_path,
                "--host",
                _SERVER_HOST,
                "--port",
                str(_SERVER_PORT),
                "--ctx-size",
                str(_CTX),
                "--n-gpu-layers",
                "99",
                "--parallel",
                "1",
            ],
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
        )
        _wait_for_server(self.api_base, proc=self._proc)

    @modal.method()
    def ocr_page(self, image_bytes: bytes) -> dict[str, Any]:
        """OCR a single page image → Markdown lines for the page-ocr client."""
        from PIL import Image

        t0 = time.perf_counter()
        picture = Image.open(io.BytesIO(image_bytes))
        if picture.mode != "RGB":
            picture = picture.convert("RGB")
        png = io.BytesIO()
        picture.save(png, format="PNG")
        markdown = _chat_completion_ocr(
            api_base=self.api_base,
            image_png=png.getvalue(),
            prompt=self.prompt,
        )
        elapsed_ms = int((time.perf_counter() - t0) * 1000)
        lines = [ln.rstrip() for ln in markdown.splitlines()]
        html = "<div>" + "<br/>".join(_escape_html(ln) for ln in lines) + "</div>"
        return {
            "engine": "qwen",
            "model": self.model_id,
            "quant": self.quant_id,
            "weight_file": self.weight_file,
            "mmproj_file": self.mmproj_file,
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
            "engine": "qwen",
            "model": self.model_id,
            "quant": self.quant_id,
            "supported_quants": list(SUPPORTED_QUANTS),
            "weight_file": self.weight_file,
            "mmproj_file": self.mmproj_file,
            "deploy_rev": self.deploy_rev,
            "gpu": self.gpu,
            "backend": "llamacpp",
            "status": "ok",
        }


def _escape_html(text: str) -> str:
    return (
        text.replace("&", "&amp;")
        .replace("<", "&lt;")
        .replace(">", "&gt;")
    )


def _strip_thinking(text: str) -> str:
    cleaned = re.sub(r"<think>.*?</think>", "", text, flags=re.DOTALL | re.IGNORECASE)
    return cleaned.strip()


def _wait_for_server(api_base: str, *, proc: subprocess.Popen, timeout_s: float = 600.0) -> None:
    """Block until llama-server answers /models (or the process exits)."""
    deadline = time.time() + timeout_s
    url = f"{api_base.rstrip('/')}/models"
    while time.time() < deadline:
        if proc.poll() is not None:
            out = ""
            if proc.stdout is not None:
                out = proc.stdout.read() or ""
            raise RuntimeError(
                f"llama-server exited early (code={proc.returncode}): {out[-2000:]}"
            )
        try:
            with urllib.request.urlopen(url, timeout=5) as resp:
                if resp.status == 200:
                    return
        except (urllib.error.URLError, TimeoutError):
            time.sleep(2)
    raise TimeoutError(f"llama-server did not become ready within {timeout_s:.0f}s")


def _chat_completion_ocr(*, api_base: str, image_png: bytes, prompt: str) -> str:
    """Call llama-server OpenAI-compatible vision chat with thinking disabled."""
    b64 = base64.b64encode(image_png).decode("ascii")
    body = {
        "messages": [
            {
                "role": "user",
                "content": [
                    {
                        "type": "image_url",
                        "image_url": {"url": f"data:image/png;base64,{b64}"},
                    },
                    {"type": "text", "text": prompt},
                ],
            }
        ],
        "max_tokens": 8192,
        "temperature": 0.0,
        "chat_template_kwargs": {"enable_thinking": False},
    }
    req = urllib.request.Request(
        f"{api_base.rstrip('/')}/chat/completions",
        data=json.dumps(body).encode("utf-8"),
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    with urllib.request.urlopen(req, timeout=1700) as resp:
        payload = json.loads(resp.read().decode("utf-8"))
    choices = payload.get("choices") or []
    if not choices:
        return ""
    message = choices[0].get("message") or {}
    content = message.get("content") or ""
    if isinstance(content, list):
        parts = []
        for item in content:
            if isinstance(item, dict) and item.get("type") == "text":
                parts.append(str(item.get("text") or ""))
            elif isinstance(item, str):
                parts.append(item)
        content = "".join(parts)
    return _strip_thinking(str(content))
