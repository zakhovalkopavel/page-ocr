# page-ocr

Generic **page image → text/blocks** OCR library (local container or Modal cloud).

**Engine-pluggable:** pick with `PAGE_OCR_ENGINE`:

| Engine | Role | Modal app (separate container) |
| --- | --- | --- |
| `surya` (default) | General / Latin scientific pages | `page-ocr` / `PageOcr` |
| `chandra` | **Preferred for Russian / Cyrillic**; hard multilingual layouts (BF16 / A10G) | `page-ocr-chandra` / `ChandraOcr` |
| `mineru` | Optional RU pipeline (`lang=ru` → `east_slavic`) | `page-ocr-mineru` / `MinerUOcr` |
| `qwen` | Qwen3.5-9B (comparison; llama.cpp GGUF) | `page-ocr-qwen` / `QwenOcr` (**Q8_0** / **T4**) |

Sources: **PDF**, **DjVu**, or a **raster image**. Used by **`source-extract`** (and any other project that vendors this repo).

## Install (any server / project)

From this repo root (works as a git submodule):

```bash
chmod +x install.sh
# Vendored under <host>/vendor/page-ocr: install/deploy sync PAGE_OCR_* /
# MODAL_TOKEN_* from the host .env into ./.env automatically.
# Standalone: cp .env.example .env, or pass --from-env /path/to/host.env
./install.sh --all                 # package + local OCR runtime + PDF/DjVu tools + models
# or pick pieces:
./install.sh --local --system      # Python deps + pdftoppm/ddjvu
./install.sh --llama --models      # llama-server under /opt/llama-cpp + GGUF cache
./install.sh --modal --deploy      # Modal client + deploy Surya container
./install.sh deploy                # same: install client and `modal deploy` (surya)
./install.sh deploy --engine mineru
./install.sh deploy --engine chandra
./install.sh deploy --engine qwen
./install.sh deploy --engine all   # Surya + MinerU + Chandra + Qwen
```

Same after editable install:

```bash
pip install -e .
page-ocr install --all
page-ocr deploy --engine surya
page-ocr deploy --engine mineru
page-ocr deploy --engine chandra
page-ocr deploy --engine qwen
python -m page_ocr install --help
```

Host project helper: `make sync-vendor-env` (also from `make setup`).

## Layout

```text
src/page_ocr/
  config.py            # PAGE_OCR_*
  backend.py           # ocr_page_image local | modal
  lang.py              # MinerU lang aliases (ru → east_slavic)
  lines.py             # prediction → lines / table HTML flatten
  render.py            # PDF / DjVu / image → grey page
  page_dump.py         # dump_pages → report_dir/ocr/page-NNNN.* (host batch CLIs)
  install.py           # `page-ocr install` / `python -m page_ocr install`
  cpu.py
  modal_app.py         # Surya Modal deploy (PageOcr)
  modal_mineru_app.py  # MinerU pipeline Modal deploy (MinerUOcr) — separate App
  modal_chandra_app.py # Chandra OCR 2 Modal deploy (ChandraOcr) — separate App
  modal_qwen_app.py    # Qwen3.5-9B Modal deploy (QwenOcr) — separate App
  engines/surya_local.py
  engines/mineru_local.py
  engines/chandra_local.py
  engines/qwen_local.py
install.sh             # bootstrap wrapper for servers
```

## Env (primary)

| Variable | Notes |
| --- | --- |
| `PAGE_OCR_BACKEND` | `local` \| `modal` |
| `PAGE_OCR_ENGINE` | `surya` \| `mineru` \| `chandra` \| `qwen` |
| `PAGE_OCR_LANG` | MinerU hint (`ru` → `east_slavic`); ignored by Surya |
| `PAGE_OCR_MODEL` / `PAGE_OCR_QUANT` | Surya model id; `q8` (default) \| `bf16` |
| `PAGE_OCR_MODAL_APP` / `_CLASS` / `_GPU` | Surya Modal target |
| `PAGE_OCR_MINERU_MODAL_*` | MinerU Modal target (separate container) |
| `PAGE_OCR_CHANDRA_MODAL_*` / `PAGE_OCR_CHANDRA_MODEL` | Chandra Modal target |
| `PAGE_OCR_QWEN_MODAL_*` / `PAGE_OCR_QWEN_MODEL` / `_QUANT` | Qwen GGUF repo; `q8` (Q8_0, default T4) \| `bf16` |
| `PAGE_OCR_MODAL_LLAMA_RELEASE` / `_FLAVOR` | Surya Modal image bake |
| `LLAMA_CPP_BINARY` | override llama-server path (default `/opt/llama-cpp/llama-server`) |
| `MODAL_TOKEN_ID` / `MODAL_TOKEN_SECRET` | deploy/call |

Surya Modal deploy registers one `PageOcr` class parameterized by `quant`. Redeploy once, then flip `PAGE_OCR_QUANT` (or pass `quant_override`) without redeploying — each quant warms its own GPU container.

MinerU, Chandra, and Qwen each get their **own** Modal app and model cache volume — never share the Surya llama.cpp image.

## Example

```bash
cp .env.example .env   # fill PAGE_OCR_* and optional Modal tokens
# local Surya
PAGE_OCR_BACKEND=local PAGE_OCR_ENGINE=surya python -c "from page_ocr import load_ocr_config; print(load_ocr_config().summary())"
# Modal containers
./install.sh deploy --engine surya
./install.sh deploy --engine mineru
./install.sh deploy --engine chandra
./install.sh deploy --engine qwen
# Russian / Cyrillic — Chandra (preferred)
PAGE_OCR_BACKEND=modal PAGE_OCR_ENGINE=chandra …
# Optional MinerU RU pipeline
PAGE_OCR_BACKEND=modal PAGE_OCR_ENGINE=mineru PAGE_OCR_LANG=ru …
# Comparison via Qwen3.5-9B (Q8_0 / T4 by default)
PAGE_OCR_BACKEND=modal PAGE_OCR_ENGINE=qwen PAGE_OCR_QWEN_QUANT=q8 …
```

This directory is its **own git repository** (submodule path `vendor/page-ocr`).
