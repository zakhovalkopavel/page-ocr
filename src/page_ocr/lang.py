"""page_ocr.lang — OCR language aliases for engines that need an explicit code.

MinerU ``pipeline`` does not accept ISO ``ru``; Russian maps to ``east_slavic``.
"""
from __future__ import annotations

# User-facing aliases → MinerU pipeline ``-l`` / ``lang=`` values.
_MINERU_LANG_ALIASES: dict[str, str] = {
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


def resolve_mineru_lang(lang: str) -> str:
    """Map a page-ocr language hint to a MinerU pipeline language code."""
    key = (lang or "").strip().lower().replace("-", "_")
    if not key:
        return "east_slavic"
    resolved = _MINERU_LANG_ALIASES.get(key)
    if resolved is None:
        # Pass through unknown codes (MinerU will validate).
        return key
    return resolved
