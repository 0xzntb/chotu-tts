from __future__ import annotations

import json
import re
from functools import lru_cache
from pathlib import Path

# Languages accepted by the `lang` argument. "en" follows the voice accent:
# bf_*/bm_* British voices use en-gb, all other voices use en-us.
LANGUAGES = ("en", "hu")
_LANG_NAMES = {"en": "English", "en-us": "English", "en-gb": "English", "hu": "Hungarian"}


def is_british_voice(voice: str) -> bool:
    # HF convention: bf_* / bm_* are British voices.
    return voice.startswith(("bf_", "bm_"))


def resolve_lang(lang: str | None, voice: str) -> str:
    """Map the public lang option to a uccharan language code."""
    code = None if lang is None else str(lang).strip().lower()
    if code in (None, "en"):
        return "en-gb" if is_british_voice(voice) else "en-us"
    if code in ("en-us", "en-gb", "hu"):
        return code
    raise ValueError(
        f"Unsupported language: {lang!r}. Supported: {', '.join(LANGUAGES)}"
    )


@lru_cache(maxsize=8)
def _get_g2p(lang: str):
    try:
        import uccharan  # type: ignore
    except Exception as e:  # pragma: no cover
        raise RuntimeError(
            "Text-to-phoneme dependency missing. Install with `pip install chotu-tts[onnx]` "
            "(or add uccharan)."
        ) from e

    def phonemize(text: str) -> str:
        try:
            return uccharan.phonemize(text, lang, profile="kokoro")
        except uccharan.PackError as e:
            raise RuntimeError(_pack_error_message(lang, e)) from e

    return phonemize


def _pack_error_message(lang: str, err: Exception) -> str:
    """Clear offline/pre-download hint for a missing uccharan language pack."""
    label = _LANG_NAMES.get(lang, lang)
    pack = lang
    cache_path = "uccharan's cache directory"
    try:
        from uccharan import packs

        m = re.search(r"pack '([^']+)'", str(err))
        if m:
            pack = m.group(1)
        cache_path = str(packs.cache_dir() / f"{pack}.ucd")
    except Exception:  # pragma: no cover - defensive
        pass
    return (
        f"Could not load the {label} ({lang}) phonemization data: "
        f"uccharan could not find or download the '{pack}' language pack.\n"
        f"Cache path: {cache_path}\n"
        "To pre-download it for offline use, run:\n"
        f"    python -m uccharan.packs {pack}\n"
        "or put the pack file in a directory and set UCCHARAN_DATA_DIR to it.\n"
        f"Original error: {err}"
    )


@lru_cache(maxsize=4)
def _load_vocab(vocab_path: str) -> dict[str, int]:
    return json.loads(Path(vocab_path).read_text(encoding="utf-8"))


def text_to_phoneme_ids(
    text: str, vocab_path: str | Path, voice: str, lang: str | None = None
) -> list[int]:
    """Convert text to Chotu v0.3 phoneme IDs (BOS + phonemes + EOS).

    ``lang`` selects the G2P language: "en" (default, follows the voice accent)
    or "hu" (Hungarian). Hungarian needs uccharan's ``hu`` language pack;
    if it is missing, a RuntimeError names the language, the cache path, and
    the command to pre-download it.
    """
    text = " ".join(text.strip().split())
    if not text:
        raise ValueError("Text is empty.")

    vocab = _load_vocab(str(vocab_path))
    g2p = _get_g2p(resolve_lang(lang, voice))
    ipa = g2p(text)

    ids: list[int] = [0]  # BOS
    for ch in ipa:
        if ch in vocab:
            ids.append(int(vocab[ch]))
    ids.append(0)  # EOS

    if len(ids) <= 2:
        raise ValueError(
            "No phonemes were produced for the input text. "
            "Check the text language/content (supported: en, hu)."
        )
    return ids
