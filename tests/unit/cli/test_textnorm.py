from __future__ import annotations

import pytest

import json
import os
import subprocess
import sys
from pathlib import Path

from chotu_tts.cli.textnorm import is_british_voice, resolve_lang, text_to_phoneme_ids

# Hungarian sentences, numbers, and every letter/digraph, so uccharan produces
# the full set of Hungarian IPA symbols.
HUNGARIAN_SAMPLES = [
    "Árvíztűrő tükörfúrógép.",
    "Egy hűtőházi hűtött hűtőpultnál ült.",
    "Jó estét kívánok, ön hogy van?",
    "A gyűjtőszekrényben több ezer cikkely.",
    "A kutya csontot ás, a dzsungelben dzsessz szól.",
    "A nyúl a lyukban ül, a tyúk tojást tojik.",
    "Ügyes vagy, örülök, hogy eljöttél.",
    "123, 45%, 2026. január 1.",
    "a á b c d e é f g h i í j k l m n o ó ö ő p q r s t u ú ü ű v w x y z "
    "cs dz dzs gy ly ny sz ty zs",
]


@pytest.mark.parametrize(
    ("voice", "expected"),
    [("bf_emma", True), ("bm_lewis", True), ("af_bella", False), ("am_adam", False)],
)
def test_british_voice_detection(voice, expected):
    assert is_british_voice(voice) is expected


@pytest.mark.parametrize(
    ("lang", "voice", "expected"),
    [
        (None, "af_bella", "en-us"),
        (None, "bf_emma", "en-gb"),
        ("en", "af_bella", "en-us"),
        ("en", "bf_emma", "en-gb"),
        ("en-us", "bf_emma", "en-us"),
        ("en-gb", "af_bella", "en-gb"),
        ("hu", "af_bella", "hu"),
        ("hu", "bf_emma", "hu"),
    ],
)
def test_resolve_lang(lang, voice, expected):
    assert resolve_lang(lang, voice) == expected


def test_unknown_lang_raises():
    with pytest.raises(ValueError, match="Unsupported language"):
        resolve_lang("xx", "af_bella")


def test_empty_text_raises(hf_assets):
    with pytest.raises(ValueError):
        text_to_phoneme_ids("   ", hf_assets["vocab"], "af_bella")


def test_ids_bos_eos_and_vocab(hf_assets):
    ids = text_to_phoneme_ids("Hello world.", hf_assets["vocab"], "af_bella")
    assert len(ids) > 2
    assert ids[0] == 0
    assert ids[-1] == 0
    assert all(isinstance(i, int) for i in ids)


def test_british_variant_differs(hf_assets):
    us = text_to_phoneme_ids("schedule tomato", hf_assets["vocab"], "af_bella")
    gb = text_to_phoneme_ids("schedule tomato", hf_assets["vocab"], "bf_emma")
    assert us != gb


def test_missing_hu_pack_error_names_language_and_cache(tmp_path):
    vocab = tmp_path / "vocab.json"
    vocab.write_text("{}", encoding="utf-8")
    env = os.environ.copy()
    env["PYTHONPATH"] = os.pathsep.join(
        [str(Path(__file__).resolve().parents[3] / "src"), env.get("PYTHONPATH", "")]
    )
    env["XDG_CACHE_HOME"] = str(tmp_path / "cache")
    env["UCCHARAN_OFFLINE"] = "1"
    env["UCCHARAN_DATA_DIR"] = ""
    code = (
        "from chotu_tts.cli.textnorm import text_to_phoneme_ids\n"
        f"text_to_phoneme_ids('Helló', {str(vocab)!r}, 'af_bella', lang='hu')\n"
    )
    proc = subprocess.run(
        [sys.executable, "-c", code], env=env, capture_output=True, text=True
    )
    assert proc.returncode != 0
    err = proc.stderr
    assert "Hungarian (hu)" in err
    assert str(tmp_path / "cache" / "uccharan") in err
    assert "hu.ucd" in err
    assert "python -m uccharan.packs hu" in err


def test_hungarian_ipa_symbols_in_vocab(hf_assets):
    import uccharan

    vocab = json.loads(Path(hf_assets["vocab"]).read_text(encoding="utf-8"))
    ipa = "".join(uccharan.phonemize(t, "hu", profile="kokoro") for t in HUNGARIAN_SAMPLES)
    # Guard against a vacuous pass if uccharan returns nothing usable.
    assert {"ø", "ɟ", "ɲ"}.issubset(set(ipa))
    missing = sorted({ch for ch in ipa if ch not in vocab})
    assert not missing, f"Hungarian IPA symbols missing from vocab.json: {''.join(missing)}"


def test_hungarian_ids(hf_assets):
    ids = text_to_phoneme_ids("Helló világ!", hf_assets["vocab"], "af_bella", lang="hu")
    assert len(ids) > 2
    assert ids[0] == 0
    assert ids[-1] == 0
    assert all(isinstance(i, int) for i in ids)
    en = text_to_phoneme_ids("Helló világ!", hf_assets["vocab"], "af_bella")
    assert ids != en
