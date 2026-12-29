#!/usr/bin/env python
"""Round-trip intelligibility check for Hungarian text-to-speech.

Synthesizes a fixed set of Hungarian sentences with the ONNX model, then
transcribes each one with faster-whisper (Hungarian). Reports word error rate
(WER) and character error rate (CER) between the input text and the
recognized text, so accent/intelligibility changes can be compared numerically.

WER/CER are micro-averages: total edit distance / total reference units across
all sentences. Punctuation and case are ignored before scoring.

Needs: pip install "chotu-tts[onnx]" faster-whisper

Usage:
    python scripts/eval_hungarian.py
    python scripts/eval_hungarian.py --out-dir outputs/hu_eval --json outputs/hu_eval.json
"""
from __future__ import annotations

import argparse
import json
import unicodedata
import wave
from pathlib import Path

import numpy as np

from chotu_tts import OnnxBackend, get_onnx_model_path, get_vocab_path, get_voice_path
from chotu_tts.cli.config import ONNX_FILES

# Fixed sentence set: everyday speech, numbers-free, with the main Hungarian
# vowels, long vowels, and digraphs (cs, gy, ly, ny, sz, ty, zs, dzs).
SENTENCES = [
    "Helló világ! Ez egy magyar mondat.",
    "Árvíztűrő tükörfúrógép.",
    "A kutya a kertben fut, és a gyerekek játszanak.",
    "Ma nagyon szép idő van, süt a nap.",
    "A gyűjtőszekrényben több ezer régi levél van.",
    "Szeretnék egy csésze teát inni.",
    "A vonat este nyolc órakor indul Budapestre.",
    "Az ügyes diák gyorsan megtanulta a leckét.",
    "A zöld erdőben sétáltunk, és madarak énekeltek.",
    "Köszönöm szépen a segítséget, viszlát holnap!",
]


def normalize(text: str) -> str:
    """Lowercase, drop punctuation, collapse whitespace (keeps accents)."""
    text = unicodedata.normalize("NFKC", text).lower()
    text = "".join(ch if ch.isalnum() else " " for ch in text)
    return " ".join(text.split())


def edit_distance(ref: list, hyp: list) -> int:
    if len(ref) < len(hyp):
        ref, hyp = hyp, ref
    prev = list(range(len(hyp) + 1))
    for i, r in enumerate(ref, 1):
        cur = [i]
        for j, h in enumerate(hyp, 1):
            cur.append(min(prev[j] + 1, cur[j - 1] + 1, prev[j - 1] + (r != h)))
        prev = cur
    return prev[-1]


def score(ref: str, hyp: str) -> tuple[float, float]:
    ref_n, hyp_n = normalize(ref), normalize(hyp)
    ref_w, hyp_w = ref_n.split(), hyp_n.split()
    ref_c, hyp_c = ref_n.replace(" ", ""), hyp_n.replace(" ", "")
    wer = edit_distance(ref_w, hyp_w) / max(len(ref_w), 1)
    cer = edit_distance(list(ref_c), list(hyp_c)) / max(len(ref_c), 1)
    return wer, cer


def resample_16k(audio: np.ndarray, sr: int) -> np.ndarray:
    """Linear resample to 16 kHz (the rate faster-whisper expects for arrays)."""
    audio = np.asarray(audio, dtype=np.float32)
    if sr == 16000:
        return audio
    n = max(1, round(len(audio) * 16000 / sr))
    x_old = np.arange(len(audio), dtype=np.float64)
    x_new = np.linspace(0.0, len(audio) - 1, n)
    return np.interp(x_new, x_old, audio).astype(np.float32)


def save_wav(path: Path, audio: np.ndarray, sr: int) -> None:
    pcm = (np.clip(audio, -1.0, 1.0) * 32767.0).astype(np.int16)
    with wave.open(str(path), "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(sr)
        wf.writeframes(pcm.tobytes())


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Hungarian TTS round-trip quality check")
    ap.add_argument("--voice", default="af_heart")
    ap.add_argument("--onnx-model", choices=sorted(ONNX_FILES), default="int8_mm")
    ap.add_argument("--onnx-path", default=None, help="Local .onnx model path (overrides --onnx-model)")
    ap.add_argument("--voice-path", default=None, help="Local voice .bin path (overrides --voice lookup)")
    ap.add_argument("--asr-model", default="small", help="faster-whisper model name or path (default: small)")
    ap.add_argument("--out-dir", default=None, help="Save the Hungarian WAV files here")
    ap.add_argument("--json", default=None, help="Write the full results as JSON to this path")
    args = ap.parse_args(argv)

    try:
        from faster_whisper import WhisperModel
    except Exception as e:
        raise SystemExit(
            "faster-whisper is required. Install with `pip install faster-whisper` (plus `chotu-tts[onnx]`)."
        ) from e

    model_path = args.onnx_path or get_onnx_model_path(args.onnx_model)
    model_label = args.onnx_path or args.onnx_model
    tts = OnnxBackend(model_path=model_path, vocab_path=get_vocab_path())
    voice_path = args.voice_path or get_voice_path(args.voice)
    out_dir = Path(args.out_dir) if args.out_dir else None
    if out_dir:
        out_dir.mkdir(parents=True, exist_ok=True)

    asr = WhisperModel(args.asr_model, device="cpu", compute_type="int8")

    results = []
    total_ref_w = total_err_w = total_ref_c = total_err_c = 0
    exact = 0
    total_audio = 0.0

    for i, text in enumerate(SENTENCES, 1):
        audio = tts.synthesize(text, voice=args.voice, voice_path=voice_path, lang="hu")
        dur = audio.size / tts.sample_rate
        total_audio += dur
        if out_dir:
            save_wav(out_dir / f"hu_{i:02d}.wav", audio, tts.sample_rate)

        segments, _info = asr.transcribe(
            resample_16k(audio, tts.sample_rate),
            language="hu",
            beam_size=5,
            condition_on_previous_text=False,
        )
        hyp = " ".join(seg.text.strip() for seg in segments).strip()
        wer, cer = score(text, hyp)

        ref_n, hyp_n = normalize(text), normalize(hyp)
        ref_w, hyp_w = ref_n.split(), hyp_n.split()
        ref_c, hyp_c = ref_n.replace(" ", ""), hyp_n.replace(" ", "")
        total_ref_w += len(ref_w)
        total_err_w += edit_distance(ref_w, hyp_w)
        total_ref_c += len(ref_c)
        total_err_c += edit_distance(list(ref_c), list(hyp_c))
        if ref_n == hyp_n:
            exact += 1

        results.append(
            {
                "text": text,
                "hypothesis": hyp,
                "wer": round(wer, 4),
                "cer": round(cer, 4),
                "audio_s": round(dur, 2),
            }
        )
        print(f"[{i:02d}] WER={wer * 100:5.1f}% CER={cer * 100:5.1f}% ({dur:.2f}s) {text}")
        print(f"     hyp: {hyp}")

    wer_all = total_err_w / max(total_ref_w, 1)
    cer_all = total_err_c / max(total_ref_c, 1)
    exact_rate = exact / len(SENTENCES)

    print(
        f"\nSummary: {len(SENTENCES)} sentences | audio={total_audio:.2f}s | "
        f"WER={wer_all * 100:.1f}% | CER={cer_all * 100:.1f}% | "
        f"exact={exact}/{len(SENTENCES)} ({exact_rate * 100:.0f}%) | "
        f"model={model_label} voice={args.voice} asr={args.asr_model}"
    )

    if args.json:
        report = {
            "onnx_model": model_label,
            "voice": args.voice,
            "asr_model": args.asr_model,
            "wer": round(wer_all, 4),
            "cer": round(cer_all, 4),
            "exact_rate": round(exact_rate, 4),
            "audio_s": round(total_audio, 2),
            "sentences": results,
        }
        Path(args.json).parent.mkdir(parents=True, exist_ok=True)
        Path(args.json).write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
        print(f"json: {args.json}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
