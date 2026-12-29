"""Prepare CSS10 Hungarian (KTH/hungarian-single-speaker-tts) for Chotu-TTS training.

Reads the Hugging Face parquet shard(s), resamples the 22.05 kHz audio to 24 kHz
mono WAVs, phonemizes the Hungarian text with uccharan (lang="hu"), and builds
approximate per-phoneme durations from faster-whisper word timestamps. The
output is a manifest.jsonl that data/extract_features.py can turn into .npz
features for fine-tuning.

CSS10 has no phoneme alignments. Word times come from faster-whisper (base
model), then each word's time span is spread over its IPA symbols by simple
weight rules (vowels longer than consonants, silence for spaces). This is a
starting point, not a gold alignment.

Dataset: KTH/hungarian-single-speaker-tts (CSS10 Hungarian, CC0-1.0, ~10 h,
single speaker).

Usage:
    python data/prepare_css10_hu.py \
        --parquet outputs/css10/train-00000.parquet \
        --out-dir outputs/css10_hu --limit 200
"""
from __future__ import annotations

import argparse
import difflib
import io
import json
import re
import time
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq
import soundfile as sf
from scipy.signal import resample_poly

from chotu_tts.cli.hub import get_vocab_path
from chotu_tts.cli.textnorm import _get_g2p, _load_vocab, text_to_phoneme_ids

SR_IN_WHISPER = 16000
SR_OUT = 24000

_VOWELS = set("aɑɒeɛiɪoɔøœuʊyɨɯɤʌəɜɚæɐᵻ")
_STOPS_AFFRICATES = set("ptkbdɡgcɟʧʤʦʣʨʥ")
_STRESS = set("ˈˌː")


def _norm_word(w: str) -> str:
    return "".join(ch for ch in w.lower() if ch.isalnum())


def spoken_words(text: str) -> list[str]:
    """Reference words that produce phonetic content (drop lone dashes etc.)."""
    return [w for w in text.split() if re.search(r"\w", w, flags=re.UNICODE)]


def _ip_align(ref: list[str], hyp: list[str]) -> list[tuple[int, int]]:
    """Monotonic word alignment: returns matched (ref_idx, hyp_idx) pairs."""
    n, m = len(ref), len(hyp)
    inf = float("inf")
    dp = [[inf] * (m + 1) for _ in range(n + 1)]
    back = [[None] * (m + 1) for _ in range(n + 1)]
    dp[0][0] = 0.0
    for i in range(n + 1):
        for j in range(m + 1):
            if i == 0 and j == 0:
                continue
            best, op = inf, None
            if i > 0 and dp[i - 1][j] + 1.0 < best:
                best, op = dp[i - 1][j] + 1.0, ("del", i - 1, j)
            if j > 0 and dp[i][j - 1] + 1.0 < best:
                best, op = dp[i][j - 1] + 1.0, ("ins", i, j - 1)
            if i > 0 and j > 0:
                same = ref[i - 1] == hyp[j - 1]
                cost = 0.0 if same else 0.35 + 0.65 * (1.0 - difflib.SequenceMatcher(None, ref[i - 1], hyp[j - 1]).ratio())
                if dp[i - 1][j - 1] + cost < best:
                    best, op = dp[i - 1][j - 1] + cost, ("sub", i - 1, j - 1)
            dp[i][j], back[i][j] = best, op
    pairs: list[tuple[int, int]] = []
    i, j = n, m
    while i > 0 or j > 0:
        op, pi, pj = back[i][j]
        if op == "sub":
            pairs.append((pi, pj))
        i, j = pi, pj
    pairs.reverse()
    return pairs


def word_spans(
    ref_words: list[str], asr_words: list[tuple[str, float, float]], total_dur: float
) -> list[tuple[float, float]]:
    ref_n = [_norm_word(w) for w in ref_words]
    asr_n = [_norm_word(w) for w, _, _ in asr_words]
    pairs = _ip_align(ref_n, asr_n)

    anchors: list[tuple[int, float, float]] = []
    for ri, hi in pairs:
        start, end = float(asr_words[hi][1]), float(asr_words[hi][2])
        start = min(max(start, 0.0), total_dur)
        end = min(max(end, start + 0.02), total_dur)
        if anchors and start < anchors[-1][2]:
            start = anchors[-1][2]
            end = max(end, start + 0.02)
        anchors.append((ri, min(start, total_dur), min(end, total_dur)))

    # Fill unmatched words by character-length interpolation between anchors.
    spans: list[tuple[float, float] | None] = [None] * len(ref_words)
    for ri, start, end in anchors:
        spans[ri] = (start, end)
    anchors_by_idx = {ri: (s, e) for ri, s, e in anchors}
    anchor_indices = [ri for ri, _, _ in anchors if ri is not None]

    for idx in range(len(ref_words)):
        if spans[idx] is not None:
            continue
        prev_i = max((a for a in anchor_indices if a < idx), default=None)
        next_i = min((a for a in anchor_indices if a > idx), default=None)
        lo = anchors_by_idx[prev_i][1] if prev_i is not None else 0.0
        hi = anchors_by_idx[next_i][0] if next_i is not None else total_dur
        if next_i is None:
            hi = max(lo, total_dur)
        group = list(range(prev_i + 1 if prev_i is not None else 0, next_i if next_i is not None else len(ref_words)))
        weights = [max(len(_norm_word(ref_words[g])), 1) for g in group]
        total_w = sum(weights)
        cursor = lo
        for g, wt in zip(group, weights):
            share = max(hi - lo, 0.0) * wt / total_w
            spans[g] = (cursor, cursor + share)
            cursor += share
    return [s if s is not None else (0.0, total_dur) for s in spans]


def _char_weight(ch: str) -> float:
    if ch in _VOWELS:
        return 2.0
    if ch in _STOPS_AFFRICATES:
        return 0.65
    if ch in _STRESS:
        return 0.05
    if ch.isalpha():
        return 1.0
    return 0.35  # punctuation / other symbols


def build_durations(
    ipa_words: list[str], vocab: dict[str, int], spans: list[tuple[float, float]], total_dur: float
) -> tuple[list[int], list[float]]:
    """Build phoneme ids + per-phoneme durations (seconds) matching text_to_phoneme_ids."""
    ids: list[int] = [0]  # BOS
    durs: list[float] = [max(spans[0][0] if spans else 0.0, 0.0125)]
    space_id = vocab.get(" ")
    n = len(ipa_words)
    for wi, ipa_word in enumerate(ipa_words):
        start, end = spans[wi]
        chars = [ch for ch in ipa_word if ch in vocab and ch != " "]
        weights = np.array([_char_weight(ch) for ch in chars], dtype=np.float64)
        weights = np.maximum(weights, 1e-6)
        span_len = max(end - start, 0.05)
        weights = weights / weights.sum() * span_len
        for ch, dur in zip(chars, weights):
            ids.append(int(vocab[ch]))
            durs.append(float(max(dur, 0.0125)))
        if space_id is not None and wi + 1 < n:
            gap = max(spans[wi + 1][0] - end, 0.0)
            ids.append(int(space_id))
            durs.append(float(max(gap, 0.0125)))
    last_end = spans[-1][1] if spans else total_dur
    ids.append(0)  # EOS
    durs.append(float(max(total_dur - last_end, 0.0125)))
    return ids, durs


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Prepare CSS10 Hungarian for Chotu-TTS fine-tuning")
    ap.add_argument("--parquet", required=True, help="CSS10 parquet shard from KTH/hungarian-single-speaker-tts")
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--limit", type=int, default=200, help="Max clips to prepare (0 = all)")
    ap.add_argument("--offset", type=int, default=0, help="Skip this many rows first")
    ap.add_argument("--asr-model", default="base", help="faster-whisper model for word timestamps")
    ap.add_argument("--voice", default="hu_css10")
    ap.add_argument("--spk-id", type=int, default=0, help="Speaker index stored in the manifest")
    ap.add_argument("--min-dur", type=float, default=1.5)
    ap.add_argument("--max-dur", type=float, default=14.0)
    args = ap.parse_args(argv)

    from faster_whisper import WhisperModel

    out_dir = Path(args.out_dir)
    wav_dir = out_dir / "wavs"
    wav_dir.mkdir(parents=True, exist_ok=True)
    manifest_path = out_dir / "manifest.jsonl"

    vocab = _load_vocab(str(get_vocab_path()))
    g2p = _get_g2p("hu")
    asr = WhisperModel(args.asr_model, device="cpu", compute_type="int8")

    pf = pq.ParquetFile(args.parquet)
    n_rows = pf.metadata.num_rows
    print(f"[prep] {n_rows} rows in {args.parquet}; limit={args.limit} offset={args.offset} asr={args.asr_model}", flush=True)

    t0 = time.perf_counter()
    written = skipped = seen = 0
    with manifest_path.open("w", encoding="utf-8") as mf:
        for batch in pf.iter_batches(batch_size=1):
            for row in batch.to_pylist():
                if seen < args.offset:
                    seen += 1
                    continue
                if args.limit and written >= args.limit:
                    break
                seen += 1
                clip_id = str(row["id"])
                text = (row.get("original_text") or "").strip()
                if not text:
                    skipped += 1
                    continue
                wav, sr = sf.read(io.BytesIO(row["audio"]["bytes"]), dtype="float32")
                if wav.ndim > 1:
                    wav = wav.mean(axis=-1)
                dur = len(wav) / sr
                if dur < args.min_dur or dur > args.max_dur:
                    skipped += 1
                    continue

                words = spoken_words(text)
                ipa_words = [w for w in g2p(text).split(" ") if w]
                if not words or len(words) != len(ipa_words):
                    skipped += 1
                    continue

                wav16 = resample_poly(wav, SR_IN_WHISPER, sr).astype(np.float32)
                try:
                    segments, _info = asr.transcribe(
                        wav16,
                        language="hu",
                        beam_size=5,
                        word_timestamps=True,
                        condition_on_previous_text=False,
                    )
                    asr_words = [
                        (w.word.strip(), float(w.start), float(w.end))
                        for seg in segments
                        for w in (seg.words or [])
                    ]
                except Exception as e:  # pragma: no cover - ASR failure
                    print(f"[skip] {clip_id}: ASR failed: {e}", flush=True)
                    skipped += 1
                    continue

                spans = word_spans(words, asr_words, dur)
                ids, durs = build_durations(ipa_words, vocab, spans, dur)
                ref_ids = text_to_phoneme_ids(text, get_vocab_path(), args.voice, lang="hu")
                if ids != ref_ids:
                    skipped += 1
                    continue

                wav24 = resample_poly(wav, SR_OUT, sr).astype(np.float32)
                wav_path = wav_dir / f"{clip_id}.wav"
                sf.write(str(wav_path), np.clip(wav24, -1.0, 1.0), SR_OUT, subtype="PCM_16")

                rec = {
                    "id": clip_id,
                    "text": text,
                    "audio_path": f"wavs/{clip_id}.wav",
                    "voice": args.voice,
                    "spk_id": args.spk_id,
                    "lang": "hu",
                    "duration_s": round(dur, 3),
                    "durations": [{"dur": d} for d in durs],
                }
                mf.write(json.dumps(rec, ensure_ascii=False) + "\n")
                written += 1
                if written % 10 == 0:
                    el = time.perf_counter() - t0
                    print(
                        f"[prep] {written} clips ({skipped} skipped) elapsed={el:.1f}s "
                        f"({el / max(written, 1):.2f}s/clip)",
                        flush=True,
                    )
            if args.limit and written >= args.limit:
                break

    print(
        f"[done] wrote {written} clips ({skipped} skipped) -> {manifest_path}",
        flush=True,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
