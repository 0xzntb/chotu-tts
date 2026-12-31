"""Prepare CSS10 Hungarian (KTH/hungarian-single-speaker-tts) for Chotu-TTS training.

Reads Hugging Face parquet shard(s), resamples the 22.05 kHz audio to 24 kHz
mono WAVs, phonemizes the Hungarian text with uccharan (lang="hu"), and builds
per-phoneme durations with a forced aligner. The output is a ``manifest.jsonl``
that ``data/extract_features.py`` turns into ``.npz`` features.

Alignment (default: ``w2v``)
----------------------------
A small Hungarian wav2vec2 CTC model (``XDcobra/wav2vec2-large-xlsr-53-hungarian-ONNX``,
int8) aligns the *known* reference text at character level (20 ms frames) via
CTC Viterbi. Character spans are mapped to uccharan's IPA tokens with Hungarian
grapheme rules (digraphs like ``cs``/``gy``/``sz``, long vowels like ``á`` ->
``aː``, and voicing/palatal assimilation handled by a small monotonic DP).
Stress marks and punctuation get fixed short slots, pauses go to the space
token, and leading/trailing silence goes to BOS/EOS.

Dataset: KTH/hungarian-single-speaker-tts (CSS10 Hungarian, CC0-1.0, ~10 h,
single speaker, 7 shards).

Needs: ``onnxruntime``, ``pyarrow``, ``soundfile``, ``scipy``, ``uccharan``.

Usage:
    python data/prepare_css10_hu.py \\
        --parquet outputs/css10/train-00000.parquet \\
        --out-dir outputs/css10_hu --limit 200

    # all shards, multiple workers, resumable
    python data/prepare_css10_hu.py \\
        --parquet outputs/css10_all/data/*.parquet outputs/css10/train-00000.parquet \\
        --out-dir outputs/css10_hu_w2v --workers 4 --resume
"""
from __future__ import annotations

import argparse
import io
import json
import multiprocessing as mp
import time
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq
import soundfile as sf
from scipy.signal import resample_poly

SR_IN = 22050  # shard audio is 22.05 kHz; we resample from the actual rate
SR_ALIGN = 16000
SR_OUT = 24000

STRESS = "ˈˌ"
PUNCT = set("!(),-.:;?\"”“’‑…")
DIG = {
    "dzs": "dʒ",
    "cs": "tʃ",
    "dz": "dz",
    "gy": "ɟ",
    "ly": "j",
    "ny": "ɲ",
    "sz": "s",
    "ty": "c",
    "zs": "ʒ",
}
SINGLE = {
    "a": "ɑ", "á": "aː", "b": "b", "c": "ts", "d": "d", "e": "ɛ",
    "é": "eː", "f": "f", "g": "ɡ", "h": "h", "i": "i", "í": "iː",
    "j": "j", "k": "k", "l": "l", "m": "m", "n": "n", "o": "o",
    "ó": "oː", "ö": "ø", "ő": "øː", "p": "p", "q": "k", "r": "r",
    "s": "ʃ", "t": "t", "u": "u", "ú": "uː", "ü": "y", "ű": "yː",
    "v": "v", "w": "v", "x": "ks", "y": "i", "z": "z",
}
VOWELS = set("ɑaɛeiíoóöőuúüűyø")

W2V_REPO = "XDcobra/wav2vec2-large-xlsr-53-hungarian-ONNX"
W2V_MODEL_FILE = "onnx/model_int8.onnx"
W2V_VOCAB_FILE = "vocab.json"

# Worker globals
_SESS = None
_W2V_VOCAB: dict[str, int] | None = None
_CHOTU_VOCAB: dict[str, int] | None = None
_CHOTU_INV: dict[int, str] = {}
_G2P = None
_THREADS = 1


def _load_w2v_vocab(path: Path) -> dict[str, int]:
    return json.loads(Path(path).read_text(encoding="utf-8"))


def _get_chotu():
    global _CHOTU_VOCAB, _CHOTU_INV, _G2P
    if _CHOTU_VOCAB is None:
        from chotu_tts.cli.hub import get_vocab_path
        from chotu_tts.cli.textnorm import _get_g2p, _load_vocab

        _CHOTU_VOCAB = _load_vocab(str(get_vocab_path()))
        _CHOTU_INV = {v: k for k, v in _CHOTU_VOCAB.items()}
        _G2P = _get_g2p("hu")
    return _CHOTU_VOCAB, _CHOTU_INV, _G2P


def _parse_units(letters: str):
    """Split lowercase orthographic word (letters only) into grapheme units."""
    units = []
    i = 0
    while i < len(letters):
        for d in ("dzs", "dz", "cs", "gy", "ly", "ny", "sz", "ty", "zs"):
            if letters.startswith(d, i):
                units.append((d, i, i + len(d)))
                i += len(d)
                break
        else:
            units.append((letters[i], i, i + 1))
            i += 1
    return units


def _unit_tokens(u: str) -> list[str]:
    return list(DIG.get(u, SINGLE.get(u, "")))


def _align_tokens(exp: list[str], act: list[str]) -> list[int | None]:
    """Monotonic DP alignment. Return owner index in exp for each act token."""
    n, m = len(exp), len(act)
    inf = 1e9
    dp = np.full((n + 1, m + 1), inf, dtype=np.float64)
    back = np.zeros((n + 1, m + 1), dtype=np.int8)  # 0 diag, 1 del exp, 2 ins act
    dp[0, 0] = 0
    for i in range(n + 1):
        for j in range(m + 1):
            if i == 0 and j == 0:
                continue
            best, op = inf, 0
            if i > 0 and j > 0:
                cost = 0.0 if exp[i - 1] == act[j - 1] else 1.0
                if dp[i - 1, j - 1] + cost < best:
                    best, op = dp[i - 1, j - 1] + cost, 0
            if i > 0 and dp[i - 1, j] + 1.0 < best:
                best, op = dp[i - 1, j] + 1.0, 1
            if j > 0 and dp[i, j - 1] + 1.0 < best:
                best, op = dp[i, j - 1] + 1.0, 2
            dp[i, j], back[i, j] = best, op
    owner: list[int | None] = [None] * m
    i, j = n, m
    while i > 0 or j > 0:
        op = back[i, j]
        if i > 0 and j > 0 and op == 0:
            owner[j - 1] = i - 1
            i -= 1
            j -= 1
        elif i > 0 and (j == 0 or op == 1):
            i -= 1
        else:
            j -= 1
    return owner


def _ctc_viterbi(logits: np.ndarray, target: list[int], blank: int = 0):
    """CTC Viterbi. Returns per-target (start_frame, end_frame_exclusive)."""
    z = logits.astype(np.float64)
    z = z - z.max(axis=1, keepdims=True)
    logp = z - np.log(np.exp(z).sum(axis=1, keepdims=True))
    T = logp.shape[0]
    S = 2 * len(target) + 1
    ext = np.full(S, blank, dtype=np.int64)
    ext[1::2] = target
    skip = np.zeros(S, dtype=bool)
    for i in range(1, len(target)):
        if target[i] != target[i - 1]:
            skip[2 * i + 1] = True
    dp = np.full(S, -np.inf)
    dp[0] = logp[0, blank]
    if S > 1:
        dp[1] = logp[0, ext[1]]
    back = np.zeros((T, S), dtype=np.int8)
    for t in range(1, T):
        stay = dp
        f1 = np.full(S, -np.inf)
        f1[1:] = dp[:-1]
        f2 = np.full(S, -np.inf)
        if S > 2:
            f2[2:] = np.where(skip[2:], dp[:-2], -np.inf)
        stack = np.stack([stay, f1, f2])
        choice = stack.argmax(axis=0).astype(np.int8)
        back[t] = choice
        dp = stack[choice, np.arange(S)] + logp[t, ext]
    end_state = int(np.argmax(dp[S - 2 :]) + (S - 2))
    states = np.zeros(T, dtype=np.int64)
    states[T - 1] = end_state
    s = end_state
    for t in range(T - 1, 0, -1):
        c = back[t, s]
        if c == 1:
            s -= 1
        elif c == 2:
            s -= 2
        states[t - 1] = s
    starts = np.full(len(target), -1, dtype=np.int64)
    ends = np.full(len(target), -1, dtype=np.int64)
    for t, st in enumerate(states):
        if st % 2 == 1:
            i = (st - 1) // 2
            if starts[i] < 0:
                starts[i] = t
            ends[i] = t + 1
    # Spread blank frames between neighboring token emissions.
    n_tok = len(target)
    b_start = np.zeros(n_tok, dtype=np.float64)
    b_end = np.zeros(n_tok, dtype=np.float64)
    for i in range(n_tok):
        b_start[i] = float(starts[i]) if i == 0 else 0.5 * (ends[i - 1] + starts[i])
        b_end[i] = float(ends[i]) if i + 1 == n_tok else 0.5 * (ends[i] + starts[i + 1])
    return np.maximum(b_start, 0.0), np.maximum(b_end, b_start + 0.25)


def _align_task(task: tuple[str, str, str, str]):
    """Worker: align one 24 kHz WAV to text. Returns (id, durations_seconds)."""
    clip_id, wav_path, text, voice = task
    from chotu_tts.cli.hub import get_vocab_path
    from chotu_tts.cli.textnorm import text_to_phoneme_ids

    chotu_vocab, chotu_inv, g2p = _get_chotu()
    wav, sr = sf.read(wav_path, dtype="float32")
    if wav.ndim > 1:
        wav = wav.mean(axis=-1)
    dur_s = len(wav) / sr
    a16 = resample_poly(wav, SR_ALIGN, sr).astype(np.float32)
    text = " ".join(text.strip().split())
    words = [w for w in text.split() if any(ch.isalpha() for ch in w)]
    ipa_words = g2p(text).split(" ")
    if len(words) != len(ipa_words):
        return clip_id, None
    ref_ids = text_to_phoneme_ids(text, get_vocab_path(), voice, lang="hu")
    if " ".join(ipa_words) != "".join(chotu_inv[i] for i in ref_ids[1:-1]):
        return clip_id, None

    # CTC target: uppercase letters, '|' between words that have letters.
    word_letters = ["".join(ch for ch in w if ch.isalpha()) for w in words]
    target_chars: list[str] = []
    first_letter_word = True
    for letters in word_letters:
        if not letters:
            continue
        if not first_letter_word:
            target_chars.append("|")
        target_chars.extend(letters.upper())
        first_letter_word = False
    if not target_chars:
        return clip_id, None
    try:
        target = [_W2V_VOCAB[c] for c in target_chars]
    except KeyError:
        return clip_id, None

    a = (a16 - a16.mean()) / (a16.std() + 1e-7)
    logits = _SESS.run(None, {"input_values": a[None, :]})[0][0]
    T = logits.shape[0]
    if T <= len(target) + 2:
        return clip_id, None
    starts, ends = _ctc_viterbi(logits, target)
    frame_dur = dur_s / T

    # Per-letter spans, consuming the target sequence in order.
    letter_spans: list[list[tuple[float, float]]] = []
    pos = 0
    seen_letter_word = False
    for letters in word_letters:
        if not letters:
            letter_spans.append([])
            continue
        if seen_letter_word:
            pos += 1  # skip '|'
        seen_letter_word = True
        spans = []
        for _ in letters:
            spans.append((float(starts[pos]) * frame_dur, float(ends[pos]) * frame_dur))
            pos += 1
        letter_spans.append(spans)

    out_durs: list[float] = []
    first_word_start = None
    last_word_end = 0.0
    for wi, (w, iw) in enumerate(zip(words, ipa_words)):
        spans = letter_spans[wi]
        letters = word_letters[wi]
        w_start = spans[0][0] if spans else last_word_end
        w_end = spans[-1][1] if spans else last_word_end
        if first_word_start is None:
            first_word_start = w_start
        if wi > 0:
            out_durs.append(max(w_start - last_word_end, 0.0125))

        # Separate stress / punctuation / phoneme tokens of the IPA word.
        acts = [c for c in iw if c not in STRESS and c not in PUNCT]
        units = _parse_units(letters.lower()) if letters else []
        exp: list[str] = []
        exp_owner: list[int] = []
        for ui, (u, _li0, _li1) in enumerate(units):
            toks = _unit_tokens(u) or ["?"]
            for tok in toks:
                exp.append(tok)
                exp_owner.append(ui)
        owner = _align_tokens(exp, acts) if units else [None] * len(acts)
        if acts and not units:
            owner = [0] * len(acts)
        for j in range(len(owner)):
            if owner[j] is None:
                if j > 0 and owner[j - 1] is not None:
                    owner[j] = owner[j - 1]
                elif j + 1 < len(owner) and owner[j + 1] is not None:
                    owner[j] = owner[j + 1]
                else:
                    owner[j] = 0
        unit_to_toks: dict[int, list[int]] = {}
        for j, ui in enumerate(owner):
            if ui is not None:
                unit_to_toks.setdefault(ui, []).append(j)

        act_dur = [0.0] * len(acts)
        for ui, (_u, li0, li1) in enumerate(units):
            t0, t1 = spans[li0][0], spans[li1 - 1][1]
            span_d = max(t1 - t0, 0.0125)
            js = unit_to_toks.get(ui, [])
            if not js:
                continue
            if len(js) == 1:
                weights = [1.0]
            elif len(js) == 2 and acts[js[1]] == "ː":
                weights = [0.68, 0.32]
            elif len(js) == 2 and acts[js[0]] in ("t", "d") and acts[js[1]] in ("s", "ʃ", "z", "ʒ"):
                weights = [0.45, 0.55]
            else:
                weights = [1.0 / len(js)] * len(js)
            total_w = sum(weights)
            for j, wt in zip(js, weights):
                act_dur[j] = span_d * wt / total_w

        k = 0
        for c in iw:
            if c in STRESS:
                out_durs.append(0.0125)
            elif c in PUNCT:
                out_durs.append(0.025)
            else:
                out_durs.append(act_dur[k] if k < len(act_dur) else 0.0125)
                k += 1
        last_word_end = max(last_word_end, w_end)

    if first_word_start is None:
        return clip_id, None
    durs = [max(first_word_start, 0.0125)] + out_durs + [max(dur_s - last_word_end, 0.0125)]
    if len(durs) != len(ref_ids):
        return clip_id, None
    return clip_id, durs


def _init_worker(model_path: str, w2v_vocab_path: str, threads: int):
    global _SESS, _W2V_VOCAB, _THREADS
    import onnxruntime as ort

    so = ort.SessionOptions()
    so.intra_op_num_threads = int(threads)
    so.inter_op_num_threads = 1
    _SESS = ort.InferenceSession(model_path, sess_options=so, providers=["CPUExecutionProvider"])
    _W2V_VOCAB = _load_w2v_vocab(Path(w2v_vocab_path))
    _THREADS = threads
    _get_chotu()


def _resolve_w2v(args) -> tuple[Path, Path]:
    if args.w2v_onnx and args.w2v_vocab:
        return Path(args.w2v_onnx), Path(args.w2v_vocab)
    from huggingface_hub import hf_hub_download

    model_path = args.w2v_onnx or hf_hub_download(
        W2V_REPO, W2V_MODEL_FILE, local_dir="outputs/w2v_hu"
    )
    vocab_path = args.w2v_vocab or hf_hub_download(
        W2V_REPO, W2V_VOCAB_FILE, local_dir="outputs/w2v_hu"
    )
    return Path(model_path), Path(vocab_path)


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Prepare CSS10 Hungarian for Chotu-TTS training")
    ap.add_argument("--parquet", nargs="+", required=True, help="CSS10 parquet shard(s)")
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--limit", type=int, default=0, help="Max clips to prepare in total (0 = all)")
    ap.add_argument("--offset", type=int, default=0, help="Skip this many rows first")
    ap.add_argument("--voice", default="hu_css10")
    ap.add_argument("--spk-id", type=int, default=0, help="Speaker index stored in the manifest")
    ap.add_argument("--min-dur", type=float, default=1.5)
    ap.add_argument("--max-dur", type=float, default=14.0)
    ap.add_argument("--resume", action="store_true", help="Skip clip ids already in manifest.jsonl")
    ap.add_argument("--workers", type=int, default=1, help="Parallel alignment workers")
    ap.add_argument("--threads", type=int, default=0, help="ONNX threads per worker (0 = auto)")
    ap.add_argument("--w2v-onnx", default=None, help="Local wav2vec2 Hungarian int8 ONNX path")
    ap.add_argument("--w2v-vocab", default=None, help="Local wav2vec2 vocab.json path")
    args = ap.parse_args(argv)

    from chotu_tts.cli.textnorm import text_to_phoneme_ids

    out_dir = Path(args.out_dir)
    wav_dir = out_dir / "wavs"
    wav_dir.mkdir(parents=True, exist_ok=True)
    manifest_path = out_dir / "manifest.jsonl"

    done_ids: set[str] = set()
    if args.resume and manifest_path.exists():
        for line in manifest_path.read_text(encoding="utf-8").splitlines():
            if line.strip():
                try:
                    done_ids.add(str(json.loads(line)["id"]))
                except Exception:
                    pass
        print(f"[resume] {len(done_ids)} clips already prepared", flush=True)

    from chotu_tts.cli.hub import get_vocab_path
    from chotu_tts.cli.textnorm import _get_g2p, _load_vocab

    vocab = _load_vocab(str(get_vocab_path()))
    inv_vocab = {v: k for k, v in vocab.items()}
    g2p = _get_g2p("hu")

    parquet_files = [Path(p) for p in args.parquet]
    total_rows = sum(pq.ParquetFile(p).metadata.num_rows for p in parquet_files)
    print(
        f"[prep] {len(parquet_files)} parquet file(s), {total_rows} rows; "
        f"limit={args.limit} offset={args.offset} aligner=w2v",
        flush=True,
    )

    w2v_model, w2v_vocab = _resolve_w2v(args)

    tasks: list[tuple[str, str, str, str]] = []
    records: dict[str, dict] = {}
    seen = skipped = 0
    t0 = time.perf_counter()

    def iter_rows():
        for pf_path in parquet_files:
            pf = pq.ParquetFile(pf_path)
            for batch in pf.iter_batches(batch_size=1):
                for row in batch.to_pylist():
                    yield row

    for row in iter_rows():
        if seen < args.offset:
            seen += 1
            continue
        if args.limit and len(tasks) >= args.limit:
            break
        seen += 1
        clip_id = str(row["id"])
        if clip_id in done_ids:
            continue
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
        words = [w for w in text.split() if any(ch.isalpha() for ch in w)]
        ipa_words = g2p(" ".join(text.split())).split(" ")
        if len(words) != len(ipa_words):
            skipped += 1
            continue
        ref_ids = text_to_phoneme_ids(
            " ".join(text.split()), get_vocab_path(), args.voice, lang="hu"
        )
        ref_chars = [inv_vocab[i] for i in ref_ids[1:-1]]
        if "".join(ref_chars).replace(" ", "") != "".join(ipa_words).replace(" ", ""):
            skipped += 1
            continue

        wav24 = resample_poly(wav, SR_OUT, sr).astype(np.float32)
        wav_path = wav_dir / f"{clip_id}.wav"
        sf.write(str(wav_path), np.clip(wav24, -1.0, 1.0), SR_OUT, subtype="PCM_16")
        rec = {
            "id": clip_id,
            "text": " ".join(text.split()),
            "audio_path": f"wavs/{clip_id}.wav",
            "voice": args.voice,
            "spk_id": args.spk_id,
            "lang": "hu",
            "duration_s": round(dur, 3),
        }
        records[clip_id] = rec
        tasks.append((clip_id, str(wav_path), rec["text"], args.voice))
        if len(tasks) % 100 == 0:
            print(f"[prep] staged {len(tasks)} clips ({skipped} skipped)", flush=True)

    print(f"[prep] staged {len(tasks)} clips ({skipped} skipped) in {time.perf_counter()-t0:.1f}s", flush=True)
    if not tasks:
        print("[done] nothing new to align", flush=True)
        return 0

    threads = args.threads or (1 if args.workers > 1 else 4)
    t1 = time.perf_counter()
    mode = "a" if args.resume and manifest_path.exists() else "w"
    written = 0
    with manifest_path.open(mode, encoding="utf-8") as mf:
        if args.workers > 1:
            ctx = mp.get_context("spawn")
            with ctx.Pool(
                processes=args.workers,
                initializer=_init_worker,
                initargs=(str(w2v_model), str(w2v_vocab), threads),
            ) as pool:
                it = pool.imap_unordered(_align_task, tasks, chunksize=1)
                for clip_id, durs in it:
                    if durs is None:
                        skipped += 1
                    else:
                        rec = records[clip_id]
                        rec["durations"] = [{"dur": round(float(d), 5)} for d in durs]
                        mf.write(json.dumps(rec, ensure_ascii=False) + "\n")
                        written += 1
                    if written and written % 25 == 0:
                        el = time.perf_counter() - t1
                        print(
                            f"[align] {written} clips ({skipped} skipped) elapsed={el:.1f}s "
                            f"({el / written:.2f}s/clip wall)",
                            flush=True,
                        )
        else:
            _init_worker(str(w2v_model), str(w2v_vocab), threads)
            for task in tasks:
                clip_id, durs = _align_task(task)
                if durs is None:
                    skipped += 1
                else:
                    rec = records[clip_id]
                    rec["durations"] = [{"dur": round(float(d), 5)} for d in durs]
                    mf.write(json.dumps(rec, ensure_ascii=False) + "\n")
                    written += 1
                if written and written % 10 == 0:
                    el = time.perf_counter() - t1
                    print(
                        f"[align] {written} clips ({skipped} skipped) elapsed={el:.1f}s "
                        f"({el / written:.2f}s/clip)",
                        flush=True,
                    )

    print(
        f"[done] wrote {written} clips ({skipped} skipped) -> {manifest_path} "
        f"in {time.perf_counter()-t1:.1f}s",
        flush=True,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
