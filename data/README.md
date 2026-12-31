# Chotu-TTS v0.3 Data Pipeline

Scripts to build a training dataset using synthetic audio and token alignments generated with [Kokoro-82M](https://huggingface.co/hexgrad/Kokoro-82M). Code only — generated audio, features, and weights stay out of git.

## Install

```bash
uv pip install -e ".[data,torch]"
```

## Input Format

Prepare a text-only CSV with a `text` header (see [`text.example.csv`](text.example.csv), 1,000 sample rows):

```csv
text
"As of August 2015, there were 169 proposed targets for these goals."
"The first commercially viable process for producing liquid oxygen was developed in 1895."
```

## Quick Run (End-to-End)

```bash
uv run python data/run_pipeline.py \
  --input data/text.example.csv \
  --out-dir out/data \
  --voice af_heart \
  --lang-code a \
  --speed 1.0
```

Add `--dry-run` to write metadata only (no Kokoro download or audio) when testing the pipeline, or `--limit 10` for a quick smoke run.

## Step-by-Step Pipeline

### 1. Generate audio + metadata (`generate_kokoro_dataset.py`)

Uses `kokoro_batch.py` under the hood and saves WAVs + `metadata.jsonl` with per-token `start_ts` / `end_ts` timestamps.

```bash
uv run python data/generate_kokoro_dataset.py \
  --input data/text.example.csv \
  --out-dir out/data \
  --voices af_heart,af_bella,am_adam,am_michael \
  --lang-code a \
  --speed 1.0 \
  --sample-rate 24000 \
  --device auto \
  --batch-size 8 \
  --dtype fp32
```

Useful flags: `--voice` (single voice), `--voices` (comma-separated multi-voice), `--offset` / `--append` (chunked runs), `--workers`, `--io-workers`, `--limit`, `--dry-run`.

### 2. Align durations (`align_kokoro_durations.py`)

Converts/validates Kokoro token timestamps into `alignment.jsonl`.

```bash
uv run python data/align_kokoro_durations.py \
  --meta out/data/metadata.jsonl \
  --out out/data/alignment.jsonl
```

### 3. Build manifest (`build_manifest.py`)

Creates the training manifest JSONL.

```bash
uv run python data/build_manifest.py \
  --meta out/data/metadata.jsonl \
  --out out/data/manifest.jsonl
```

### 4. Extract 80 Hz acoustic features (`extract_features.py`)

Computes `mcep`, `bap`, `log_f0`, `voicing`, `energy`, phoneme `ids`, and frame `durs` using `features.py` to match the training contract in [`../training/README.md`](../training/README.md).

```bash
uv run python data/extract_features.py \
  --manifest out/data/manifest.jsonl \
  --out-dir out/data/feats \
  --workers 4 \
  --resume
```

Optional flags: `--vocab path/to/vocab.json` (defaults to v0.3 vocab from Hub), `--workers N` (parallel worker processes), `--resume` (skip already-extracted clips), `--compress` (use `np.savez_compressed`; off by default for faster writes), `--limit`.

## Hungarian (CSS10) Fine-Tuning Data

> **Status:** Hungarian support is text-to-phoneme only. Fine-tune runs on this data did not reach usable quality (see [`HUNGARIAN_FOLLOWUPS.md`](../HUNGARIAN_FOLLOWUPS.md)), and no Hungarian model or voice is released. This pipeline is experimental.

To try a Hungarian-accented model/voice, use CSS10 Hungarian from
[`KTH/hungarian-single-speaker-tts`](https://huggingface.co/datasets/KTH/hungarian-single-speaker-tts)
(CC0-1.0, ~10 h, single speaker, 7 parquet shards). CSS10 has no phoneme alignments;
`prepare_css10_hu.py` builds forced alignments with the Hungarian wav2vec2 CTC ONNX
model `XDcobra/wav2vec2-large-xlsr-53-hungarian-ONNX` (CTC Viterbi on characters,
spans mapped to uccharan IPA tokens, durations at 80 Hz frames).

```bash
bash scripts/finetune_hungarian.sh
# or step by step (all 7 shards; --resume continues an interrupted run):
python data/prepare_css10_hu.py \
  --parquet outputs/css10/train-00000.parquet outputs/css10_all/data/train-0000*.parquet \
  --out-dir outputs/css10_hu_w2v --workers 4 --threads 1 --resume \
  --w2v-onnx outputs/w2v_hu/onnx/model_int8.onnx --w2v-vocab outputs/w2v_hu/vocab.json
python data/extract_features.py --manifest outputs/css10_hu_w2v/manifest.jsonl --out-dir outputs/css10_hu_w2v --workers 4 --resume
```

`prepare_css10_hu.py` needs `uccharan`, `onnxruntime`, `numpy`, `pyarrow`, `soundfile`,
and `scipy`. The wav2vec2 ONNX model and `vocab.json` can be downloaded with
`huggingface_hub.snapshot_download` (see `scripts/finetune_hungarian.sh`).
The manifest rows carry `lang: "hu"`, `voice`, `spk_id`, `phoneme_ids`, and
`durations` (seconds per IPA token, summed into 80 Hz frames by `extract_features.py`).
`--resume` skips rows already present in `manifest.jsonl` and clips with existing
`.npz` features.

## Files

| File | Purpose |
|---|---|
| `run_pipeline.py` | Runs steps 1–4 in one command |
| `generate_kokoro_dataset.py` | Generates WAVs + metadata from CSV via Kokoro |
| `kokoro_batch.py` | Batched Kokoro synthesis helper |
| `align_kokoro_durations.py` | Builds `alignment.jsonl` from Kokoro metadata |
| `build_manifest.py` | Assembles `manifest.jsonl` |
| `extract_features.py` | Extracts `.npz` features and writes `manifest_with_feats.jsonl` |
| `prepare_css10_hu.py` | Prepares CSS10 Hungarian WAVs, Hungarian phonemes, and wav2vec2 forced-aligned durations |
| `features.py` | 80 Hz acoustic feature extraction helpers |
| `text.example.csv` | Example 1,000-line text-only CSV |

## Notes

- Do not commit generated WAVs, `.npz` features, caches, or checkpoints.
- Pass paths via CLI flags (no hardcoded local paths).
