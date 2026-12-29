#!/usr/bin/env bash
# Fine-tune Chotu-TTS v0.3 on CSS10 Hungarian (single speaker, CC0) to get a
# Hungarian-accented model + voice.
#
# Steps:
#   1. download one CSS10 Hungarian parquet shard (skipped if it exists)
#   2. prepare 24 kHz WAVs + approx. phoneme durations (data/prepare_css10_hu.py)
#   3. extract 80 Hz features (data/extract_features.py)
#   4. fine-tune stage 3 from the released v0.3 checkpoint (training/train_vocoder.py)
#
# Env overrides: PY, DATA_PARQUET, WORK_DIR, RUN_DIR, LIMIT, STEPS, CROP,
#                BATCH, THREADS, ASR_MODEL, RESUME (checkpoint to continue from)
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT"

PY="${PY:-python}"
DATA_PARQUET="${DATA_PARQUET:-outputs/css10/train-00000.parquet}"
WORK_DIR="${WORK_DIR:-outputs/css10_hu}"
RUN_DIR="${RUN_DIR:-outputs/runs/hu_css10}"
LIMIT="${LIMIT:-200}"
STEPS="${STEPS:-500}"
CROP="${CROP:-64}"
BATCH="${BATCH:-1}"
THREADS="${THREADS:-2}"
ASR_MODEL="${ASR_MODEL:-base}"

if [ ! -f "$DATA_PARQUET" ]; then
  mkdir -p "$(dirname "$DATA_PARQUET")"
  curl -L --fail -o "$DATA_PARQUET" \
    "https://huggingface.co/datasets/KTH/hungarian-single-speaker-tts/resolve/main/data/train-00000-of-00007-e7de4bf2d1b4e37e.parquet"
fi

if [ ! -f "$WORK_DIR/manifest.jsonl" ]; then
  "$PY" data/prepare_css10_hu.py \
    --parquet "$DATA_PARQUET" --out-dir "$WORK_DIR" \
    --limit "$LIMIT" --asr-model "$ASR_MODEL"
fi

if [ ! -f "$WORK_DIR/manifest_with_feats.jsonl" ]; then
  "$PY" data/extract_features.py \
    --manifest "$WORK_DIR/manifest.jsonl" --out-dir "$WORK_DIR"
fi

INIT_CK="$("$PY" -c 'from chotu_tts.cli.hub import get_pt_model_path; print(get_pt_model_path())')"

RESUME_ARGS=()
if [ -n "${RESUME:-}" ]; then
  RESUME_ARGS=(--resume "$RESUME")
fi

PYTHONPATH="$ROOT:$ROOT/src${PYTHONPATH:+:$PYTHONPATH}" "$PY" training/train_vocoder.py \
  --manifest "$WORK_DIR/manifest_with_feats.jsonl" \
  --out-dir "$RUN_DIR" \
  --stage 3 --steps "$STEPS" \
  --batch-size "$BATCH" --crop-frames "$CROP" \
  --disc-size small --threads "$THREADS" --device cpu \
  --init-predictor "$INIT_CK" --init-ckpt "$INIT_CK" \
  "${RESUME_ARGS[@]}" \
  --save-every 100 --log-every 10 --eval-every 100
