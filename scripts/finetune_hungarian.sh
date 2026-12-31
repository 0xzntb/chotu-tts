#!/usr/bin/env bash
# Fine-tune Chotu-TTS v0.3 on CSS10 Hungarian (single speaker, CC0) to get a
# Hungarian-accented model + voice.
#
# Steps:
#   1. download one CSS10 Hungarian parquet shard (skipped if it exists)
#   2. prepare 24 kHz WAVs + forced-aligned phoneme durations
#      (data/prepare_css10_hu.py, wav2vec2 Hungarian CTC aligner)
#   3. extract 80 Hz features (data/extract_features.py)
#   4. fine-tune end-to-end from the released v0.3 checkpoint
#      (training/train_vocoder.py)
#
# Env overrides: PY, DATA_PARQUET, PARQUETS, WORK_DIR, RUN_DIR, LIMIT, STEPS,
#                CROP, BATCH, THREADS, WORKERS, W2V_DIR, RESUME (checkpoint to
#                continue from), LR_G
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT"

PY="${PY:-python}"
DATA_PARQUET="${DATA_PARQUET:-outputs/css10/train-00000.parquet}"
PARQUETS="${PARQUETS:-$DATA_PARQUET}"
WORK_DIR="${WORK_DIR:-outputs/css10_hu}"
RUN_DIR="${RUN_DIR:-outputs/runs/hu_css10}"
W2V_DIR="${W2V_DIR:-outputs/w2v_hu}"
LIMIT="${LIMIT:-}"
STEPS="${STEPS:-3000}"
CROP="${CROP:-64}"
BATCH="${BATCH:-1}"
THREADS="${THREADS:-4}"
WORKERS="${WORKERS:-4}"
LR_G="${LR_G:-3e-5}"

if [ ! -f "$DATA_PARQUET" ]; then
  mkdir -p "$(dirname "$DATA_PARQUET")"
  curl -L --fail -o "$DATA_PARQUET" \
    "https://huggingface.co/datasets/KTH/hungarian-single-speaker-tts/resolve/main/data/train-00000-of-00007-e7de4bf2d1b4e37e.parquet"
fi

if [ ! -f "$W2V_DIR/onnx/model_int8.onnx" ] || [ ! -f "$W2V_DIR/vocab.json" ]; then
  "$PY" - "$W2V_DIR" <<'PY'
import sys
from huggingface_hub import snapshot_download

snapshot_download(
    "XDcobra/wav2vec2-large-xlsr-53-hungarian-ONNX",
    local_dir=sys.argv[1],
    allow_patterns=["onnx/model_int8.onnx", "vocab.json"],
)
PY
fi

if [ ! -f "$WORK_DIR/manifest_with_feats.jsonl" ]; then
  PREP_ARGS=(
    --out-dir "$WORK_DIR"
    --workers "$WORKERS"
    --resume
    --w2v-onnx "$W2V_DIR/onnx/model_int8.onnx"
    --w2v-vocab "$W2V_DIR/vocab.json"
  )
  if [ -n "$LIMIT" ]; then
    PREP_ARGS+=(--limit "$LIMIT")
  fi
  # shellcheck disable=SC2086
  "$PY" data/prepare_css10_hu.py --parquet $PARQUETS "${PREP_ARGS[@]}"
fi

if [ ! -f "$WORK_DIR/manifest_with_feats.jsonl" ]; then
  "$PY" data/extract_features.py \
    --manifest "$WORK_DIR/manifest.jsonl" --out-dir "$WORK_DIR" \
    --workers "$WORKERS" --resume
fi

INIT_CK="${INIT_CK:-$("$PY" -c 'from chotu_tts.cli.hub import get_pt_model_path; print(get_pt_model_path())')}"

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
  --lr-g "$LR_G" --lr-voc-mult 0.05 \
  --init-predictor "$INIT_CK" --init-ckpt "$INIT_CK" \
  --w-mel 20 --w-spec 1 --w-adv 1 --w-fm 2 --w-pred 0.5 \
  --pred-dur-total-weight 3.0 --pred-mcep-weight 1.5 \
  "${RESUME_ARGS[@]}" \
  --save-every 500 --log-every 50 --eval-every 1000
