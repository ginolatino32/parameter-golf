#!/usr/bin/env bash
set -euo pipefail

REPO_URL="${REPO_URL:-https://github.com/openai/parameter-golf.git}"
REPO_REF="${REPO_REF:-}"
WORKSPACE_DIR="${WORKSPACE_DIR:-/workspace}"
REPO_DIR="${REPO_DIR:-$WORKSPACE_DIR/parameter-golf}"
DATA_VARIANT="${DATA_VARIANT:-sp1024}"
TRAIN_SHARDS="${TRAIN_SHARDS:-1}"
RUN_BASELINE="${RUN_BASELINE:-0}"
RUN_FIRST_WAVE="${RUN_FIRST_WAVE:-0}"
FIRST_WAVE_MANIFEST="${FIRST_WAVE_MANIFEST:-scratch/cuda_candidates/20260324-prettt-gptq-screen/first_wave.json}"
PYTHON_BIN="${PYTHON_BIN:-python3}"
TORCHRUN_BIN="${TORCHRUN_BIN:-torchrun}"

mkdir -p "$WORKSPACE_DIR"
cd "$WORKSPACE_DIR"

if [ ! -d "$REPO_DIR/.git" ]; then
  git clone "$REPO_URL" "$REPO_DIR"
fi

cd "$REPO_DIR"

if [ -n "$REPO_REF" ]; then
  git fetch --all --tags
  git checkout "$REPO_REF"
fi

"$PYTHON_BIN" data/cached_challenge_fineweb.py --variant "$DATA_VARIANT" --train-shards "$TRAIN_SHARDS"

if [ "$RUN_BASELINE" = "1" ]; then
  RUN_ID="${RUN_ID:-baseline_sp1024}" \
  DATA_PATH="./data/datasets/fineweb10B_sp1024/" \
  TOKENIZER_PATH="./data/tokenizers/fineweb_1024_bpe.model" \
  VOCAB_SIZE=1024 \
  "$TORCHRUN_BIN" --standalone --nproc_per_node=1 train_gpt.py
fi

if [ "$RUN_FIRST_WAVE" = "1" ]; then
  "$PYTHON_BIN" tools/run_cuda_batch.py "$FIRST_WAVE_MANIFEST"
fi
