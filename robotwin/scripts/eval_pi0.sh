#!/usr/bin/env bash
set -euo pipefail

ROOT=/root/rivermind-data
PROJECT="$ROOT/geoforesight/robotwin"
PI0="$PROJECT/third_party/RoboTwin/policy/pi0"
TASK_NAME="${1:-beat_block_hammer}"
TASK_CONFIG="${2:-demo_clean}"
TRAIN_CONFIG_NAME="${3:-pi0_base_aloha_robotwin_full}"
MODEL_NAME="${4:-demo_clean}"
SEED="${5:-0}"
GPU_ID="${6:-0}"
CHECKPOINT="$PI0/checkpoints/$TRAIN_CONFIG_NAME/$MODEL_NAME/30000"

if [[ ! -x "$PI0/.venv/bin/python" ]]; then
  echo "Missing $PI0/.venv; run scripts/prepare_env.sh first" >&2
  exit 1
fi
if [[ ! -d "$CHECKPOINT/params" ]]; then
  echo "Missing checkpoint: $CHECKPOINT; run scripts/download_pi0_assets.py first" >&2
  exit 1
fi

export HOME="$ROOT/home"
export XDG_CACHE_HOME="$ROOT/cache/xdg"
export HF_HOME="$ROOT/hf_cache"
export HF_HUB_CACHE="$ROOT/hf_cache/hub"
export TMPDIR="$ROOT/tmp"
export XLA_PYTHON_CLIENT_PREALLOCATE=false
cd "$PI0"
bash eval.sh "$TASK_NAME" "$TASK_CONFIG" "$TRAIN_CONFIG_NAME" "$MODEL_NAME" "$SEED" "$GPU_ID"
