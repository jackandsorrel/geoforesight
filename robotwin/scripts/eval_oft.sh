#!/usr/bin/env bash
set -euo pipefail

ROOT=/root/rivermind-data
PROJECT="$ROOT/geoforesight/robotwin"
OFT="$PROJECT/third_party/RoboTwin/policy/openvla-oft"
TASK_NAME="${1:-beat_block_hammer}"
TASK_CONFIG="${2:-demo_clean}"
CHECKPOINT="${3:?Usage: eval_oft.sh TASK_NAME TASK_CONFIG CHECKPOINT [SEED] [GPU_ID] [UNNORM_KEY]}"
SEED="${4:-0}"
GPU_ID="${5:-0}"
UNNORM_KEY="${6:-robotwin_${TASK_NAME}}"
NUM_IMAGES="${NUM_IMAGES:-1}"
USE_PROPRIO="${USE_PROPRIO:-True}"

if [[ ! -f "$CHECKPOINT/model.safetensors.index.json" ]]; then
  echo "Missing OFT checkpoint: $CHECKPOINT" >&2
  exit 1
fi
export PATH="$ROOT/envs/robotwin-oft/bin:$PATH"
export LD_LIBRARY_PATH="$ROOT/envs/cuda-12.1/lib:${LD_LIBRARY_PATH:-}"
export VK_ICD_FILENAMES="${VK_ICD_FILENAMES:-/etc/vulkan/icd.d/nvidia_icd.json}"
export __EGL_VENDOR_LIBRARY_FILENAMES="${__EGL_VENDOR_LIBRARY_FILENAMES:-/usr/share/glvnd/egl_vendor.d/10_nvidia.json}"
export HOME="$ROOT/home"
export HF_HOME="$ROOT/hf_cache"
export HF_HUB_CACHE="$ROOT/hf_cache/hub"
export HF_ENDPOINT="${HF_ENDPOINT:-https://hf-mirror.com}"
export XDG_CACHE_HOME="$ROOT/cache/xdg"
export TMPDIR="$ROOT/tmp"
export TOKENIZERS_PARALLELISM=false
export PYTHONPATH="$OFT:${PYTHONPATH:-}"
cd "$OFT"
bash eval.sh "$TASK_NAME" "$TASK_CONFIG" "$CHECKPOINT" "$SEED" "$GPU_ID" "$UNNORM_KEY" \
  --num_images_in_input "$NUM_IMAGES" --use_proprio "$USE_PROPRIO"
