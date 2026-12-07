#!/usr/bin/env bash
set -euo pipefail

ROOT=/root/rivermind-data
PROJECT="$ROOT/geoforesight/openvla-SF"
ENV="$ROOT/envs/geoforesight"
MODE="${1:?Usage: $0 v4|v5}"
case "$MODE" in
  v4) FUTURE_MODE=single ;;
  v5) FUTURE_MODE=step ;;
  *) echo "Mode must be v4 or v5" >&2; exit 2 ;;
esac

NPROC="${NPROC:-4}"
STEPS="${STEPS:-100}"
VAL_FREQ="${VAL_FREQ:-25}"
GRAD_ACCUM="${GRAD_ACCUM:-16}"
RUN_ID="${RUN_ID:-${MODE}_spatial_dev_$(date +%Y%m%d_%H%M%S)}"
RUN_ROOT="${RUN_ROOT:-$ROOT/runs/dev}"
WANDB_MODE="${WANDB_MODE:-online}"
WANDB_PROJECT="${WANDB_PROJECT:-geoforesight-dev}"
if [[ "$WANDB_MODE" == online ]]; then
  : "${WANDB_API_KEY:?Set WANDB_API_KEY in the environment for online logging}"
  : "${WANDB_ENTITY:?Set WANDB_ENTITY in the environment for online logging}"
else
  WANDB_ENTITY="${WANDB_ENTITY:-local}"
fi

export PATH="$ENV/bin:$PATH"
export HOME="$ROOT/home"
export HF_HOME="$ROOT/hf_cache"
export HF_HUB_CACHE="$ROOT/hf_cache/hub"
export HF_ENDPOINT="${HF_ENDPOINT:-https://hf-mirror.com}"
export XDG_CACHE_HOME="$ROOT/cache/xdg"
export TORCH_HOME="$ROOT/cache/torch"
export TMPDIR="$ROOT/tmp"
export LIBERO_CONFIG_PATH="$ROOT/config/libero"
export WANDB_DIR="$ROOT/wandb"
export WANDB_CACHE_DIR="$ROOT/cache/wandb"
export WANDB_CONFIG_DIR="$ROOT/config/wandb"
export PYTHONUNBUFFERED=1
export TOKENIZERS_PARALLELISM=false

mkdir -p "$RUN_ROOT" "$ROOT/logs" "$WANDB_DIR" "$WANDB_CACHE_DIR" "$WANDB_CONFIG_DIR" "$TMPDIR"
cd "$PROJECT"

python - <<PY
import torch
count = torch.cuda.device_count()
assert count == $NPROC, f"Expected $NPROC visible GPUs, found {count}"
print(f"Visible GPUs: {count}")
PY
for path in \
  "$ROOT/models/openvla-7b/config.json" \
  "$ROOT/models/vggt_model.pt" \
  "$ROOT/data/rlds/libero_spatial_no_noops" \
  "$ROOT/data/vggt_cache/libero_spatial/rlds_index.json"; do
  test -e "$path" || { echo "Missing prerequisite: $path" >&2; exit 1; }
done

LOG="$ROOT/logs/${RUN_ID}.log"
START_TIME="$ROOT/logs/${RUN_ID}.start_time"
date +%s > "$START_TIME"
torchrun --standalone --nnodes 1 --nproc-per-node "$NPROC" vla-scripts/finetune_align.py \
  --vla_path "$ROOT/models/openvla-7b" \
  --vggt_path "$ROOT/models/vggt_model.pt" \
  --data_root_dir "$ROOT/data/rlds" \
  --dataset_name libero_spatial_no_noops \
  --run_root_dir "$RUN_ROOT" \
  --run_id_override "$RUN_ID" \
  --pooling_func bilinear --vla_layers_align 24 --vggt_layers_align -1 \
  --align_loss_type cosine --align_loss_coeff 0.5 --use_current_sf "${USE_CURRENT_SF:-False}" \
  --use_l1_regression True --use_diffusion False --use_film False \
  --use_vlm_norm True --use_vggt_pe True \
  --num_images_in_input 2 --use_proprio True \
  --batch_size "${BATCH_SIZE:-1}" --grad_accumulation_steps "$GRAD_ACCUM" \
  --shuffle_buffer_size 1000 \
  --learning_rate 5e-4 --num_steps_before_decay 100000 \
  --max_steps "$STEPS" --save_freq "$STEPS" --save_latest_checkpoint_only True \
  --merge_lora_during_training True \
  --use_val_set True --val_freq "$VAL_FREQ" --val_time_limit 120 --val_num_trajectories 8 \
  --image_aug True --lora_rank 32 --wandb_log_freq 1 \
  --future_mode "$FUTURE_MODE" --num_future_tokens 32 --action_conditioned True \
  --future_horizon 8 --align_layer_future 24 --future_loss_coeff "${FUTURE_LOSS_COEFF:-0.5}" \
  --residual_target True --change_weighting True --cache_grid 8 \
  --vggt_cache_dir "$ROOT/data/vggt_cache" \
  --wandb_entity "$WANDB_ENTITY" --wandb_project "$WANDB_PROJECT" \
  --wandb_mode "$WANDB_MODE" 2>&1 | tee "$LOG"

VERIFY_SF_ARGS=()
if [[ "${USE_CURRENT_SF:-False}" == "True" ]]; then
  VERIFY_SF_ARGS+=(--use_current_sf)
fi
python geoforesight/verify_dev.py \
  --run_dir "$RUN_ROOT/$RUN_ID" --expected_steps "$STEPS" --log "$LOG" --start_time "$START_TIME" \
  "${VERIFY_SF_ARGS[@]}"
echo "Development run passed: $RUN_ID"
