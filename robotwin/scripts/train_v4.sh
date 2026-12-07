#!/usr/bin/env bash
set -euo pipefail

ROOT=/root/rivermind-data
PROJECT="$ROOT/geoforesight/robotwin"
SRC="$PROJECT/src/openvla_sf"
DATASET_NAME="${DATASET_NAME:-robotwin_beat_block_hammer}"
STEPS="${STEPS:-100}"
RUN_ID="${RUN_ID:-v4_${DATASET_NAME}_$(date +%Y%m%d_%H%M%S)}"
export PATH="$ROOT/envs/robotwin-oft/bin:$PATH"
export PYTHONPATH="$SRC"
export HOME="$ROOT/home"
export HF_HOME="$ROOT/hf_cache"
export HF_HUB_CACHE="$ROOT/hf_cache/hub"
export HF_ENDPOINT="${HF_ENDPOINT:-https://hf-mirror.com}"
export TMPDIR="$ROOT/tmp"
export XDG_CACHE_HOME="$ROOT/cache/xdg"
export WANDB_DIR="$PROJECT/logs/wandb"
export WANDB_CACHE_DIR="$ROOT/cache/wandb"
export WANDB_CONFIG_DIR="$ROOT/config/wandb"
export TOKENIZERS_PARALLELISM=false
export PYTHONUNBUFFERED=1

cd "$SRC"
torchrun --standalone --nnodes 1 --nproc-per-node "${NPROC:-4}" vla-scripts/finetune_align.py \
  --vla_path "$ROOT/models/openvla-7b" \
  --vggt_path "$ROOT/models/vggt_model.pt" \
  --data_root_dir "$PROJECT/data/rlds" \
  --dataset_name "$DATASET_NAME" \
  --run_root_dir "$PROJECT/runs" --run_id_override "$RUN_ID" \
  --pooling_func bilinear --vla_layers_align 24 --vggt_layers_align -1 \
  --align_loss_type cosine --align_loss_coeff 0.5 --use_current_sf "${USE_CURRENT_SF:-False}" \
  --use_l1_regression True --use_diffusion False --use_film True \
  --use_vlm_norm True --use_vggt_pe True --num_images_in_input 1 --use_proprio True \
  --batch_size "${BATCH_SIZE:-1}" --grad_accumulation_steps "${GRAD_ACCUM:-2}" \
  --shuffle_buffer_size 1000 --learning_rate 5e-4 --num_steps_before_decay 100000 \
  --max_steps "$STEPS" --save_freq "$STEPS" --save_latest_checkpoint_only True \
  --merge_lora_during_training True \
  --use_val_set True --val_freq "${VAL_FREQ:-25}" --val_time_limit 120 --val_num_trajectories 8 \
  --image_aug True --lora_rank 32 --wandb_log_freq 1 \
  --future_mode single --num_future_tokens 16 --action_conditioned True \
  --future_horizon 8 --align_layer_future 24 --future_loss_coeff "${FUTURE_LOSS_COEFF:-0.25}" \
  --residual_target True --change_weighting True --cache_grid 8 \
  --vggt_cache_dir "$PROJECT/data/vggt_cache" \
  --wandb_entity "${WANDB_ENTITY:?Set WANDB_ENTITY}" \
  --wandb_project "${WANDB_PROJECT:-robotwin-geoforesight}" --wandb_mode "${WANDB_MODE:-online}"
