#!/usr/bin/env bash
set -euo pipefail

ROOT=/root/rivermind-data
PROJECT="$ROOT/geoforesight/openvla-SF"
ENV="$ROOT/envs/geoforesight"
export PATH="$ENV/bin:$PATH"
export HOME="$ROOT/home"
export HF_HOME="$ROOT/hf_cache"
export HF_HUB_CACHE="$ROOT/hf_cache/hub"
export HF_ENDPOINT="${HF_ENDPOINT:-https://hf-mirror.com}"
export LIBERO_CONFIG_PATH="$ROOT/config/libero"
export TMPDIR="$ROOT/tmp"
export XDG_CACHE_HOME="$ROOT/cache/xdg"
export TORCH_HOME="$ROOT/cache/torch"
export MUJOCO_GL="${MUJOCO_GL:-osmesa}"
export PYOPENGL_PLATFORM="${PYOPENGL_PLATFORM:-osmesa}"
export LD_LIBRARY_PATH="$ENV/sysroot/usr/lib/x86_64-linux-gnu:${LD_LIBRARY_PATH:-}"
export PYTHONUNBUFFERED=1

cd "$PROJECT"
test -d "$ROOT/data/libero/libero_spatial"
mkdir -p "$ROOT/logs" "$ROOT/data/vggt_cache"

if [[ ! -d "$ROOT/data/libero/libero_spatial_no_noops" ]]; then
  target="$ROOT/data/libero/libero_spatial_no_noops"
  shards="${REGEN_SHARDS:-10}"
  mkdir -p "$target"
  regen_pids=()
  for shard in $(seq 0 $((shards - 1))); do
    CUDA_VISIBLE_DEVICES="" MUJOCO_EGL_DEVICE_ID=$((shard % 4)) OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 \
      python experiments/robot/libero/regenerate_libero_dataset.py \
      --libero_task_suite libero_spatial \
      --libero_raw_data_dir "$ROOT/data/libero/libero_spatial" \
      --libero_target_dir "$target" \
      --task_shard "$shard" --num_task_shards "$shards" --allow_existing_target \
      > "$ROOT/logs/regenerate_spatial_shard_${shard}.log" 2>&1 &
    regen_pids+=("$!")
  done
  status=0
  for pid in "${regen_pids[@]}"; do
    if ! wait "$pid"; then status=1; fi
  done
  if [[ "$status" != 0 ]]; then
    echo "LIBERO regeneration failed; inspect $ROOT/logs/regenerate_spatial_shard_*.log" >&2
    exit 1
  fi
  touch "$target/.complete"
elif [[ ! -f "$ROOT/data/libero/libero_spatial_no_noops/.complete" ]]; then
  echo "Regenerated data directory already exists; refusing to overwrite it. Verify it before extraction." >&2
  exit 1
fi

if [[ "${REGENERATE_ONLY:-0}" == 1 ]]; then
  echo "LIBERO-Spatial regeneration completed."
  exit 0
fi

test -f "$ROOT/models/vggt_model.pt"
test -d "$ROOT/data/rlds/libero_spatial_no_noops"
python - <<'PY'
import torch
count = torch.cuda.device_count()
assert count == 4, f"Expected 4 visible GPUs, found {count}"
print(f"Visible GPUs: {count}")
PY

pids=()
for gpu in 0 1 2 3; do
  CUDA_VISIBLE_DEVICES="$gpu" MUJOCO_EGL_DEVICE_ID="$gpu" python geoforesight/extract_vggt_cache.py \
    --libero_root "$ROOT/data/libero" \
    --suites libero_spatial \
    --data_suffix _no_noops \
    --vggt_ckpt "$ROOT/models/vggt_model.pt" \
    --out_dir "$ROOT/data/vggt_cache" \
    --grid 8 --dtype int8 --batch_size "${VGGT_BATCH_SIZE:-4}" \
    --vggt_layer -1 --rotate_180 1 \
    --shard "$gpu" --num_shards 4 \
    > "$ROOT/logs/extract_spatial_${gpu}.log" 2>&1 &
  pids+=("$!")
done
status=0
for pid in "${pids[@]}"; do
  if ! wait "$pid"; then status=1; fi
done
if [[ "$status" != 0 ]]; then
  echo "VGGT extraction failed; inspect $ROOT/logs/extract_spatial_*.log" >&2
  exit 1
fi

python geoforesight/build_rlds_index.py \
  --data_root_dir "$ROOT/data/rlds" \
  --dataset_name libero_spatial_no_noops \
  --libero_root "$ROOT/data/libero" \
  --suite libero_spatial \
  --cache_dir "$ROOT/data/vggt_cache" \
  --data_suffix _no_noops --split train
python geoforesight/verify_cache.py \
  --cache_dir "$ROOT/data/vggt_cache" --full --demo_reader \
  | tee "$ROOT/logs/verify_spatial_cache.log"
du -sh "$ROOT/data/vggt_cache" "$ROOT/data/rlds" "$ROOT/data/libero"
