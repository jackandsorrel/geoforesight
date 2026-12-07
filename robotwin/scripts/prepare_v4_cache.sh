#!/usr/bin/env bash
set -euo pipefail

ROOT=/root/rivermind-data
PROJECT="$ROOT/geoforesight/robotwin"
SRC="$PROJECT/src/openvla_sf"
DATASET_NAME="${DATASET_NAME:-robotwin_beat_block_hammer}"
export PATH="$ROOT/envs/robotwin-oft/bin:$PATH"
export PYTHONPATH="$SRC"
export HOME="$ROOT/home"
export HF_HOME="$ROOT/hf_cache"
export TMPDIR="$ROOT/tmp"
export PYTHONUNBUFFERED=1

cd "$SRC"
python - <<'PY'
import torch
count = torch.cuda.device_count()
assert count > 0, "VGGT extraction requires a CUDA GPU"
print(f"Visible GPUs: {count}")
PY

if [[ "${MAX_EPISODES:-0}" -gt 0 ]]; then
  CUDA_VISIBLE_DEVICES="${GPU_ID:-0}" python geoforesight/extract_rlds_vggt_cache.py \
    --data_root_dir "$PROJECT/data/rlds" --dataset_name "$DATASET_NAME" \
    --vggt_ckpt "$ROOT/models/vggt_model.pt" --out_dir "$PROJECT/data/vggt_cache_smoke" \
    --grid 8 --dtype int8 --batch_size "${VGGT_BATCH_SIZE:-4}" \
    --max_episodes "$MAX_EPISODES"
  python geoforesight/verify_cache.py --cache_dir "$PROJECT/data/vggt_cache_smoke" --full --demo_reader
  exit 0
fi

pids=()
for gpu in 0 1 2 3; do
  CUDA_VISIBLE_DEVICES="$gpu" python geoforesight/extract_rlds_vggt_cache.py \
    --data_root_dir "$PROJECT/data/rlds" --dataset_name "$DATASET_NAME" \
    --vggt_ckpt "$ROOT/models/vggt_model.pt" --out_dir "$PROJECT/data/vggt_cache" \
    --grid 8 --dtype int8 --batch_size "${VGGT_BATCH_SIZE:-4}" \
    --shard "$gpu" --num_shards 4 \
    > "$PROJECT/logs/extract_robotwin_${gpu}.log" 2>&1 &
  pids+=("$!")
done
status=0
for pid in "${pids[@]}"; do
  if ! wait "$pid"; then status=1; fi
done
if [[ "$status" != 0 ]]; then
  echo "VGGT extraction failed; inspect $PROJECT/logs/extract_robotwin_*.log" >&2
  exit 1
fi
python geoforesight/extract_rlds_vggt_cache.py \
  --data_root_dir "$PROJECT/data/rlds" --dataset_name "$DATASET_NAME" \
  --vggt_ckpt "$ROOT/models/vggt_model.pt" --out_dir "$PROJECT/data/vggt_cache" --finalize_only
python geoforesight/verify_cache.py --cache_dir "$PROJECT/data/vggt_cache" --full --demo_reader \
  | tee "$PROJECT/logs/verify_robotwin_cache.log"
du -sh "$PROJECT/data/vggt_cache"
