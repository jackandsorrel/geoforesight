#!/usr/bin/env bash
set -euo pipefail

ROOT=/root/rivermind-data
PROJECT="$ROOT/geoforesight/robotwin"
ENV="$ROOT/envs/robotwin-oft"
PY="$ENV/bin/python"
export HOME="$ROOT/home"
export CONDA_PKGS_DIRS="$ROOT/cache/conda-pkgs"
export PIP_CACHE_DIR="$ROOT/cache/pip"
export TMPDIR="$ROOT/tmp"
export XDG_CACHE_HOME="$ROOT/cache/xdg"

mkdir -p "$CONDA_PKGS_DIRS" "$PIP_CACHE_DIR" "$TMPDIR" "$XDG_CACHE_HOME"
if [[ ! -x "$PY" ]]; then
  conda create -p "$ENV" python=3.10.16 pip -y
fi
"$PY" -m pip install torch==2.2.0 torchvision==0.17.0 torchaudio==2.2.0 --index-url https://download.pytorch.org/whl/cu121
"$PY" -m pip install -e "$PROJECT/third_party/RoboTwin/policy/openvla-oft"
"$PY" -m pip install \
  numpy==1.24.4 tensorflow-metadata==1.17.1 protobuf==4.21.12 \
  opencv-python==4.11.0.86 diffusers==0.33.1 packaging ninja
"$PY" -m pip install --no-deps \
  "$ROOT/cache/wheels/flash_attn-2.5.5+cu122torch2.2cxx11abiFALSE-cp310-cp310-linux_x86_64.whl"
"$PY" -m pip check
