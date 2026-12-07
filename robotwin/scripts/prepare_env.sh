#!/usr/bin/env bash
set -euo pipefail

ROOT=/root/rivermind-data
PROJECT="$ROOT/geoforesight/robotwin"
PI0="$PROJECT/third_party/RoboTwin/policy/pi0"
UV="$ROOT/envs/geoforesight/bin/uv"

export HOME="$ROOT/home"
export UV_CACHE_DIR="$ROOT/cache/uv"
export UV_HTTP_TIMEOUT=300
export UV_PYTHON_INSTALL_DIR="$ROOT/envs/uv-python"
export UV_PROJECT_ENVIRONMENT="$PI0/.venv"
export XDG_CACHE_HOME="$ROOT/cache/xdg"
export HF_HOME="$ROOT/hf_cache"
export HF_HUB_CACHE="$ROOT/hf_cache/hub"
export TMPDIR="$ROOT/tmp"
export GIT_LFS_SKIP_SMUDGE=1

mkdir -p "$UV_CACHE_DIR" "$UV_PYTHON_INSTALL_DIR" "$XDG_CACHE_HOME" "$TMPDIR"
if [[ ! -x "$UV" ]]; then
  "$ROOT/envs/geoforesight/bin/python" -m pip install uv
fi
cd "$PI0"
"$UV" sync

if [[ "${INSTALL_CUROBO:-0}" == 1 ]]; then
  if [[ ! -d "$PROJECT/third_party/curobo/.git" ]]; then
    git clone https://gh-proxy.com/https://github.com/NVlabs/curobo.git "$PROJECT/third_party/curobo"
  fi
  "$UV" pip install -e "$PROJECT/third_party/curobo" --no-build-isolation
fi
