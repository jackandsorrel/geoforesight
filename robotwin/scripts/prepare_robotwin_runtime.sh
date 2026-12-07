#!/usr/bin/env bash
set -euo pipefail

ROOT=/root/rivermind-data
PROJECT="$ROOT/geoforesight/robotwin"
REPO="$PROJECT/third_party/RoboTwin"
ENV="$ROOT/envs/robotwin-oft"
CUDA_ENV="$ROOT/envs/cuda-12.1"
CONDA="${CONDA:-/opt/conda/bin/conda}"
export PATH="$CUDA_ENV/bin:$ENV/bin:$PATH"
export CUDA_HOME="$CUDA_ENV"
export LD_LIBRARY_PATH="$CUDA_ENV/lib:${LD_LIBRARY_PATH:-}"
export TORCH_CUDA_ARCH_LIST="${TORCH_CUDA_ARCH_LIST:-8.9}"
export MAX_JOBS="${MAX_JOBS:-1}"
export HOME="$ROOT/home"
export CONDA_PKGS_DIRS="$ROOT/cache/conda/pkgs"
export PIP_CACHE_DIR="$ROOT/cache/pip"
export TMPDIR="$ROOT/tmp"
export HF_HOME="$ROOT/hf_cache"
export HF_HUB_CACHE="$ROOT/hf_cache/hub"
export HF_ENDPOINT="${HF_ENDPOINT:-https://huggingface.co}"
export HTTPS_PROXY="${HTTPS_PROXY:-http://127.0.0.1:7890}"
export HTTP_PROXY="${HTTP_PROXY:-http://127.0.0.1:7890}"
export NO_PROXY=127.0.0.1,localhost
export VK_ICD_FILENAMES="${VK_ICD_FILENAMES:-/etc/vulkan/icd.d/nvidia_icd.json}"
export __EGL_VENDOR_LIBRARY_FILENAMES="${__EGL_VENDOR_LIBRARY_FILENAMES:-/usr/share/glvnd/egl_vendor.d/10_nvidia.json}"

cd "$REPO"
python -m pip install -r script/requirements.txt
python -m pip install \
  torch==2.2.0 torchvision==0.17.0 torchaudio==2.2.0 \
  numpy==1.24.4 tensorflow-metadata==1.17.1 protobuf==4.21.12 \
  opencv-python==4.11.0.86 diffusers==0.33.1
python -m pip install --no-deps \
  "$ROOT/cache/wheels/flash_attn-2.5.5+cu122torch2.2cxx11abiFALSE-cp310-cp310-linux_x86_64.whl"
python -m pip install "git+https://github.com/facebookresearch/pytorch3d.git@stable" --no-build-isolation

if [[ ! -d "$REPO/envs/curobo/.git" ]]; then
  git clone --branch v0.7.8 --depth 1 https://gh-proxy.com/https://github.com/NVlabs/curobo.git "$REPO/envs/curobo"
fi
if [[ ! -x "$CUDA_ENV/bin/nvcc" ]]; then
  "$CONDA" create --solver=libmamba -y -p "$CUDA_ENV" -c nvidia -c conda-forge cuda-nvcc=12.1.105 cuda-cudart-dev=12.1.105 cuda-cudart=12.1.105 cuda-version=12.1
fi
python -m pip install -e "$REPO/envs/curobo" --no-build-isolation numpy==1.24.4 scipy==1.10.1
python -m pip install warp-lang==1.12.0 setuptools==69.5.1 chardet==5.2.0
python -m pip install huggingface_hub==0.36.2 moviepy==1.0.3
python -m pip check

bash script/_download_assets.sh
