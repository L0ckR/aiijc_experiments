#!/usr/bin/env bash
set -euo pipefail
R=/mnt/c/Users/doly2/ai_challenge_runtimes/3d_paqa
export UV_CACHE_DIR="/dev/shm/ai_challenge_paqa_uv_cache"
export UV_LINK_MODE=copy
export UV_PYTHON_INSTALL_DIR="$R/python"
export TMPDIR="/dev/shm/ai_challenge_paqa_tmp"
mkdir -p "$TMPDIR"
if [ ! -x "$R/venv/bin/python" ]; then uv venv --python 3.10 "$R/venv"; fi
uv pip install --python "$R/venv/bin/python" 'torch==2.1.0+cu118' 'torchvision==0.16.0+cu118' --index-url https://download.pytorch.org/whl/cu118
uv pip install --python "$R/venv/bin/python" 'numpy==1.26.4' 'spconv-cu118==2.3.8' 'cumm-cu118==0.7.11' 'timm==1.0.15' 'addict==2.4.0' 'einops==0.8.1' 'safetensors==0.5.3' 'omegaconf==2.3.0' 'trimesh==4.6.8' 'scipy==1.13.1' 'pandas==2.2.3' 'huggingface-hub==0.30.2'
uv pip install --python "$R/venv/bin/python" --no-deps 'https://data.pyg.org/whl/torch-2.1.0%2Bcu118/torch_scatter-2.1.2%2Bpt21cu118-cp310-cp310-linux_x86_64.whl' 'https://github.com/Dao-AILab/flash-attention/releases/download/v2.5.8/flash_attn-2.5.8%2Bcu118torch2.1cxx11abiFALSE-cp310-cp310-linux_x86_64.whl'
