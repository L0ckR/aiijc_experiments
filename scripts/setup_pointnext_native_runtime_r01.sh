#!/usr/bin/env bash
set -euo pipefail
TASK_RUNTIME=/mnt/c/Users/doly2/ai_challenge_runtimes/pointnext_native_r01
PAQA_SITE=/mnt/c/Users/doly2/ai_challenge_runtimes/3d_paqa/venv/lib/python3.10/site-packages
PAQA_PY=/mnt/c/Users/doly2/ai_challenge_runtimes/3d_paqa/venv/bin/python
[ ! -e "$TASK_RUNTIME" ]
"$PAQA_PY" -m venv --without-pip "$TASK_RUNTIME"
TASK_SITE="$TASK_RUNTIME/lib/python3.10/site-packages"
printf '%s\n' "$PAQA_SITE" > "$TASK_SITE/readonly_paqa.pth"
cp -a .venv/lib/python3.12/site-packages/torch_pointcloud "$TASK_SITE/"
cp -a .venv/lib/python3.12/site-packages/torch_pointcloud-*.dist-info "$TASK_SITE/"
UV_LINK_MODE=copy uv pip install --python "$TASK_RUNTIME/bin/python" --no-deps --link-mode copy 'https://data.pyg.org/whl/torch-2.1.0%2Bcu118/torch_cluster-1.6.3%2Bpt21cu118-cp310-cp310-linux_x86_64.whl'
CUDA_VISIBLE_DEVICES='' "$TASK_RUNTIME/bin/python" -c 'import torch,torch_cluster,torch_scatter;print(torch.__version__,torch_cluster.__version__,torch_scatter.__version__);import torch_pointcloud;print(torch_pointcloud.__version__)'
