#!/usr/bin/env bash
set -euo pipefail
TASK_REPO_ROOT="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"
TASK_DATA_ROOT="${PIXART_DATA_ROOT:-/data/generative-model-final-project}"
TASK_PYTHON="${PYTHON_BIN:-python3}"
"$TASK_PYTHON" -c 'import sys; sys.path.insert(0, sys.argv[1]); from project_paths import data_root; data_root(sys.argv[2], min_free_gib=20)' "$TASK_REPO_ROOT/scripts" "$TASK_DATA_ROOT"
export TMPDIR="$TASK_DATA_ROOT/tmp"
export PIP_CACHE_DIR="$TASK_DATA_ROOT/cache/pip"
export HF_HOME="$TASK_DATA_ROOT/cache/huggingface"
export XDG_CACHE_HOME="$TASK_DATA_ROOT/cache/xdg"
TASK_ENV="$TASK_DATA_ROOT/envs/pixart"
if [[ ! -x "$TASK_ENV/bin/python" ]]; then
    "$TASK_PYTHON" -m venv "$TASK_ENV"
fi
"$TASK_ENV/bin/python" -m pip install torch==2.8.0 torchvision==0.23.0 --index-url https://download.pytorch.org/whl/cu128
"$TASK_ENV/bin/python" -m pip install -r "$TASK_REPO_ROOT/requirements.txt"
"$TASK_ENV/bin/python" -c 'import torch; assert torch.cuda.is_available(); print(torch.__version__, torch.cuda.get_device_name(0))'
