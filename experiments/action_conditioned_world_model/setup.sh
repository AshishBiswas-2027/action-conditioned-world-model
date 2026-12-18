#!/usr/bin/env bash
set -eu
cd "$(dirname "$0")"
v=/workspace/world-model-venv
python3.12 -m venv "$v"
export PIP_NO_CACHE_DIR=1
"$v/bin/python" -m pip install --index-url https://download.pytorch.org/whl/cpu --no-deps torch==2.7.1+cpu torchvision==0.22.1+cpu
"$v/bin/python" -m pip install -r requirements.txt
mkdir -p "$v/cache/matplotlib" "$v/cache/fontconfig"
echo "import os; os.environ.update(XDG_CACHE_HOME='$v/cache', MPLCONFIGDIR='$v/cache/matplotlib')" > "$v/lib/python3.12/site-packages/world_model_mpl.pth"
"$v/bin/python" -m pip check
