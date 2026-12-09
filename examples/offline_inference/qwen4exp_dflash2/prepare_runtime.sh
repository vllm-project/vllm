#!/usr/bin/env bash
# Install the current checkout using the vLLM CUDA source installation.
set -euo pipefail

repo=$(cd "$(dirname "$0")/../../.." && pwd)
envdir=${1:?supply a new environment directory}
if [[ -e "$envdir/pyvenv.cfg" ]]; then
    echo "Environment already exists at $envdir" >&2
    exit 2
fi
uv venv --python 3.12 "$envdir"
uv pip install --python "$envdir/bin/python" --editable "$repo" --torch-backend=auto
"$envdir/bin/vllm" download-kernels
