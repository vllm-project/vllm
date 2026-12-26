#!/bin/bash
# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

set -euo pipefail

if [ -z "${CUDA_VERSION:-}" ]; then
    exit 0
fi

# TODO: Pin to ai-dynamo/kvcr once the SSD Pooling PR merges, or the PyPI wheel.
uv pip install --system \
    "kvcr @ git+https://github.com/ofer/kvcr.git@4569fbfd0a5f8e918f7ee3aef46646fd26569618"

# Keep only the NIXL wheel matching the CI image's CUDA runtime.
NIXL_VERSION=$(uv pip show --system nixl | sed -n 's/^Version: //p')
uv pip uninstall --system nixl-cu12 nixl-cu13
uv pip install --system --no-deps "nixl-cu${CUDA_VERSION%%.*}==${NIXL_VERSION}"
