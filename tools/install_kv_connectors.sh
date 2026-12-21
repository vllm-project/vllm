#!/usr/bin/env bash
# Installs KV connectors and restores OpenTelemetry to vLLM's versions.
#
# KV connectors (e.g. LMCache) may downgrade OpenTelemetry below vLLM's
# security floors; this script keeps vLLM's versions instead (see
# requirements/test/kv_connectors_cuda.overrides and the ALLOWED_UNMET
# entries in tools/kv_connector_lock.py). --no-deps avoids re-resolving
# LMCache's intentionally-unmet OpenTelemetry requirements.
#
# Usage: install_kv_connectors.sh <requirements-dir>
set -euo pipefail

REQ_DIR="${1:?requirements directory is required}"

trap 'rm -f /tmp/kv-installed.txt /tmp/kv-constraints.txt /tmp/kv-otel-versions.txt' EXIT

CUDA_MAJOR="${CUDA_VERSION%%.*}"
CUDA_VERSION_DASH=$(echo "$CUDA_VERSION" | cut -d. -f1,2 | tr '.' '-')
CUDA_HOME=/usr/local/cuda
# lmcache requires explicit specifying CUDA_HOME
BUILD_PKGS="libcusparse-dev-${CUDA_VERSION_DASH} \
            libcublas-dev-${CUDA_VERSION_DASH} \
            libcusolver-dev-${CUDA_VERSION_DASH}"

KV_REQUIREMENTS="${REQ_DIR}/kv_connectors.txt"
if [ "${CUDA_MAJOR}" = "12" ]; then
    KV_REQUIREMENTS="${REQ_DIR}/kv_connectors_cu12.txt"
fi

# Preserve the stack used to compile vLLM when resolving optional dependencies.
uv pip freeze --system > /tmp/kv-installed.txt
grep -E '^(torch|torchaudio|torchvision|triton|cuda-bindings|cuda-python|cuda-toolkit)==' \
    /tmp/kv-installed.txt > /tmp/kv-constraints.txt
uv pip install --system -c /tmp/kv-constraints.txt -r "${KV_REQUIREMENTS}" --no-build || (
    # if the above fails, install from source
    apt-get update -y && \
    apt-get install -y --no-install-recommends --allow-change-held-packages ${BUILD_PKGS} && \
    uv pip install --system -c /tmp/kv-constraints.txt -r "${KV_REQUIREMENTS}" --no-build-isolation && \
    apt-get purge -y ${BUILD_PKGS} && \
    # clean up -dev packages, keep runtime libraries
    rm -rf /var/lib/apt/lists/*
)

# Restore OpenTelemetry to vLLM's versions. KV connectors (e.g. LMCache) may
# downgrade OpenTelemetry below vLLM's security floors; keep vLLM's versions
# instead. --no-deps avoids re-resolving LMCache's intentionally-unmet
# OpenTelemetry requirements.
grep -E '^opentelemetry==' /tmp/kv-installed.txt > /tmp/kv-otel-versions.txt 2>/dev/null || true
if [ -s /tmp/kv-otel-versions.txt ]; then
    uv pip install --system --no-deps -r /tmp/kv-otel-versions.txt
fi

# The default mooncake wheel links libcudart.so.12, so on CUDA 13 swap in the
# cuda13 variant. Uninstall first; both ship the `mooncake` package.
MOONCAKE_VERSION=$(python3 -c "import importlib.metadata as m; print(m.version('mooncake-transfer-engine'))" 2>/dev/null || true)
if [ "${CUDA_MAJOR}" = "13" ] && [ -n "${MOONCAKE_VERSION}" ]; then
    uv pip uninstall --system mooncake-transfer-engine 2>/dev/null || true
    uv pip install --system -c /tmp/kv-constraints.txt "mooncake-transfer-engine-cuda13==${MOONCAKE_VERSION}"
fi
