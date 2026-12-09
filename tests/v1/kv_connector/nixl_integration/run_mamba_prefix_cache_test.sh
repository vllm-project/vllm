#!/bin/bash
set -xe

# E2E test: Mamba hybrid prefix cache hits in PD disaggregation.
# Spins up a 1P1D setup with a Mamba hybrid model and verifies
# repeated prompts yield non-zero D-side prefix cache hits.

PREFILL_GPU_ID=${PREFILL_GPU_ID:-0}
DECODE_GPU_ID=${DECODE_GPU_ID:-1}
MODEL=${MODEL:-"ibm-granite/granite-4.0-h-tiny"}
GPU_MEMORY_UTILIZATION=${GPU_MEMORY_UTILIZATION:-0.8}
VLLM_SERVE_EXTRA_ARGS=${VLLM_SERVE_EXTRA_ARGS:-}

# ── Detect platform (CUDA vs XPU) ──────────────────────────────────

# tail: vLLM logs go to stdout by default.
GPU_PLATFORM=$(python3 -c 'from vllm.platforms import current_platform; print(current_platform.device_type)' | tail -n1)
if [[ -z "$GPU_PLATFORM" ]]; then
  echo "Failed to detect vLLM platform" >&2
  exit 1
fi

if [[ "$GPU_PLATFORM" == "xpu" ]]; then
  GPU_DEVICE_VAR="ZE_AFFINITY_MASK"
  # Per-instance ZE_AFFINITY_MASK is incompatible with ze_ipc (see nixl_connector_usage.md).
  export UCX_TLS="${UCX_TLS:-^ze_ipc}"
  ATTENTION_BACKEND=${ATTENTION_BACKEND:-FLASH_ATTN}
  # GPU IDs index into the CI-assigned mask so we stay on allocated devices.
  if [[ -n "${ZE_AFFINITY_MASK:-}" ]]; then
    IFS=',' read -r -a AVAILABLE_DEVICES <<< "${ZE_AFFINITY_MASK}"
    PREFILL_GPU_ID=${AVAILABLE_DEVICES[$PREFILL_GPU_ID]}
    DECODE_GPU_ID=${AVAILABLE_DEVICES[$DECODE_GPU_ID]}
  fi
else
  GPU_DEVICE_VAR="CUDA_VISIBLE_DEVICES"
  ATTENTION_BACKEND=${ATTENTION_BACKEND:-FLASHINFER}
fi
echo "Detected GPU platform: ${GPU_PLATFORM} (using ${GPU_DEVICE_VAR})"

echo "Running Mamba prefix cache test (GPUs: P=$PREFILL_GPU_ID, D=$DECODE_GPU_ID, model=$MODEL, backend=$ATTENTION_BACKEND)"

# Resolve repository root
SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd -P)"
# shellcheck source=pd_nodes.sh
source "${SCRIPT_DIR}/pd_nodes.sh"

KV_CONFIG='{"kv_connector":"NixlConnector","kv_role":"kv_both"'$(nixl_extra_config)'}'
GIT_ROOT="${GIT_ROOT:-$(cd -- "${SCRIPT_DIR}/../../../.." && pwd -P)}"

trap 'kill $(jobs -pr) 2>/dev/null' SIGINT SIGTERM EXIT

wait_for_server() {
  local port=$1
  local host=${2:-localhost}
  timeout 600 bash -c "
    until curl -s ${host}:${port}/v1/completions > /dev/null; do
      sleep 1
    done" && return 0 || return 1
}

cleanup_instances() {
  echo "Cleaning up any running vLLM instances..."
  pkill -f "vllm serve" || true
  pd_stop_remote_servers
  sleep 2
}

cleanup_instances

EXTRA_ARGS=()
if [[ -n "$VLLM_SERVE_EXTRA_ARGS" ]]; then
  IFS=',' read -r -a EXTRA_ARGS <<< "$VLLM_SERVE_EXTRA_ARGS"
fi
if [[ -n "$ATTENTION_BACKEND" ]]; then
  EXTRA_ARGS+=(--attention-backend "$ATTENTION_BACKEND")
fi

# Prints the serve command line for one instance, quoted for pd_start_server.
serve_cmd() {
  local gpu_id=$1 port=$2 side_channel_port=$3
  printf '%q ' env "${GPU_DEVICE_VAR}=${gpu_id}" \
    VLLM_SSM_CONV_STATE_LAYOUT=DS \
    VLLM_KV_CACHE_LAYOUT=HND \
    VLLM_NIXL_SIDE_CHANNEL_PORT="$side_channel_port" \
    vllm serve "$MODEL" \
    --port "$port" \
    --enforce-eager \
    --gpu-memory-utilization "$GPU_MEMORY_UTILIZATION" \
    --max-model-len 16384 \
    --block-size 128 \
    --enable-prefix-caching \
    --kv-transfer-config "$KV_CONFIG" \
    "${EXTRA_ARGS[@]}"
}

# Start prefill instance
PREFILL_PORT=8001
pd_start_server prefill "$(serve_cmd "$PREFILL_GPU_ID" "$PREFILL_PORT" 5559)"

# Start decode instance
DECODE_PORT=8002
pd_start_server decode "$(serve_cmd "$DECODE_GPU_ID" "$DECODE_PORT" 6000)"

PREFILL_HOST=$(pd_host prefill)
DECODE_HOST=$(pd_host decode)
echo "Waiting for prefill instance on port $PREFILL_PORT..."
wait_for_server "$PREFILL_PORT" "$PREFILL_HOST"
echo "Waiting for decode instance on port $DECODE_PORT..."
wait_for_server "$DECODE_PORT" "$DECODE_HOST"

# Start proxy
PROXY_PORT=8192
python3 "${GIT_ROOT}/tests/v1/kv_connector/nixl_integration/toy_proxy_server.py" \
  --port $PROXY_PORT \
  --prefiller-hosts "$PREFILL_HOST" \
  --prefiller-ports $PREFILL_PORT \
  --decoder-hosts "$DECODE_HOST" \
  --decoder-ports $DECODE_PORT &

sleep 5

echo "Running Mamba prefix cache test..."
PREFILL_HOST=$PREFILL_HOST \
PREFILL_PORT=$PREFILL_PORT \
DECODE_HOST=$DECODE_HOST \
DECODE_PORT=$DECODE_PORT \
PROXY_PORT=$PROXY_PORT \
python3 -m pytest -s -v \
  "${GIT_ROOT}/tests/v1/kv_connector/nixl_integration/test_mamba_prefix_cache.py"

echo "Mamba prefix cache test passed!"

cleanup_instances
