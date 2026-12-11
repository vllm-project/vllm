#!/bin/bash
set -xe

# Parse command line arguments
KV_BUFFER_DEVICE="${KV_BUFFER_DEVICE:-}"
while [[ $# -gt 0 ]]; do
  case $1 in
    --kv_buffer_device)
      KV_BUFFER_DEVICE="$2"
      shift 2
      ;;
    *)
      echo "Unknown option $1"
      echo "Usage: $0 [--kv_buffer_device <cuda|xpu|cpu>]"
      exit 1
      ;;
  esac
done

SMI_BIN=$(command -v nvidia-smi || command -v rocm-smi || command -v amd-smi || command -v xpu-smi || echo "")
if [[ "$SMI_BIN" == *xpu-smi ]]; then
  GPU_DEVICE_VAR="ZE_AFFINITY_MASK"
  # Per-instance ZE_AFFINITY_MASK is incompatible with ze_ipc (see nixl_connector_usage.md).
  export UCX_TLS="${UCX_TLS:-^ze_ipc}"
  KV_BUFFER_DEVICE="${KV_BUFFER_DEVICE:-xpu}"
  PREFILL_GPU_ID="${PREFILL_GPU_ID:-0}"
  DECODE_GPU_ID="${DECODE_GPU_ID:-1}"
else
  GPU_DEVICE_VAR="CUDA_VISIBLE_DEVICES"
  KV_BUFFER_DEVICE="${KV_BUFFER_DEVICE:-cuda}"
  PREFILL_GPU_ID="${PREFILL_GPU_ID:-4}"  # Default GPU IDs
  DECODE_GPU_ID="${DECODE_GPU_ID:-5}"
fi

echo "Running edge case tests with kv_buffer_device=$KV_BUFFER_DEVICE (GPUs: $PREFILL_GPU_ID, $DECODE_GPU_ID)"

# Build the kv-transfer-config once
if [[ "$KV_BUFFER_DEVICE" == "cuda" ]]; then
  KV_CONFIG='{"kv_connector":"NixlConnector","kv_role":"kv_both"}'
else
  KV_CONFIG="{\"kv_connector\":\"NixlConnector\",\"kv_role\":\"kv_both\",\"kv_buffer_device\":\"$KV_BUFFER_DEVICE\"}"
fi

# Models to run
MODELS=(
    "Qwen/Qwen3-0.6B"
)

# Resolve the repository root from the script location instead of `.git`.
SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd -P)"
GIT_ROOT="${GIT_ROOT:-$(cd -- "${SCRIPT_DIR}/../../../.." && pwd -P)}"

# Trap the SIGINT signal (triggered by Ctrl+C)
trap 'kill $(jobs -pr) 2>/dev/null || true' SIGINT SIGTERM EXIT

# Waits for vLLM to start.
wait_for_server() {
  local port=$1
  timeout 1200 bash -c "
    until curl -s localhost:${port}/v1/completions > /dev/null; do
      sleep 1
    done" && return 0 || return 1
}

# Function to clean up previous instances
cleanup_instances() {
  echo "Cleaning up any running vLLM instances..."
  pkill -f "vllm serve" || true
  pkill -f "toy_proxy_server.py" || true
  sleep 2
}

# Function to run tests for a specific model
run_tests_for_model() {
  local model_name=$1
  echo "================================"
  echo "Testing model: $model_name"
  echo "================================"

  # Host-buffer transfers need matching block sizes in both test phases.
  # Start prefill instance
  PREFILL_PORT=8001

  BASE_CMD="${GPU_DEVICE_VAR}=$PREFILL_GPU_ID VLLM_NIXL_SIDE_CHANNEL_PORT=5559 vllm serve $model_name \
  --port $PREFILL_PORT \
  --enforce-eager \
  --gpu-memory-utilization 0.2 \
  --max-model-len 8192 \
  --block-size 32 \
  --kv-transfer-config '$KV_CONFIG'"

  FULL_CMD="$BASE_CMD"

  eval "$FULL_CMD &"

  # Start decode instance
  DECODE_PORT=8002

  # Build the command with or without model-specific args
  BASE_CMD="${GPU_DEVICE_VAR}=$DECODE_GPU_ID VLLM_NIXL_SIDE_CHANNEL_PORT=6000 vllm serve $model_name \
  --port $DECODE_PORT \
  --enforce-eager \
  --gpu-memory-utilization 0.2 \
  --max-model-len 8192 \
  --block-size 32 \
  --kv-transfer-config '$KV_CONFIG'"

  FULL_CMD="$BASE_CMD"

  eval "$FULL_CMD &"

  # Wait for all instances to start
  echo "Waiting for prefill instance on port $PREFILL_PORT to start..."
  wait_for_server "$PREFILL_PORT"
  echo "Waiting for decode instance on port $DECODE_PORT to start..."
  wait_for_server "$DECODE_PORT"

  # Build the command for the proxy server with all the hosts and ports
  PROXY_PORT=8192
  PROXY_CMD="python3 ${GIT_ROOT}/tests/v1/kv_connector/nixl_integration/toy_proxy_server.py --port $PROXY_PORT"
  PROXY_CMD+=" --prefiller-ports ${PREFILL_PORT}"
  PROXY_CMD+=" --decoder-ports ${DECODE_PORT}"
  # Start the proxy server
  echo "Starting proxy server with command: $PROXY_CMD"
  $PROXY_CMD &

  # Wait for the proxy to start
  sleep 5

  # Run lm eval for this model
  echo "Running tests for $model_name"
  PREFILL_PORT=$PREFILL_PORT DECODE_PORT=$DECODE_PORT PROXY_PORT=$PROXY_PORT python3 -m pytest -s -v "${GIT_ROOT}"/tests/v1/kv_connector/nixl_integration/test_edge_cases.py

  # Restart the decode instance with spec decode and a KV cache of 5 blocks
  # (1 null + 4 usable) for the async KV load admission test; its block size,
  # block count and spec token count must match test_spec_decode_admission.py.
  pkill -f "vllm serve.*--port $DECODE_PORT" || true
  sleep 2

  BASE_CMD="CUDA_VISIBLE_DEVICES=$DECODE_GPU_ID VLLM_NIXL_SIDE_CHANNEL_PORT=6000 vllm serve $model_name \
  --port $DECODE_PORT \
  --enforce-eager \
  --gpu-memory-utilization 0.2 \
  --max-model-len 128 \
  --block-size 32 \
  --num-gpu-blocks-override 5 \
  --speculative-config '{\"method\":\"ngram\",\"num_speculative_tokens\":1,\"prompt_lookup_max\":4,\"prompt_lookup_min\":2}' \
  --kv-transfer-config '$KV_CONFIG'"

  eval "$BASE_CMD &"

  echo "Waiting for spec decode instance on port $DECODE_PORT to start..."
  wait_for_server "$DECODE_PORT"

  PREFILL_PORT=$PREFILL_PORT DECODE_PORT=$DECODE_PORT python3 -m pytest -s -v "${GIT_ROOT}"/tests/v1/kv_connector/nixl_integration/test_spec_decode_admission.py

  # Clean up before running next model
  cleanup_instances
  sleep 3
}

# Run tests for each model
for model in "${MODELS[@]}"; do
  run_tests_for_model "$model"
done

echo "All tests completed!"
