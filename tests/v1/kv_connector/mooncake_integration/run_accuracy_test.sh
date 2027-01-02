#!/bin/bash
set -xe

# Parse command line arguments
ATTENTION_BACKEND=""  # Default to empty (use vllm default)

while [[ $# -gt 0 ]]; do
  case $1 in
    --attention-backend)
      ATTENTION_BACKEND="$2"
      shift 2
      ;;
    *)
      echo "Unknown option $1"
      echo "Usage: $0 [--attention-backend <backend>]"
      exit 1
      ;;
  esac
done

if [[ -n "$ATTENTION_BACKEND" ]]; then
  echo "Using attention backend: $ATTENTION_BACKEND"
fi
if [[ -n "$VLLM_SERVE_EXTRA_ARGS" ]]; then
  echo "vLLM serve extra args: $VLLM_SERVE_EXTRA_ARGS"
fi

# Let the proxy expire idle HTTP connections before the P/D servers close them.
export VLLM_HTTP_TIMEOUT_KEEP_ALIVE=${VLLM_HTTP_TIMEOUT_KEEP_ALIVE:-30}

# Mooncake discovers peers via its bootstrap server, so no side-channel
# or layout env vars are needed.

# Comma-separated whitelist restricting RDMA topology discovery to named HCAs.
# This default is specific to the b200-k8s CI pool. Its pods run without host
# networking, so the node's RoCE port (mlx5_12) has no network device inside
# the pod and its QPs cannot reach RTR. Pin the InfiniBand HCA mlx5_0, the one
# CI also gives NCCL and UCX. Set to a different NIC on other hardware, or to
# the empty string to discover every device.
MOONCAKE_DEVICE_NAME=${MOONCAKE_DEVICE_NAME-mlx5_0}
MOONCAKE_MODE=${MOONCAKE_MODE:-request}
case "$MOONCAKE_MODE" in
  request|layerwise) CONNECTOR=MooncakeConnector ;;
  pull) CONNECTOR=MooncakePullConnector ;;
  *) echo "Unknown MOONCAKE_MODE: $MOONCAKE_MODE" >&2; exit 1 ;;
esac

kv_config() {
  printf '{"kv_connector":"%s","kv_role":"%s","kv_load_failure_policy":"fail",' "$CONNECTOR" "$1"
  printf '"kv_connector_extra_config":{"device_name":"%s"' "$MOONCAKE_DEVICE_NAME"
  if [[ "$MOONCAKE_MODE" == "layerwise" ]]; then
    printf ',"transfer_mode":"layerwise"'
  fi
  printf '}}'
}
KV_CONFIG_P=$(kv_config kv_producer)
KV_CONFIG_D=$(kv_config kv_consumer)

# Models to run
MODEL_NAME=${MODEL_NAME:-}
if [[ -n "$MODEL_NAME" ]]; then
  MODEL="$MODEL_NAME"
else
  MODEL="Qwen/Qwen3-0.6B"
fi

# Number of prefill and decode instances to create
NUM_PREFILL_INSTANCES=${NUM_PREFILL_INSTANCES:-1} # Default to 1
NUM_DECODE_INSTANCES=${NUM_DECODE_INSTANCES:-1}   # Default to 1
PREFILLER_TP_SIZE=${PREFILLER_TP_SIZE:-1}
DECODER_TP_SIZE=${DECODER_TP_SIZE:-1}
GPU_MEMORY_UTILIZATION=${GPU_MEMORY_UTILIZATION:-0.2}
BLOCK_SIZE=${BLOCK_SIZE:-128}
# Comma-separated extra args for vllm serve (e.g. --max-model-len,2048)
VLLM_SERVE_EXTRA_ARGS=${VLLM_SERVE_EXTRA_ARGS:-}
TRANSFER_ONLY=${TRANSFER_ONLY:-0}
if [[ "$TRANSFER_ONLY" == "1" ]]; then
  export VLLM_BATCH_INVARIANT=1
  VLLM_SERVE_EXTRA_ARGS="${VLLM_SERVE_EXTRA_ARGS:+${VLLM_SERVE_EXTRA_ARGS},}--no-enable-prefix-caching"
fi
# Set to 1 to put every instance to sleep and wake it up before the eval.
SLEEP_WAKE=${SLEEP_WAKE:-0}
if [[ "$SLEEP_WAKE" == "1" ]]; then
  export VLLM_SERVER_DEV_MODE=1
  VLLM_SERVE_EXTRA_ARGS="${VLLM_SERVE_EXTRA_ARGS:+${VLLM_SERVE_EXTRA_ARGS},}--enable-sleep-mode"
fi

# Resolve the repository root from the script location instead of `.git`.
SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd -P)"
GIT_ROOT="${GIT_ROOT:-$(cd -- "${SCRIPT_DIR}/../../../.." && pwd -P)}"

SMI_BIN=$(command -v nvidia-smi || command -v rocm-smi || command -v amd-smi || echo "")

# Stop only this configuration's servers before starting the next one.
cleanup_instances() {
  local pid
  for pid in $(jobs -pr); do
    kill "$pid" || true
  done
  wait
}
trap cleanup_instances EXIT
trap 'exit 1' SIGINT SIGTERM

# Wait for the proxy's bootstrap discovery as well as engine startup.
wait_for_server() {
  local port=$1 pid=$2 deadline=$((SECONDS + 1200))
  until curl -fs --max-time 5 "localhost:${port}/health" > /dev/null; do
    if ! kill -0 "$pid" || (( SECONDS >= deadline )); then
      echo "Server on port $port failed to start" >&2
      return 1
    fi
    sleep 1
  done
}

# b200-k8s pods use host networking, so a fixed port can already be taken by
# another job on the node. Bind all the ports at once so they are distinct.
free_ports() {
  python3 - "$1" <<'EOF'
import socket
import sys

socks = [socket.socket() for _ in range(int(sys.argv[1]))]
for s in socks:
    s.bind(("", 0))
print(" ".join(str(s.getsockname()[1]) for s in socks))
EOF
}

get_num_gpus() {
  case "$(basename "$SMI_BIN")" in
    nvidia-smi) $SMI_BIN --query-gpu=name --format=csv,noheader | wc -l ;;
    rocm-smi)   $SMI_BIN -l | grep -c GPU ;;
    amd-smi)    $SMI_BIN list | grep -c "^GPU" ;;
    # works for non-cuda platforms,
    # assuming at least 1 device and
    # let system to decide which card to use
    *)          echo 1 ;;
  esac
}

# Function to run tests for a specific model
run_tests_for_model() {
  local model_name=$1
  local -A server_pids
  echo "================================"
  echo "Testing model: $model_name"
  echo "================================"

  # Proxy args: repeated --prefill URL BOOTSTRAP_PORT and --decode URL.
  PROXY_ARGS=()
  # Per prefiller: server and bootstrap. Per decoder: server. Then the proxy.
  read -r -a PORTS <<< "$(free_ports $((2 * NUM_PREFILL_INSTANCES + NUM_DECODE_INSTANCES + 1)))"
  PROXY_PORT=${PORTS[${#PORTS[@]} - 1]}

  # Start prefill instances
  for i in $(seq 0 $((NUM_PREFILL_INSTANCES-1))); do
    # Calculate GPU ID - we'll distribute across available GPUs
    GPU_ID=$((i % $(get_num_gpus)))
    NEXT_GPU=${GPU_ID}
    # If PREFILLER_TP_SIZE is more than 1
    for (( j=1; j < PREFILLER_TP_SIZE; j++ )); do
      NEXT_GPU=$(((GPU_ID + j) % $(get_num_gpus)))
      GPU_ID="${GPU_ID},${NEXT_GPU}"
    done

    PORT=${PORTS[$((2 * i))]}
    BOOTSTRAP_PORT=${PORTS[$((2 * i + 1))]}

    echo "Starting prefill instance $i on GPU $GPU_ID, port $PORT, bootstrap $BOOTSTRAP_PORT"

    BASE_CMD="CUDA_VISIBLE_DEVICES=$GPU_ID \
    VLLM_MOONCAKE_BOOTSTRAP_PORT=$BOOTSTRAP_PORT \
    vllm serve $model_name \
    --port $PORT \
    --enforce-eager \
    --block-size ${BLOCK_SIZE} \
    --gpu-memory-utilization $GPU_MEMORY_UTILIZATION \
    --tensor-parallel-size $PREFILLER_TP_SIZE \
    --kv-transfer-config '$KV_CONFIG_P'"
    if [[ -n "$VLLM_SERVE_EXTRA_ARGS" ]]; then
      IFS=',' read -r -a extra_args <<< "$VLLM_SERVE_EXTRA_ARGS"
      for arg in "${extra_args[@]}"; do
        BASE_CMD="${BASE_CMD} $arg"
      done
    fi

    # Add attention backend config if specified
    if [[ -n "$ATTENTION_BACKEND" ]]; then
      BASE_CMD="${BASE_CMD} --attention-backend=$ATTENTION_BACKEND"
    fi

    eval "$BASE_CMD &"
    server_pids[$PORT]=$!

    PROXY_ARGS+=(--prefill "http://localhost:${PORT}" "$BOOTSTRAP_PORT")
    PREFILL_PORTS+=("$PORT")
  done

  # Start decode instances
  for i in $(seq 0 $((NUM_DECODE_INSTANCES-1))); do
    # Calculate GPU ID - distribute starting from after prefill GPUs
    GPU_ID=$(((i + NEXT_GPU + 1) % $(get_num_gpus)))
    # If DECODER_TP_SIZE is more than 1
    for (( j=1; j < DECODER_TP_SIZE; j++ )); do
      NEXT_GPU=$(((GPU_ID + j) % $(get_num_gpus)))
      GPU_ID="${GPU_ID},${NEXT_GPU}"
    done
    PORT=${PORTS[$((2 * NUM_PREFILL_INSTANCES + i))]}

    echo "Starting decode instance $i on GPU $GPU_ID, port $PORT"

    BASE_CMD="CUDA_VISIBLE_DEVICES=$GPU_ID \
    vllm serve $model_name \
    --port $PORT \
    --enforce-eager \
    --block-size ${BLOCK_SIZE} \
    --gpu-memory-utilization $GPU_MEMORY_UTILIZATION \
    --tensor-parallel-size $DECODER_TP_SIZE \
    --kv-transfer-config '$KV_CONFIG_D'"
    if [[ -n "$VLLM_SERVE_EXTRA_ARGS" ]]; then
      IFS=',' read -r -a extra_args <<< "$VLLM_SERVE_EXTRA_ARGS"
      for arg in "${extra_args[@]}"; do
        BASE_CMD="${BASE_CMD} $arg"
      done
    fi

    # Add attention backend config if specified
    if [[ -n "$ATTENTION_BACKEND" ]]; then
      BASE_CMD="${BASE_CMD} --attention-backend=$ATTENTION_BACKEND"
    fi

    eval "$BASE_CMD &"
    server_pids[$PORT]=$!

    PROXY_ARGS+=(--decode "http://localhost:${PORT}")
    DECODE_PORTS+=("$PORT")
  done

  # Wait for all instances to start
  for PORT in "${PREFILL_PORTS[@]}" "${DECODE_PORTS[@]}"; do
    wait_for_server "$PORT" "${server_pids[$PORT]}"
  done

  # Start the proxy server
  echo "Starting proxy server on port $PROXY_PORT"
  python3 "${GIT_ROOT}/examples/disaggregated/mooncake_connector/mooncake_connector_proxy.py" \
    --port "$PROXY_PORT" "${PROXY_ARGS[@]}" &

  wait_for_server "$PROXY_PORT" "$!"

  SLEEP_WAKE_URLS=""
  if [[ "$SLEEP_WAKE" == "1" ]]; then
    for PORT in "${PREFILL_PORTS[@]}" "${DECODE_PORTS[@]}"; do
      SLEEP_WAKE_URLS="${SLEEP_WAKE_URLS:+${SLEEP_WAKE_URLS},}http://localhost:${PORT}"
    done
  fi

  if [[ "$TRANSFER_ONLY" == "1" ]]; then
    # The proxy sends the first request to the first P/D pair.
    TEST_MODEL=$model_name PROXY_PORT=$PROXY_PORT MOONCAKE_MODE=$MOONCAKE_MODE \
      PREFILL_PORT=${PREFILL_PORTS[0]} DECODE_PORT=${DECODE_PORTS[0]} \
      python3 -m pytest -s -x \
      "${GIT_ROOT}/tests/v1/kv_connector/mooncake_integration/test_transfer.py"
    return
  fi

  # Run lm eval for this model
  echo "Running tests for $model_name"
  TEST_MODEL=$model_name PROXY_PORT=$PROXY_PORT SLEEP_WAKE_URLS=$SLEEP_WAKE_URLS \
    python3 -m pytest -s -x \
    "${GIT_ROOT}/tests/v1/kv_connector/mooncake_integration/test_accuracy.py"
}

run_tests_for_model "$MODEL"

echo "All tests completed!"
