#!/bin/bash
set -xe

# Parse command line arguments
KV_BUFFER_DEVICE="${KV_BUFFER_DEVICE:-}"
ATTENTION_BACKEND=""  # Default to empty (use vllm default)
CROSS_LAYERS_BLOCKS="False"

while [[ $# -gt 0 ]]; do
  case $1 in
    --kv_buffer_device)
      KV_BUFFER_DEVICE="$2"
      shift 2
      ;;
    --attention-backend)
      ATTENTION_BACKEND="$2"
      shift 2
      ;;
    --enable-cross-layers)
      CROSS_LAYERS_BLOCKS="True"
      shift 1
      ;;
    *)
      echo "Unknown option $1"
      echo "Usage: $0 [--kv_buffer_device <cuda|xpu|cpu>] [--attention-backend <backend>]"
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
else
  GPU_DEVICE_VAR="CUDA_VISIBLE_DEVICES"
  KV_BUFFER_DEVICE="${KV_BUFFER_DEVICE:-cuda}"
fi

echo "Running accuracy tests with kv_buffer_device=$KV_BUFFER_DEVICE"
if [[ -n "$ATTENTION_BACKEND" ]]; then
  echo "Using attention backend: $ATTENTION_BACKEND"
fi
if [[ -n "$VLLM_SERVE_EXTRA_ARGS" ]]; then
  echo "vLLM serve extra args: $VLLM_SERVE_EXTRA_ARGS"
fi

# Empty leaves the layout to the backends, for models that constrain it.
PREFILLER_KV_LAYOUT=${PREFILLER_KV_LAYOUT-"HND"}
DECODER_KV_LAYOUT=${DECODER_KV_LAYOUT-"HND"} # Default to HND, optional NHD
if [[ "$DECODER_KV_LAYOUT" == "NHD" ]]; then
  KV_CONFIG_HETERO_LAYOUT=',"enable_permute_local_kv":"True"'
else
  KV_CONFIG_HETERO_LAYOUT=''
fi

if [[ "$CROSS_LAYERS_BLOCKS" == "True" ]]; then
  # Cross-layer blocks are exercised via the block-outermost layout.
  PREFILLER_KV_LAYOUT="BLHNC"
  DECODER_KV_LAYOUT="BLHNC"
fi

# Connector: default pull NixlConnector; NixlPushConnector enables PP prefill.
KV_CONNECTOR=${KV_CONNECTOR:-NixlConnector}

# Optional comma-separated NIXL transport backends (e.g. "LIBFABRIC" for EFA).
# When unset, NixlConnector uses its default (UCX).
NIXL_BACKENDS=${NIXL_BACKENDS:-}
KV_CONFIG_EXTRA=""
if [[ -n "$NIXL_BACKENDS" ]]; then
  echo "Using NIXL backends: $NIXL_BACKENDS"
  BACKENDS_JSON=$(python3 -c 'import json, sys; print(json.dumps([b.strip() for b in sys.argv[1].split(",") if b.strip()]))' "$NIXL_BACKENDS")
  KV_CONFIG_EXTRA=",\"kv_connector_extra_config\":{\"backends\":${BACKENDS_JSON}}"
fi

# Build the kv-transfer-config for P and D
if [[ "$KV_BUFFER_DEVICE" == "cuda" ]]; then
  KV_CONFIG_P='{"kv_connector":"'"$KV_CONNECTOR"'","kv_role":"kv_producer"'${KV_CONFIG_HETERO_LAYOUT}${KV_CONFIG_EXTRA}'}'
  KV_CONFIG_D='{"kv_connector":"'"$KV_CONNECTOR"'","kv_role":"kv_consumer"'${KV_CONFIG_HETERO_LAYOUT}${KV_CONFIG_EXTRA}'}'
else
  KV_CONFIG_P="{\"kv_connector\":\"${KV_CONNECTOR}\",\"kv_role\":\"kv_producer\",\"kv_buffer_device\":\"${KV_BUFFER_DEVICE}\"${KV_CONFIG_HETERO_LAYOUT}${KV_CONFIG_EXTRA}}"
  KV_CONFIG_D="{\"kv_connector\":\"${KV_CONNECTOR}\",\"kv_role\":\"kv_consumer\",\"kv_buffer_device\":\"${KV_BUFFER_DEVICE}\"${KV_CONFIG_HETERO_LAYOUT}${KV_CONFIG_EXTRA}}"
fi

# Models to run
MODEL_NAMES=${MODEL_NAMES:-}
if [[ -n "$MODEL_NAMES" ]]; then
  MODELS=("$MODEL_NAMES")
else
  MODELS=(
      "Qwen/Qwen3-0.6B"
  )
fi

# Number of prefill and decode instances to create
NUM_PREFILL_INSTANCES=${NUM_PREFILL_INSTANCES:-1} # Default to 1
NUM_DECODE_INSTANCES=${NUM_DECODE_INSTANCES:-1}   # Default to 1
PREFILLER_TP_SIZE=${PREFILLER_TP_SIZE:-1}
PREFILLER_PP_SIZE=${PREFILLER_PP_SIZE:-1}
DECODER_TP_SIZE=${DECODER_TP_SIZE:-1}
GPU_MEMORY_UTILIZATION=${GPU_MEMORY_UTILIZATION:-0.2}
PREFILL_BLOCK_SIZE=${PREFILL_BLOCK_SIZE:-128}
DECODE_BLOCK_SIZE=${DECODE_BLOCK_SIZE:-128}
ENFORCE_EAGER=${ENFORCE_EAGER:-1}
# Set to 1 to give the decoder decode-only CUDA graphs without torch.compile.
DECODER_CUDAGRAPH=${DECODER_CUDAGRAPH:-0}
# Comma-separated extra args for vllm serve (e.g. --max-model-len,2048)
VLLM_SERVE_EXTRA_ARGS=${VLLM_SERVE_EXTRA_ARGS:-}
# Set to 1 to put every instance to sleep and wake it up before the eval.
SLEEP_WAKE=${SLEEP_WAKE:-0}
if [[ "$SLEEP_WAKE" == "1" ]]; then
  export VLLM_SERVER_DEV_MODE=1
  VLLM_SERVE_EXTRA_ARGS="${VLLM_SERVE_EXTRA_ARGS:+${VLLM_SERVE_EXTRA_ARGS},}--enable-sleep-mode"
fi
# Pin concurrent prefiller and non-DP decoder engines to separate internal
# port windows. DP decoder ranks retain their existing internal port selection.
PREFILLER_INTERNAL_PORT_BASE=${PREFILLER_INTERNAL_PORT_BASE:-20000}
DECODER_INTERNAL_PORT_BASE=${DECODER_INTERNAL_PORT_BASE:-30000}
INTERNAL_PORT_STRIDE=${INTERNAL_PORT_STRIDE:-100}

# Resolve the repository root from the script location instead of `.git`.
# The ROCm CI image copies `/vllm-workspace` without the Git metadata, so
# `git rev-parse --show-toplevel` is not reliable at runtime.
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

# Seconds the instances get to exit after SIGTERM before they are killed. Above
# the 30 s an API server gives its EngineCore before killing it, so a stuck
# EngineCore is still reaped by its own server.
SHUTDOWN_TIMEOUT_S=${SHUTDOWN_TIMEOUT_S:-45}
# Seconds killed processes and their GPU memory get to go away before the
# script fails instead of starting the next instances on a busy GPU.
RELEASE_TIMEOUT_S=${RELEASE_TIMEOUT_S:-120}
# The API servers and their EngineCore/worker children, which set their
# process titles to "VLLM::<name>" and no longer match "vllm serve".
VLLM_PROCESS_PATTERN="vllm serve|^${VLLM_PROCESS_NAME_PREFIX:-VLLM}::"

list_vllm_processes() {
  local pids
  pids=$(pgrep -d, -f -- "$VLLM_PROCESS_PATTERN") || return 0
  ps -o pid=,ppid=,etime=,args= -p "$pids" || true
}

# Returns 1 if vLLM processes are still running after $1 seconds.
wait_for_vllm_exit() {
  local deadline=$((SECONDS + $1))
  while pgrep -f -- "$VLLM_PROCESS_PATTERN" > /dev/null; do
    if (( SECONDS >= deadline )); then
      return 1
    fi
    sleep 1
  done
}

# Fails if a GPU still holds more than 10% of its memory after the timeout.
wait_for_gpu_memory_release() {
  if [[ "$SMI_BIN" == *rocm-smi || "$SMI_BIN" == *amd-smi ]]; then
    PYTHONPATH="${GIT_ROOT}" python3 -c "from tests.utils import wait_for_memory_to_settle; wait_for_memory_to_settle()"
  elif [[ "$SMI_BIN" == *"nvidia"* ]]; then
    local deadline=$((SECONDS + RELEASE_TIMEOUT_S))
    local usage
    while true; do
      usage=$($SMI_BIN --query-gpu=index,memory.used,memory.total \
        --format=csv,noheader,nounits)
      if awk -F', ' '$2 > $3 * 0.1 { busy = 1 } END { exit busy }' <<< "$usage"; then
        return 0
      fi
      if (( SECONDS >= deadline )); then
        echo "ERROR: GPU memory still in use ${RELEASE_TIMEOUT_S}s after the vLLM processes exited (index, used MiB, total MiB):"
        echo "$usage"
        $SMI_BIN || true
        exit 1
      fi
      sleep 1
    done
  fi
}

cleanup_instances() {
  echo "Cleaning up any running vLLM instances..."
  pkill -f "toy_proxy_server.py" || true
  pkill -TERM -f "vllm serve" || true
  if ! wait_for_vllm_exit "$SHUTDOWN_TIMEOUT_S"; then
    echo "WARNING: vLLM processes still running ${SHUTDOWN_TIMEOUT_S}s after SIGTERM, killing them:"
    list_vllm_processes
    pkill -9 -f -- "$VLLM_PROCESS_PATTERN" || true
    if ! wait_for_vllm_exit "$RELEASE_TIMEOUT_S"; then
      echo "ERROR: vLLM processes still running ${RELEASE_TIMEOUT_S}s after SIGKILL:"
      list_vllm_processes
      exit 1
    fi
  fi
  wait_for_gpu_memory_release
}

get_num_gpus() {
  case "$(basename "$SMI_BIN")" in
    nvidia-smi) $SMI_BIN --query-gpu=name --format=csv,noheader | wc -l ;;
    rocm-smi)   $SMI_BIN -l | grep -c GPU ;;
    amd-smi)    $SMI_BIN list | grep -c "^GPU" ;;
    xpu-smi)    $SMI_BIN discovery | grep -c "Device Name:" ;;
    # works for non-cuda platforms,
    # assuming at least 1 device and
    # let system to decide which card to use
    *)          echo 1 ;;
  esac
}

# Function to run tests for a specific model
run_tests_for_model() {
  local model_name=$1
  cleanup_instances
  echo "================================"
  echo "Testing model: $model_name"
  echo "================================"

  # Arrays to store all hosts and ports
  PREFILL_HOSTS=()
  PREFILL_PORTS=()
  DECODE_HOSTS=()
  DECODE_PORTS=()

  # Start prefill instances
  for i in $(seq 0 $((NUM_PREFILL_INSTANCES-1))); do
    # Calculate GPU ID - we'll distribute across available GPUs
    GPU_START=$((i % $(get_num_gpus)))
    GPU_ID=$GPU_START
    NEXT_GPU=$GPU_START
    # Reserve TP*PP GPUs for the prefiller (TP shards across PP stages).
    PREFILLER_WORLD_SIZE=$((PREFILLER_TP_SIZE * PREFILLER_PP_SIZE))
    for (( j=1; j < PREFILLER_WORLD_SIZE; j++ )); do
      NEXT_GPU=$(((GPU_START + j) % $(get_num_gpus)))
      GPU_ID="${GPU_ID},${NEXT_GPU}"
    done

    # Calculate port number (base port + instance number)
    PORT=$((8100 + i))
    # Calculate side channel port. Avoid clash with with TP workers.
    SIDE_CHANNEL_PORT=$((5559 + i))
    INTERNAL_PORT=$((PREFILLER_INTERNAL_PORT_BASE + i * INTERNAL_PORT_STRIDE))

    echo "Starting prefill instance $i on GPU $GPU_ID, port $PORT"

    # Build the command with or without model-specific args
    BASE_CMD="${GPU_DEVICE_VAR}=$GPU_ID \
    ${PREFILLER_KV_LAYOUT:+VLLM_KV_CACHE_LAYOUT=$PREFILLER_KV_LAYOUT} \
    VLLM_PORT=$INTERNAL_PORT \
    UCX_NET_DEVICES=all \
    VLLM_NIXL_SIDE_CHANNEL_PORT=$SIDE_CHANNEL_PORT \
    vllm serve $model_name \
    --port $PORT \
    --block-size ${PREFILL_BLOCK_SIZE} \
    --gpu-memory-utilization $GPU_MEMORY_UTILIZATION \
    --tensor-parallel-size $PREFILLER_TP_SIZE \
    --pipeline-parallel-size $PREFILLER_PP_SIZE \
    --kv-transfer-config '$KV_CONFIG_P'"
    if [[ "$ENFORCE_EAGER" == "1" ]]; then
      BASE_CMD="${BASE_CMD} --enforce-eager"
    fi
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

    
    FULL_CMD="$BASE_CMD"
    eval "$FULL_CMD &"

    # Store host and port for proxy configuration
    PREFILL_HOSTS+=("localhost")
    PREFILL_PORTS+=("$PORT")
  done

  # When decoders wrap onto the prefillers' GPUs, start them only after the
  # prefillers are up: an instance that profiles memory while another loads
  # weights on the same GPU counts those weights against its own budget.
  GPUS_NEEDED=$((NUM_PREFILL_INSTANCES * PREFILLER_WORLD_SIZE + NUM_DECODE_INSTANCES * DECODER_TP_SIZE))
  if (( GPUS_NEEDED > $(get_num_gpus) )); then
    for PORT in "${PREFILL_PORTS[@]}"; do
      echo "Waiting for prefill instance on port $PORT before starting decoders on shared GPUs..."
      wait_for_server "$PORT"
    done
  fi

  # Start decode instances
  for i in $(seq 0 $((NUM_DECODE_INSTANCES-1))); do
    # Calculate GPU ID - we'll distribute across available GPUs, starting from after prefill GPUs
    DECODE_START=$(((i + NEXT_GPU + 1) % $(get_num_gpus)))
    GPU_ID=$DECODE_START
    NEXT_GPU=$DECODE_START
    # If DECODER_TP_SIZE is more than 1
    for (( j=1; j < DECODER_TP_SIZE; j++ )); do
      NEXT_GPU=$(((DECODE_START + j) % $(get_num_gpus)))
      GPU_ID="${GPU_ID},${NEXT_GPU}"
    done
    # Calculate port number (base port + instance number)
    PORT=$((8200 + i))
    # Calculate side channel port
    SIDE_CHANNEL_PORT=$((5659 + i * $DECODER_TP_SIZE))
    INTERNAL_PORT=$((DECODER_INTERNAL_PORT_BASE + i * INTERNAL_PORT_STRIDE))
    # For non-DP mode, set VLLM_PORT to pin the internal port;
    # For DP mode, set VLLM_DP_MASTER_PORT instead to avoid race condition.
    if [[ -z "${DP_EP:-}" ]]; then
      DECODER_INTERNAL_PORT_ENV="VLLM_PORT=$INTERNAL_PORT"
    else
      DECODER_INTERNAL_PORT_ENV="VLLM_DP_MASTER_PORT=$INTERNAL_PORT"
    fi

    DECODER_EAGER_ARG=""
    DECODER_CUDAGRAPH_ENV=""
    if [[ "$ENFORCE_EAGER" == "1" && "$DECODER_CUDAGRAPH" == "1" ]]; then
      DECODER_CUDAGRAPH_ENV="VLLM_USE_BREAKABLE_CUDAGRAPH=1"
      DECODER_EAGER_ARG="-cc.cudagraph_mode=FULL_DECODE_ONLY"
    elif [[ "$ENFORCE_EAGER" == "1" ]]; then
      DECODER_EAGER_ARG="--enforce-eager"
    fi

    echo "Starting decode instance $i on GPU $GPU_ID, port $PORT"

    # Build the command with or without model-specific args
    BASE_CMD="${GPU_DEVICE_VAR}=$GPU_ID \
    ${DECODER_KV_LAYOUT:+VLLM_KV_CACHE_LAYOUT=$DECODER_KV_LAYOUT} \
    $DECODER_INTERNAL_PORT_ENV \
    $DECODER_CUDAGRAPH_ENV \
    UCX_NET_DEVICES=all \
    VLLM_NIXL_SIDE_CHANNEL_PORT=$SIDE_CHANNEL_PORT \
    vllm serve $model_name \
    --port $PORT \
    --block-size ${DECODE_BLOCK_SIZE} \
    --gpu-memory-utilization $GPU_MEMORY_UTILIZATION \
    --kv-transfer-config '$KV_CONFIG_D' \
    $DECODER_EAGER_ARG"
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


  # DP-EP attention mode
  if [[ -z "$DP_EP" ]]; then
    BASE_CMD="${BASE_CMD} --tensor-parallel-size $DECODER_TP_SIZE"
  else
    echo "DP-EP Attention enabled, deploying with dp=DECODER_TP_SIZE and tp=1"
    BASE_CMD="${BASE_CMD} --data-parallel-size $DECODER_TP_SIZE \
    --tensor-parallel-size 1 --enable-expert-parallel"
  fi

    FULL_CMD="$BASE_CMD"

    eval "$FULL_CMD &"

    # Store host and port for proxy configuration
    DECODE_HOSTS+=("localhost")
    DECODE_PORTS+=("$PORT")
  done

  # Wait for all instances to start
  for PORT in "${PREFILL_PORTS[@]}"; do
    echo "Waiting for prefill instance on port $PORT to start..."
    wait_for_server "$PORT"
  done

  for PORT in "${DECODE_PORTS[@]}"; do
    echo "Waiting for decode instance on port $PORT to start..."
    wait_for_server "$PORT"
  done

  # Build the command for the proxy server with all the hosts and ports
  PROXY_CMD="python3 ${GIT_ROOT}/tests/v1/kv_connector/nixl_integration/toy_proxy_server.py --port 8192"

  # Add all prefill hosts and ports
  PROXY_CMD+=" --prefiller-hosts ${PREFILL_HOSTS[*]}"
  PROXY_CMD+=" --prefiller-ports ${PREFILL_PORTS[*]}"

  # Add all decode hosts and ports
  PROXY_CMD+=" --decoder-hosts ${DECODE_HOSTS[*]}"
  PROXY_CMD+=" --decoder-ports ${DECODE_PORTS[*]}"

  # Start the proxy server
  echo "Starting proxy server with command: $PROXY_CMD"
  $PROXY_CMD &

  # Wait for the proxy to start
  sleep 5

  SLEEP_WAKE_URLS=""
  if [[ "$SLEEP_WAKE" == "1" ]]; then
    for PORT in "${PREFILL_PORTS[@]}" "${DECODE_PORTS[@]}"; do
      SLEEP_WAKE_URLS="${SLEEP_WAKE_URLS:+${SLEEP_WAKE_URLS},}http://localhost:${PORT}"
    done
  fi

  # Run lm eval for this model
  echo "Running tests for $model_name"
  TEST_MODEL=$model_name SLEEP_WAKE_URLS=$SLEEP_WAKE_URLS \
    python3 -m pytest -s -x "${GIT_ROOT}"/tests/v1/kv_connector/nixl_integration/test_accuracy.py

  # Clean up before running next model
  cleanup_instances
}

# Run tests for each model
for model in "${MODELS[@]}"; do
  run_tests_for_model "$model"
done

echo "All tests completed!"
