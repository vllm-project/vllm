#!/bin/bash

# =============================================================================
# vLLM Disaggregated Serving Script for Mooncake Connector
# =============================================================================
# This script demonstrates disaggregated prefill and decode serving using
# Mooncake Connector.
#
# Configuration can be customized via environment variables:
#   MODEL: Model to serve
#   KV_CONNECTOR: MooncakeConnector (prefiller pushes, default) or
#     MooncakePullConnector (decoder pulls). Both servers use the same connector.
#   PREFILL_GPUS: Comma-separated GPU IDs for prefill servers
#   DECODE_GPUS: Comma-separated GPU IDs for decode servers
#   PREFILL_PORTS: Comma-separated ports for prefill servers
#   BOOTSTRAP_PORTS: Bootstrap server port launched by prefill servers
#   DECODE_PORTS: Comma-separated ports for decode servers
#   PROXY_PORT: Proxy server port used to setup P/D disaggregated connection.
#   TIMEOUT_SECONDS: Server startup timeout
#   PROFILE: demo (default), few-large-descriptors, or many-small-descriptors
#   PREFILL_TP_SIZE, DECODE_TP_SIZE: Consecutive GPU IDs per server. Supply one
#     API port per server and one bootstrap port per prefiller.
#   TRANSFER_BACKEND: te or tent (demo honors Mooncake's environment default)
#   INPUT_LEN, OUTPUT_LEN, NUM_PROMPTS, REQUEST_RATE, BURSTINESS, MAX_CONCURRENCY,
#     SEED, NUM_WARMUPS: Overrides for the random serving workload
#   RESULT_DIR: Directory for server logs and detailed results (default: $PWD).
#     Use a fresh directory to retain each run.
#   REPORT_KV_BW=1: Report MiB per second of successful KV transfer time, excluding
#     warmup. Collect metrics on the prefillers for push or the decoders for pull.
#
# Run from the vLLM repository root. Set HF_TOKEN for a Hub model, or set MODEL
# to a local directory:
#   bench=examples/disaggregated/mooncake_connector/run_mooncake_connector.sh
#   bash "$bench"
#   PROFILE=few-large-descriptors TRANSFER_BACKEND=te bash "$bench"
#   PROFILE=many-small-descriptors TRANSFER_BACKEND=tent REPORT_KV_BW=1 bash "$bench"
#
# demo serves Qwen2.5-7B-Instruct on GPUs 0 -> 1 (TP1 -> TP1), with 200 requests
# of 7500/200 tokens at 2 RPS. The two Qwen3-32B profiles use GPUs 0-3 for
# prefill and GPUs 4-7 (TP4) or 4-5 (TP2) for decode. Both use BF16, block
# size 16, prefix caching off, 200 requests of 16384/32 tokens at 0.25 RPS,
# seed 7 and three warmups.
# =============================================================================

set -euo pipefail

SCRIPT_DIR=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
BENCH_HELPER="$SCRIPT_DIR/mooncake_benchmark.py"
PIDS=()

# Configuration - can be overridden via environment variables
KV_CONNECTOR=${KV_CONNECTOR:-MooncakeConnector}
PROFILE=${PROFILE:-demo}
SERVER_ARGS=()
case "$PROFILE" in
    demo)
        MODEL=${MODEL:-Qwen/Qwen2.5-7B-Instruct}
        PREFILL_GPUS=${PREFILL_GPUS:-0}
        DECODE_GPUS=${DECODE_GPUS:-1}
        PREFILL_TP_SIZE=${PREFILL_TP_SIZE:-1}
        DECODE_TP_SIZE=${DECODE_TP_SIZE:-1}
        INPUT_LEN=${INPUT_LEN:-7500}
        OUTPUT_LEN=${OUTPUT_LEN:-200}
        REQUEST_RATE=${REQUEST_RATE:-2}
        SEED=${SEED:-$(date +%s)}
        NUM_WARMUPS=${NUM_WARMUPS:-0}
        TRANSFER_BACKEND=${TRANSFER_BACKEND:-}
        ;;
    few-large-descriptors|many-small-descriptors)
        MODEL=${MODEL:-Qwen/Qwen3-32B}
        PREFILL_GPUS=${PREFILL_GPUS:-0,1,2,3}
        PREFILL_TP_SIZE=${PREFILL_TP_SIZE:-4}
        if [[ $PROFILE == few-large-descriptors ]]; then
            DECODE_GPUS=${DECODE_GPUS:-4,5,6,7}
            DECODE_TP_SIZE=${DECODE_TP_SIZE:-4}
        else
            DECODE_GPUS=${DECODE_GPUS:-4,5}
            DECODE_TP_SIZE=${DECODE_TP_SIZE:-2}
        fi
        INPUT_LEN=${INPUT_LEN:-16384}
        OUTPUT_LEN=${OUTPUT_LEN:-32}
        REQUEST_RATE=${REQUEST_RATE:-0.25}
        SEED=${SEED:-7}
        NUM_WARMUPS=${NUM_WARMUPS:-3}
        TRANSFER_BACKEND=${TRANSFER_BACKEND:-te}
        SERVER_ARGS=(--dtype bfloat16 --kv-cache-dtype auto --block-size 16 --no-enable-prefix-caching)
        ;;
    *) echo "Unknown PROFILE: $PROFILE" >&2; exit 1 ;;
esac

TIMEOUT_SECONDS=${TIMEOUT_SECONDS:-1200}
PROXY_PORT=${PROXY_PORT:-8000}
PREFILL_PORTS=${PREFILL_PORTS:-8010}
BOOTSTRAP_PORTS=${BOOTSTRAP_PORTS:-8998}
DECODE_PORTS=${DECODE_PORTS:-8020}
RESULT_DIR=${RESULT_DIR:-$PWD}
REPORT_KV_BW=${REPORT_KV_BW:-0}
NUM_PROMPTS=${NUM_PROMPTS:-200}

check_required_files() {
    local file
    for file in "$SCRIPT_DIR/mooncake_connector_proxy.py" "$BENCH_HELPER"; do
        if [[ ! -f "$file" ]]; then
            echo "Required file $file not found." >&2
            return 1
        fi
    done
}

check_hf_token() {
    if [[ -d "$MODEL" ]]; then
        return
    fi
    if [[ -z ${HF_TOKEN:-} ]]; then
        echo "HF_TOKEN is not set. Set it to your Hugging Face token or use a local MODEL directory." >&2
        return 1
    fi
    if [[ $HF_TOKEN != hf_* ]]; then
        echo "HF_TOKEN is not a valid Hugging Face token." >&2
        return 1
    fi
    echo "HF_TOKEN is set."
}

check_num_gpus() {
    local num_gpus
    num_gpus=$(nvidia-smi --query-gpu=name --format=csv,noheader | wc -l)
    if (( num_gpus < 2 )); then
        echo "You need at least 2 GPUs to run disaggregated prefill." >&2
        return 1
    fi
    echo "Found $num_gpus GPUs."
}

ensure_python_library_installed() {
    echo "Checking if $1 is installed..."
    python3 "$BENCH_HELPER" check-library "$1"
    echo "$1 is installed."
}

cleanup() {
    local pid deadline=$((SECONDS + 15))
    echo "Stopping benchmark services..."
    for pid in "${PIDS[@]}"; do kill -TERM -- "-$pid" 2>/dev/null || true; done
    # Allow workers to exit before killing any remaining process groups.
    for pid in "${PIDS[@]}"; do
        while kill -0 -- "-$pid" 2>/dev/null && (( SECONDS < deadline )); do
            sleep 1
        done
        kill -KILL -- "-$pid" 2>/dev/null || true
    done
    wait || true
}

start_server() {
    local log=$1
    shift
    printf '%q ' "$@"; echo
    setsid "$@" > "$RESULT_DIR/$log" 2>&1 &
    PIDS+=("$!")
}

wait_for_server() {
    local port=$1 deadline=$((SECONDS + TIMEOUT_SECONDS)) pid
    echo "Waiting for server on port $port..."
    until curl -fsS --max-time 2 "http://127.0.0.1:$port/health" >/dev/null 2>&1; do
        for pid in "${PIDS[@]}"; do
            if ! kill -0 "$pid" 2>/dev/null; then
                echo "Server $pid exited. See logs in $RESULT_DIR." >&2
                return 1
            fi
        done
        if (( SECONDS >= deadline )); then
            echo "Timeout waiting for server on port $port" >&2
            return 1
        fi
        sleep 1
    done
    echo "Server on port $port is ready."
}

run_benchmark() {
    local client=(vllm bench serve --port "$PROXY_PORT" --backend vllm --model "$MODEL"
        --dataset-name random --random-input-len "$INPUT_LEN" --random-output-len "$OUTPUT_LEN"
        --seed "$SEED" --save-result --result-dir "$RESULT_DIR")
    local args=(--num-prompts "$NUM_PROMPTS" --burstiness "${BURSTINESS:-100}" --request-rate "$REQUEST_RATE"
        --save-detailed --result-filename result.json)
    if [[ -n ${MAX_CONCURRENCY:-} ]]; then args+=(--max-concurrency "$MAX_CONCURRENCY"); fi

    if [[ $REPORT_KV_BW == 1 ]]; then
        # Warm up outside the measurement window with a separate cache salt.
        local warmups=$((1 + NUM_WARMUPS))
        "${client[@]}" --ready-check-timeout-sec 0 --num-prompts "$warmups" --max-concurrency 1 \
            --extra-body '{"cache_salt":"mooncake-benchmark-warmup"}' \
            --result-filename warmup.json > "$RESULT_DIR/warmup.log"
        python3 "$BENCH_HELPER" check-result "$RESULT_DIR/warmup.json" "$warmups"
        python3 "$BENCH_HELPER" before "$RESULT_DIR" "$@"
        args+=(--ready-check-timeout-sec 0)
    else
        args+=(--num-warmups "$NUM_WARMUPS")
    fi

    printf '%q ' "${client[@]}" "${args[@]}"; echo
    "${client[@]}" "${args[@]}" | tee "$RESULT_DIR/benchmark.log"
    python3 "$BENCH_HELPER" check-result "$RESULT_DIR/result.json" "$NUM_PROMPTS"
    if [[ $REPORT_KV_BW == 1 ]]; then
        python3 "$BENCH_HELPER" after "$RESULT_DIR" "$@" | tee -a "$RESULT_DIR/benchmark.log"
    fi
}

main() {
    if [[ ${1:-} == --help ]]; then
        sed -n '/^# vLLM/,/^$/{ s/^# *//p; }' "$0"
        return
    fi
    check_required_files
    check_hf_token
    check_num_gpus
    ensure_python_library_installed vllm
    local backend
    backend=$(python3 "$BENCH_HELPER" backend "$TRANSFER_BACKEND")
    if [[ $backend == te ]]; then
        ensure_python_library_installed mooncake.engine
    else
        ensure_python_library_installed mooncake.tent
    fi

    # Parse GPU and port arrays. Each API port corresponds to one TP group.
    local IFS=,   # Also joins the GPU IDs in each CUDA_VISIBLE_DEVICES group.
    local -a prefill_gpus decode_gpus prefill_ports decode_ports bootstrap_ports
    read -ra prefill_gpus <<< "$PREFILL_GPUS"
    read -ra decode_gpus <<< "$DECODE_GPUS"
    read -ra prefill_ports <<< "$PREFILL_PORTS"
    read -ra bootstrap_ports <<< "$BOOTSTRAP_PORTS"
    read -ra decode_ports <<< "$DECODE_PORTS"
    if (( PREFILL_TP_SIZE < 1 || DECODE_TP_SIZE < 1 ||
          ${#prefill_gpus[@]} != PREFILL_TP_SIZE * ${#prefill_ports[@]} ||
          ${#decode_gpus[@]} != DECODE_TP_SIZE * ${#decode_ports[@]} ||
          ${#bootstrap_ports[@]} != ${#prefill_ports[@]} )); then
        echo "Supply one API port per TP group and one bootstrap port per prefiller." >&2
        return 1
    fi

    echo "Warning: Mooncake Connector support for vLLM v1 is experimental and subject to change."
    echo
    echo "Architecture Configuration:"
    echo "Profile=$PROFILE model=$MODEL GPUs(P,D)=$PREFILL_GPUS/$DECODE_GPUS TP(P,D)=$PREFILL_TP_SIZE/$DECODE_TP_SIZE seed=$SEED"
    echo "  Connector: $KV_CONNECTOR"
    echo "Mooncake transfer backend: $backend"
    echo "  Proxy port: $PROXY_PORT"
    echo "  Timeout: ${TIMEOUT_SECONDS}s"
    echo
    echo "Launching disaggregated serving components..."
    echo "Please check the log files in $RESULT_DIR for detailed output:"
    echo "  - kv_producer-*.log: Prefill server logs"
    echo "  - kv_consumer-*.log: Decode server logs"
    echo "  - proxy.log: Proxy server log"
    mkdir -p "$RESULT_DIR"
    trap cleanup EXIT
    trap 'exit 130' INT
    trap 'exit 143' TERM USR1

    local i gpus port bootstrap_port extra_config='{}'
    local -a proxy_args=()
    if [[ -n $TRANSFER_BACKEND ]]; then extra_config="{\"transfer_engine\":\"$backend\"}"; fi

    # =============================================================================
    # Launch Prefill Servers (X Producers)
    # =============================================================================
    echo
    echo "Starting ${#prefill_ports[@]} prefill server(s)..."
    for i in "${!prefill_ports[@]}"; do
        gpus="${prefill_gpus[*]:i*PREFILL_TP_SIZE:PREFILL_TP_SIZE}"
        port=${prefill_ports[i]}
        bootstrap_port=${bootstrap_ports[i]}
        echo "  Prefill server $((i+1)): GPUs $gpus, TP $PREFILL_TP_SIZE, Port $port, Bootstrap Port $bootstrap_port"
        start_server "kv_producer-$port.log" env CUDA_VISIBLE_DEVICES="$gpus" \
            VLLM_MOONCAKE_BOOTSTRAP_PORT="$bootstrap_port" vllm serve "$MODEL" \
            --port "$port" --tensor-parallel-size "$PREFILL_TP_SIZE" "${SERVER_ARGS[@]}" \
            --kv-transfer-config "{\"kv_connector\":\"$KV_CONNECTOR\",\"kv_role\":\"kv_producer\",\"kv_connector_extra_config\":$extra_config}"
        proxy_args+=(--prefill "http://127.0.0.1:$port" "$bootstrap_port")
    done

    # =============================================================================
    # Launch Decode Servers (Y Decoders)
    # =============================================================================
    echo
    echo "Starting ${#decode_ports[@]} decode server(s)..."
    for i in "${!decode_ports[@]}"; do
        gpus="${decode_gpus[*]:i*DECODE_TP_SIZE:DECODE_TP_SIZE}"
        port=${decode_ports[i]}
        echo "  Decode server $((i+1)): GPUs $gpus, TP $DECODE_TP_SIZE, Port $port"
        start_server "kv_consumer-$port.log" env CUDA_VISIBLE_DEVICES="$gpus" \
            vllm serve "$MODEL" --port "$port" --tensor-parallel-size "$DECODE_TP_SIZE" "${SERVER_ARGS[@]}" \
            --kv-transfer-config "{\"kv_connector\":\"$KV_CONNECTOR\",\"kv_role\":\"kv_consumer\",\"kv_connector_extra_config\":$extra_config}"
        proxy_args+=(--decode "http://127.0.0.1:$port")
    done

    # =============================================================================
    # Launch Proxy Server
    # =============================================================================
    echo
    echo "Starting proxy server on port $PROXY_PORT..."
    start_server proxy.log python3 "$SCRIPT_DIR/mooncake_connector_proxy.py" "${proxy_args[@]}" --port "$PROXY_PORT"

    # =============================================================================
    # Wait for All Servers to Start
    # =============================================================================
    echo
    echo "Waiting for all servers to start..."
    for port in "${prefill_ports[@]}" "${decode_ports[@]}" "$PROXY_PORT"; do
        wait_for_server "$port"
    done

    # =============================================================================
    # Run Benchmark
    # =============================================================================
    echo
    echo "All servers are up. Starting benchmark..."
    if [[ $KV_CONNECTOR == MooncakePullConnector ]]; then
        run_benchmark "${decode_ports[@]}"
    else
        run_benchmark "${prefill_ports[@]}"
    fi
    echo "Benchmarking done. Cleaning up..."
}

main "$@"
