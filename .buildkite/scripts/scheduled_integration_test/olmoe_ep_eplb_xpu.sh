#!/usr/bin/env bash
set -euxo pipefail

# args: [THRESHOLD] [NUM_QUESTIONS] [START_PORT]
THRESHOLD=${1:-0.5}
NUM_Q=${2:-200}
PORT=${3:-8060}
OUT_DIR=${OUT_DIR:-/tmp/vllm-scheduled}
mkdir -p "${OUT_DIR}"

wait_for_server() {
  local port=$1
  timeout "${VLLM_ENGINE_READY_TIMEOUT_S:-900}" bash -c '
    until curl -sf "http://127.0.0.1:'"$port"'/health" > /dev/null; do
      sleep 1
    done'
}

MODEL="allenai/OLMoE-1B-7B-0125-Instruct"

cleanup() {
  if [[ -n "${SERVER_PID:-}" ]] && kill -0 "${SERVER_PID}" 2>/dev/null; then
    kill "${SERVER_PID}" 2>/dev/null || true
    for _ in {1..20}; do
      kill -0 "${SERVER_PID}" 2>/dev/null || break
      sleep 0.5
    done
    kill -9 "${SERVER_PID}" 2>/dev/null || true
  fi
}
trap cleanup EXIT

# EPLB with the XCCL P2P communicator and synchronous rearrangement.
NAME=eplb
vllm serve "$MODEL" \
  --enforce-eager \
  --data-parallel-size 4 \
  --enable-expert-parallel \
  --enable-eplb \
  --eplb-config '{"use_async": false, "communicator": "torch_xccl", "step_interval": 100, "window_size": 50}' \
  --max-model-len 4096 \
  --gpu-memory-utilization 0.85 \
  --port "$PORT" &
SERVER_PID=$!
wait_for_server "$PORT"

OUT="${OUT_DIR}/olmoe_${NAME}.json"
python3 tests/evals/gsm8k/gsm8k_eval.py --host http://127.0.0.1 --port "$PORT" --num-questions "${NUM_Q}" --save-results "${OUT}"
python3 - <<PY
import json; acc=json.load(open('${OUT}'))['accuracy']
print(f"${MODEL} ${NAME}: accuracy {acc:.3f}")
assert acc >= ${THRESHOLD}, f"${MODEL} ${NAME} accuracy {acc}"
PY

cleanup
SERVER_PID=
