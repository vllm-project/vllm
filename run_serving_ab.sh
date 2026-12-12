#!/usr/bin/env bash
# SPDX-License-Identifier: Apache-2.0
# Online serving A/B: native LRU vs 2Q vs ARC at fixed concurrency.
#
# Restarts the server per policy because the policy is chosen at BlockPool
# construction time (environment variable), then runs `vllm bench serve`
# against it. With VLLM_KV_EVICTION_PROFILE=1 the server dumps one
# "POLICY_PROFILE {...}" JSON line to stderr at shutdown, which is the
# system-level measurement of the policy layer's CPU cost per scheduler step.
#
# Usage: ./run_serving_ab.sh [concurrency ...]
set -uo pipefail
cd "$(dirname "$0")"

VENV=${VENV:-/home/jhb/vllm-opt/.venv}
MODEL=${MODEL:-/home/jhb/huggingface/Qwen3-0.6B}
PORT=${PORT:-8000}
OUT=${OUT:-benchmarks/kv_cache_eviction/results/serving}
CONCS=${*:-32 64}
NUM_PROMPTS=${NUM_PROMPTS:-256}

export PYTHONPATH="$PWD"
export HF_HUB_OFFLINE=1
mkdir -p "$OUT"

wait_health() {
  for _ in $(seq 1 120); do
    if curl -sf "http://127.0.0.1:${PORT}/health" > /dev/null 2>&1; then
      return 0
    fi
    sleep 2
  done
  return 1
}

for policy in native 2q arc; do
  if [ "$policy" = "native" ]; then
    unset VLLM_KV_EVICTION_POLICY
    unset VLLM_KV_EVICTION_PROFILE
  else
    export VLLM_KV_EVICTION_POLICY="$policy"
    export VLLM_KV_EVICTION_PROFILE=1
  fi

  LOG="$OUT/serve_${policy}.log"
  echo "=== starting $policy server -> $LOG"
  "$VENV/bin/vllm" serve "$MODEL" --served-model-name qwen3 \
    --max-model-len 2048 --enforce-eager --gpu-memory-utilization 0.55 \
    --port "$PORT" > "$LOG" 2>&1 &
  SERVER_PID=$!

  if ! wait_health; then
    echo "!!! $policy server failed to become healthy"
    tail -30 "$LOG"
    kill "$SERVER_PID" 2>/dev/null
    continue
  fi

  for conc in $CONCS; do
    TAG="serving_${policy}_c${conc}"
    echo "--- $TAG"
    "$VENV/bin/vllm" bench serve --backend openai --host 127.0.0.1 --port "$PORT" \
      --model "$MODEL" --served-model-name qwen3 \
      --dataset-name random --random-input-len 256 --random-prefix-len 128 \
      --random-output-len 32 --num-prompts "$NUM_PROMPTS" \
      --max-concurrency "$conc" --request-rate inf --ignore-eos \
      --save-result --result-dir "$OUT" --result-filename "${TAG}.json" \
      > "$OUT/${TAG}.txt" 2>&1
    tail -12 "$OUT/${TAG}.txt"
  done

  kill -TERM "$SERVER_PID" 2>/dev/null
  wait "$SERVER_PID" 2>/dev/null
  sleep 5
done

echo "=== done; profile lines:"
grep -h "POLICY_PROFILE" "$OUT"/serve_*.log || echo "(none: only non-native policies profile)"
