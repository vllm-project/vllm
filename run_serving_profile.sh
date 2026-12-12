#!/usr/bin/env bash
# SPDX-License-Identifier: Apache-2.0
# Policy-overhead profiling under online serving.
#
# Same serving setup as run_serving_ab.sh, but only the two policies that
# matter for the "does the policy slow the scheduler down" question, and with
# VLLM_KV_EVICTION_PROFILE=1 so the engine core emits cumulative
# "POLICY_PROFILE {...}" lines every 2000 allocation steps.
#
# Each concurrency is run twice so the reader can see run-to-run noise instead
# of a single flattering number.
set -uo pipefail
cd "$(dirname "$0")"

VENV=${VENV:-/home/jhb/vllm-opt/.venv}
MODEL=${MODEL:-/home/jhb/huggingface/Qwen3-0.6B}
PORT=${PORT:-8000}
OUT=${OUT:-benchmarks/kv_cache_eviction/results/serving_profile}
CONCS=${*:-32 64 64}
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

for policy in 2q arc; do
  export VLLM_KV_EVICTION_POLICY="$policy"
  export VLLM_KV_EVICTION_PROFILE=1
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

  idx=0
  for conc in $CONCS; do
    idx=$((idx + 1))
    TAG="prof_${policy}_c${conc}_r${idx}"
    echo "--- $TAG"
    "$VENV/bin/vllm" bench serve --backend openai --host 127.0.0.1 --port "$PORT" \
      --model "$MODEL" --served-model-name qwen3 \
      --dataset-name random --random-input-len 256 --random-prefix-len 128 \
      --random-output-len 32 --num-prompts "$NUM_PROMPTS" \
      --max-concurrency "$conc" --request-rate inf --ignore-eos \
      --save-result --result-dir "$OUT" --result-filename "${TAG}.json" \
      > "$OUT/${TAG}.txt" 2>&1
    grep -E 'Mean TTFT|P99 TTFT|Mean TPOT|P99 TPOT|Request throughput|Output token throughput' \
      "$OUT/${TAG}.txt"
  done

  kill -TERM "$SERVER_PID" 2>/dev/null
  wait "$SERVER_PID" 2>/dev/null
  sleep 5
done

echo "=== profile snapshots (last per policy wins)"
grep -h "POLICY_PROFILE" "$OUT"/serve_*.log | tail -6
