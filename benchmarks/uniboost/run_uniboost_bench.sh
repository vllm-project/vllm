#!/bin/bash
# Reproduce the UniBoost A/B benchmark: FCFS vs fixed-gamma UniBoost vs gamma-Ada.
#
# Each policy gets a fresh vLLM server with identical arguments and replays the
# same generated trace (mixed coding-agent multi-turn prompts + cold prompts,
# full drain). Results go to <out_dir>/run_<tag>.jsonl (last line = summary) and
# a Markdown table is printed at the end.
#
# Usage:
#   benchmarks/uniboost/run_uniboost_bench.sh <model_path> [out_dir]
#
# Environment overrides:
#   PY=python                       Python with vLLM installed
#   PORT=8000                       Server port
#   GPU=0                           CUDA_VISIBLE_DEVICES
#   REQUESTS=200 RATE=1.5 SEED=7    Trace shape (offered req/s = RATE)
#   MAX_MODEL_LEN=40960             Must cover the longest prompt (<= ~36k tokens)
#   MAX_NUM_SEQS=32                 Small enough to build an admission queue
#   WINDOW=32 THRESHOLD=0           --cache-aware-admission-window / -threshold
#   GAMMA=10                        --uniboost-gamma
#   EXTRA_SERVE_ARGS=""             Extra args appended to every server launch
#   SERVER_TIMEOUT=1800             Seconds to wait for /health
set -u

MODEL=${1:?usage: run_uniboost_bench.sh <model_path> [out_dir]}
OUT=${2:-/tmp/uniboost_bench_out}
PY=${PY:-python}
PORT=${PORT:-8000}
GPU=${GPU:-0}
REQUESTS=${REQUESTS:-200}
RATE=${RATE:-1.5}
SEED=${SEED:-7}
MAX_MODEL_LEN=${MAX_MODEL_LEN:-40960}
MAX_NUM_SEQS=${MAX_NUM_SEQS:-32}
WINDOW=${WINDOW:-32}
THRESHOLD=${THRESHOLD:-0}
GAMMA=${GAMMA:-10}
EXTRA_SERVE_ARGS=${EXTRA_SERVE_ARGS:-}
SERVER_TIMEOUT=${SERVER_TIMEOUT:-1800}
SERVED_NAME=${SERVED_NAME:-uniboost-bench}

HERE=$(cd "$(dirname "$0")" && pwd)
mkdir -p "$OUT"
TRACE="$OUT/trace.jsonl"

echo "== generating trace =="
"$PY" "$HERE/uniboost_trace.py" "$TRACE" --requests "$REQUESTS" --rate "$RATE" --seed "$SEED"

SRV_PID=""
stop_server() {
  if [ -n "$SRV_PID" ]; then
    kill "$SRV_PID" 2>/dev/null
    pkill -P "$SRV_PID" 2>/dev/null
    wait "$SRV_PID" 2>/dev/null
    SRV_PID=""
    sleep 5
  fi
}
trap stop_server EXIT

start_server() {
  local log=$1; shift
  echo "== starting server: $* =="
  CUDA_VISIBLE_DEVICES="$GPU" "$PY" -m vllm.entrypoints.openai.api_server \
    --model "$MODEL" \
    --served-model-name "$SERVED_NAME" \
    --host 127.0.0.1 --port "$PORT" \
    --dtype bfloat16 \
    --max-model-len "$MAX_MODEL_LEN" \
    --max-num-seqs "$MAX_NUM_SEQS" \
    --gpu-memory-utilization 0.90 \
    --enable-prefix-caching \
    --cache-aware-admission-window "$WINDOW" \
    --cache-aware-admission-threshold "$THRESHOLD" \
    $EXTRA_SERVE_ARGS "$@" > "$log" 2>&1 &
  SRV_PID=$!
  local t=0
  until curl -sf -m 2 "http://127.0.0.1:$PORT/health" > /dev/null 2>&1; do
    if ! kill -0 "$SRV_PID" 2>/dev/null; then
      echo "server exited early; see $log" >&2
      tail -30 "$log" >&2
      exit 1
    fi
    if [ "$t" -ge "$SERVER_TIMEOUT" ]; then
      echo "server did not become healthy within ${SERVER_TIMEOUT}s; see $log" >&2
      exit 1
    fi
    sleep 5
    t=$((t + 5))
  done
  echo "server ready after ${t}s"
}

run_policy() {
  local tag=$1; shift
  stop_server
  start_server "$OUT/server_$tag.log" "$@"
  echo "== replay $tag =="
  "$PY" "$HERE/uniboost_replay.py" \
    --base "http://127.0.0.1:$PORT" \
    --trace "$TRACE" \
    --out "$OUT/run_$tag.jsonl" \
    --tag "$tag" | tee "$OUT/replay_$tag.log"
  stop_server
}

run_policy fcfs
run_policy gamma "$GAMMA" --uniboost-gamma "$GAMMA"
run_policy gamma_ada "$GAMMA" --uniboost-gamma "$GAMMA" --enable-uniboost-gamma-ada

echo "== summary =="
"$PY" - "$OUT" <<'PY'
import json, sys, os
out = sys.argv[1]
tags = ["fcfs", "gamma", "gamma_ada"]
rows = {}
for tag in tags:
    p = os.path.join(out, f"run_{tag}.jsonl")
    if not os.path.exists(p):
        continue
    last = None
    with open(p) as f:
        for line in f:
            line = line.strip()
            if line:
                last = line
    if last:
        rows[tag] = json.loads(last)["summary"]
if not rows:
    sys.exit(0)
cols = [
    ("completed", "completed"),
    ("errors", "errors"),
    ("makespan_s", "makespan (s)"),
    ("req_per_s", "req/s"),
    ("out_tok_per_s", "out tok/s"),
    ("ttft_mean", "TTFT mean"),
    ("ttft_p50", "TTFT p50"),
    ("ttft_p90", "TTFT p90"),
    ("ttft_p99", "TTFT p99"),
    ("e2e_mean", "E2E mean"),
    ("e2e_p90", "E2E p90"),
    ("e2e_p99", "E2E p99"),
    ("goodput_ttft_le_60s", "goodput (TTFT<=60s)"),
    ("agent_ttft_p50", "agent TTFT p50"),
    ("cold_ttft_p50", "cold TTFT p50"),
]
hdr = ["metric"] + [t for t in tags if t in rows]
print("| " + " | ".join(hdr) + " |")
print("|" + "---|" * len(hdr))
for key, label in cols:
    vals = [str(rows[t].get(key)) if t in rows else "" for t in tags if t in rows]
    print(f"| {label} | " + " | ".join(vals) + " |")
PY
