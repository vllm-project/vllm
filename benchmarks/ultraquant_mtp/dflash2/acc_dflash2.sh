#!/bin/bash
# One accuracy seed for one DFlash arm: GPQA Diamond, then GSM8K. Real acceptance (no pin).
# Everything (model, draft, TP, attention, KV, spec, env) comes from the suite config.
#   acc_dflash2.sh <cfg.json> <arm> <seed> <port> <hip_list> <out_root> <code_root>
# Output: <out_root>/<arm>/seed<seed>/{gpqa,gsm8k}/summary.json
trap '' HUP
set -uo pipefail

CFG="${1:?cfg}"; ARM="${2:?arm}"; SEED="${3:?seed}"; PORT="${4:?port}"
HIP="${5:?hip list}"; OUT_ROOT="${6:?out root}"; ROOT="${7:?code root}"
VENV=/workspace/.venv-uq
EVAL=/workspace/eval-harness
AITER=/workspace/aiter
SA=/workspace/SemiAnalysis
OUT="$OUT_ROOT/$ARM/seed${SEED}"
LOG="$OUT_ROOT/$ARM/accuracy_seed${SEED}.log"
mkdir -p "$OUT"
exec >>"$LOG" 2>&1

eval "$(python3 - "$CFG" "$ARM" <<'PY'
import json, shlex, sys
m = json.load(open(sys.argv[1]))
arm = next(a for a in m["arms"] if a["id"] == sys.argv[2])
spec = dict(arm["spec"])
spec["model"] = m["drafts"][spec.pop("model_key")]
spec["max_model_len"] = int(m["max_model_len"])
for k in ("rejection_sample_method", "synthetic_acceptance_length", "synthetic_acceptance_rates"):
    spec.pop(k, None)
vals = {
    "MODEL": m["model"],
    "READY": m["model"].rstrip("/").split("/")[-1],
    "TP": m.get("tp", 1),
    "MAX_LEN": m["max_model_len"],
    "PARSER": m.get("reasoning_parser") or "qwen3",
    "ATTN": arm["attn"],
    "KV": arm["kv"],
    "BLOCK": arm.get("block_size") or "",
    "RETENTION": arm.get("retention") or "",
    "REQUIRE_VERIFY_DECODE": "1" if arm.get("require_verify_decode") else "",
    "UQ_ARM": "1" if str(arm["kv"]).startswith("ultraquant") else "",
    "CAP": "" if m.get("max_cudagraph_capture_size") is None else str(m["max_cudagraph_capture_size"]),
    "SPEC": json.dumps(spec, separators=(",", ":")),
}
for k, v in vals.items():
    print(f"{k}={shlex.quote(str(v))}")
for k, v in (arm.get("env") or {}).items():
    print(f"export {k}={shlex.quote(str(v))}")
PY
)"
MNS=32; [ "$TP" -gt 1 ] && MNS=40

export HIP_VISIBLE_DEVICES="$HIP" CUDA_VISIBLE_DEVICES="$HIP"
unset ROCR_VISIBLE_DEVICES
export PATH="$VENV/bin:$PATH"
export PYTHONNOUSERSITE=1 PYTHONDONTWRITEBYTECODE=1
export VLLM_ROCM_USE_AITER=1 HSA_NO_SCRATCH_RECLAIM=1 VLLM_USE_V2_MODEL_RUNNER=1
[ "$TP" -gt 1 ] && export VLLM_ROCM_USE_AITER_MOE=1
export VLLM_ENGINE_READY_TIMEOUT_S=3600
export PYTHONPATH="$ROOT:$AITER:$EVAL"
export HF_HOME="$SA/.hf-home" HF_HUB_CACHE="$SA/.hf-cache"
export HF_HUB_OFFLINE=1 HF_DATASETS_OFFLINE=1

log() { echo "$(date -Is) arm=$ARM seed=$SEED hip=$HIP $*"; }

HEAD_SHA=$(git -C "$ROOT" rev-parse HEAD 2>/dev/null)
if [ -z "$HEAD_SHA" ]; then log "FAIL cannot resolve HEAD of $ROOT"; exit 3; fi
{
  echo "code_root=$ROOT"
  echo "head=$HEAD_SHA"
  echo "dirty_files=$(git -C "$ROOT" status --porcelain 2>/dev/null | wc -l)"
  echo "diff_sha256=$(git -C "$ROOT" diff HEAD 2>/dev/null | sha256sum | cut -d' ' -f1)"
  echo "spec=$SPEC"
  echo "attn=$ATTN kv=$KV block=${BLOCK:-default} retention=$RETENTION tp=$TP"
} >"$OUT/provenance_run.txt"
log "START port=$PORT head=$HEAD_SHA"

SERVER_PID=
cleanup() {
  [ -n "${SERVER_PID:-}" ] || return 0
  kill "$SERVER_PID" 2>/dev/null || true
  sleep 8
  kill -9 "$SERVER_PID" 2>/dev/null || true
  SERVER_PID=
}
trap cleanup EXIT

start_server() {
  local prefix="$1" tag="$2"
  cleanup
  local args=(
    serve "$MODEL" --host 127.0.0.1 --port "$PORT" --tensor-parallel-size "$TP"
    --attention-backend "$ATTN" --kv-cache-dtype "$KV"
    --max-model-len "$MAX_LEN" --gpu-memory-utilization 0.7
    --max-num-seqs "$MNS" --max-num-batched-tokens 8192
    --language-model-only --reasoning-parser "$PARSER" --trust-remote-code
    --no-enable-log-requests --speculative-config "$SPEC"
  )
  [ -n "$CAP" ] && args+=(--max-cudagraph-capture-size "$CAP")
  [ -n "$BLOCK" ] && args+=(--block-size "$BLOCK")
  if [ "$prefix" = 1 ]; then
    args+=(--enable-prefix-caching --prefix-cache-retention-interval "$RETENTION")
  else
    args+=(--no-enable-prefix-caching)
  fi
  log "SERVER $tag prefix=$prefix"
  vllm "${args[@]}" >"$OUT/$tag.server.log" 2>&1 &
  SERVER_PID=$!
  local _
  for _ in $(seq 1 1440); do
    if curl -sf "http://127.0.0.1:$PORT/v1/models" | grep -q "$READY"; then
      if [ -n "$UQ_ARM" ] && ! grep -q "TRITON_ATTN_UQ_DENSE: draft block" "$OUT/$tag.server.log"; then
        log "FAIL $tag UQ DFlash draft backend not engaged"; cleanup; return 1
      fi
      if grep -q "falling back to the" "$OUT/$tag.server.log"; then
        log "FAIL $tag UQ dense backend fell back to the draft cap"; cleanup; return 1
      fi
      if [ -n "$REQUIRE_VERIFY_DECODE" ] && ! grep -q "UltraQuant MTP verify decode is enabled" "$OUT/$tag.server.log"; then
        log "FAIL $tag verify decode not active"; cleanup; return 1
      fi
      log "READY $tag"
      return 0
    fi
    if ! kill -0 "$SERVER_PID" 2>/dev/null; then
      log "FAIL $tag server exited"; tail -n 30 "$OUT/$tag.server.log" || true
      SERVER_PID=; return 1
    fi
    sleep 5
  done
  log "FAIL $tag not ready"; cleanup; return 1
}

run_bench() {
  local bench="$1" prefix="$2" driver="$3" cfg="$4"
  local out="$OUT/$bench"
  mkdir -p "$out"
  if python - "$out/summary.json" << 'PY'
import json, sys
try:
    s = json.load(open(sys.argv[1]))
except Exception:
    raise SystemExit(1)
raise SystemExit(0 if s.get("total", 0) > 0 and "accuracy" in s else 1)
PY
  then
    log "SKIP $bench"; return 0
  fi
  start_server "$prefix" "$bench" || return 1
  log "RUN $bench"
  python "$EVAL/drivers/$driver" \
    --port "$PORT" --model "$MODEL" --max_model_len "$MAX_LEN" \
    --bench_config "$cfg" --out_dir "$out" --seed "$SEED" \
    --enable_thinking true >"$out/eval.log" 2>&1
  local rc=$?
  curl -s "http://127.0.0.1:$PORT/metrics" \
    | grep -E '^vllm:spec_decode_num_(drafts|draft_tokens|accepted_tokens|verified_tokens)_total' \
    >"$out/spec_metrics.txt" || true
  cleanup
  if [ "$rc" = 0 ] && python - "$out/summary.json" << 'PY'
import json, sys
s = json.load(open(sys.argv[1]))
print(f"accuracy={s.get('accuracy')} total={s.get('total')}")
raise SystemExit(0 if s.get("total", 0) > 0 and "accuracy" in s else 1)
PY
  then
    log "DONE $bench"; return 0
  fi
  log "FAIL $bench rc=$rc"; return 1
}

EVALCFG=$EVAL/configs/benchmarks
run_bench gpqa 1 gpqa_native.py "$EVALCFG/gpqa_diamond_qwen38_card.json" || { log "FAIL gpqa seed=$SEED"; exit 1; }
run_bench gsm8k 0 gsm8k_native.py "$EVALCFG/gsm8k_qwen38_card.json" || { log "FAIL gsm8k seed=$SEED"; exit 1; }
log "LANE DONE"
