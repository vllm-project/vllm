#!/usr/bin/env bash
set -euo pipefail

# Utility to run Mooncake P/D integration tests sequentially with varying TP
# configurations.
SCRIPT="tests/v1/kv_connector/mooncake_integration/run_accuracy_test.sh"
IMPORT_CANARY="tests/v1/kv_connector/mooncake_integration/test_mooncake_imports.py"

echo "=== Running Mooncake import canary ==="
python3 -m pytest -s -x "${IMPORT_CANARY}"

# Keep the deterministic cold probes separate from the GSM8K configurations.
tp1="GPU_MEMORY_UTILIZATION=0.6 PREFILLER_TP_SIZE=1 DECODER_TP_SIZE=1"
accuracy="TRANSFER_ONLY=0 MOONCAKE_MODE=request"
configs=(
  "$tp1 TRANSFER_ONLY=1 MOONCAKE_MODE=request"
  "$tp1 TRANSFER_ONLY=1 MOONCAKE_MODE=layerwise"
  "$tp1 TRANSFER_ONLY=1 MOONCAKE_MODE=pull"
  "$tp1 $accuracy"
  "GPU_MEMORY_UTILIZATION=0.6 PREFILLER_TP_SIZE=2 DECODER_TP_SIZE=2 $accuracy"
  "$tp1 $accuracy SLEEP_WAKE=1"
)

run_tests() {
  local label=$1
  local extra_args=$2

  echo "=== Running tests (${label}) ==="
  for cfg in "${configs[@]}"; do
    local -a cfg_parts extra_args_parts
    read -r -a cfg_parts <<< "$cfg"
    read -r -a extra_args_parts <<< "$extra_args"

    echo "-> Running with ${cfg} ${extra_args:+and ${extra_args}}"
    # Use 'env' to safely set variables without eval
    # keep argv splitting safe and SC2086-clean via arrays.
    if ! env "${cfg_parts[@]}" bash "${SCRIPT}" "${extra_args_parts[@]}"; then
      echo "❌ Test failed for config: ${cfg} ${extra_args:+(${extra_args})}"
      exit 1
    fi
  done
  echo "✅ All ${label} tests passed!"
}

# Set backend
label="default backend"
cmdline_args=""
if [[ -n "${ATTENTION_BACKEND:-}" ]]; then
  echo "ATTENTION_BACKEND is set, running with --attention-backend ${ATTENTION_BACKEND}"
  label="${ATTENTION_BACKEND} backend"
  cmdline_args=" --attention-backend ${ATTENTION_BACKEND} "
else
  echo "running with default attention backend"
fi

# Run tests
run_tests "${label}" "${cmdline_args}"
