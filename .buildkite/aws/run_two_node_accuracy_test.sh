#!/bin/bash
# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
#
# NIXL prefill/decode accuracy test across two nodes, moving KV over EFA
# (NIXL's LIBFABRIC backend). The same command runs on both nodes, each in its
# own container of the vLLM image, and the node's rank picks its part (as in
# .buildkite/amd-disagg/vllm_disagg.sh):
#
#   rank 0  prefill server, then the toy proxy and test_accuracy.py against
#           both servers. Its exit code is the test result.
#   rank 1  decode server, until it is stopped.
#
# Whatever starts the nodes starts rank 1 first, takes rank 0's exit code and
# then stops rank 1. The script needs nothing but the image, the two nodes'
# GPUs and EFA devices, and a network between the nodes: it does not ssh, pull,
# download or write outside /tmp, so it runs in a read-only container, as any
# user, with no internet.
#
# Settings, all from the environment:
#   NODE_RANK  0 or 1 (required)
#   IPADDRS    "<prefill ip>,<decode ip>": the nodes' addresses on the network
#              between them, the same on both nodes (required)
#   MODEL, TP  model and tensor-parallel size of each server
#              (default Qwen/Qwen3-0.6B, 8)
# Offline, the model and the openai/gsm8k dataset must be in HF_HOME already.
#
# Example, one shell per node, rank 1 first:
#   IPADDRS=10.0.0.1,10.0.0.2 NODE_RANK=1 bash .buildkite/aws/run_two_node_accuracy_test.sh
#   IPADDRS=10.0.0.1,10.0.0.2 NODE_RANK=0 bash .buildkite/aws/run_two_node_accuracy_test.sh
set -euo pipefail

: "${NODE_RANK:?set NODE_RANK to 0 (prefill) or 1 (decode)}"
IFS=',' read -r PREFILL_IP DECODE_IP EXTRA <<< "${IPADDRS:?set IPADDRS}"
if [[ -z "${DECODE_IP}" || -n "${EXTRA}" ]]; then
  echo "IPADDRS must be '<prefill ip>,<decode ip>', got '${IPADDRS}'" >&2
  exit 2
fi
export MODEL=${MODEL:-Qwen/Qwen3-0.6B}
TP=${TP:-8}
PREFILL_PORT=8100
DECODE_PORT=8200
PROXY_PORT=8192
SERVER_UP_SECONDS=900
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd -P)"
# The proxy and the accuracy test are the single-node NIXL tests' own.
TEST_DIR="$(cd "$SCRIPT_DIR/../../tests/v1/kv_connector/nixl_integration" && pwd -P)"
# Python puts the working directory first on sys.path: started in tests/,
# tests/kernels/ would shadow the installed kernels package that transformers
# imports and vLLM's model inspection fails. Run from here instead.
cd "$SCRIPT_DIR"
LOG_DIR=$(mktemp -d /tmp/nixl-two-node.XXXXXX)

# HF_HOME may be read-only; datasets writes its Arrow cache next to it.
export HF_DATASETS_CACHE=${HF_DATASETS_CACHE:-/tmp/hf-datasets}
# The EFA installer puts libfabric and hwloc here, in images that have them.
if [[ -d /opt/amazon/efa/lib ]]; then
  export LD_LIBRARY_PATH="/opt/amazon/efa/lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
fi
# NIXL's LIBFABRIC plugin links libfabric.so.1 and libhwloc.so.15. Without them
# the server dies later with a less obvious error, so stop here.
python3 - << 'EOF'
import ctypes, sys
for lib in ("libfabric.so.1", "libhwloc.so.15"):
    try:
        ctypes.CDLL(lib)
    except OSError as err:
        sys.exit(f"{lib} not found ({err}): run in an image with the EFA userspace "
                 "(INSTALL_KV_CONNECTORS=true) or mount it at /opt/amazon/efa")
EOF

# serve <ip> <port> <kv_role>: one vLLM server, with NIXL pinned to LIBFABRIC
# on the EFA provider, so it cannot quietly move KV over another transport.
# exec, so stopping the server stops vLLM and not only this subshell.
serve() {
  local kv='{"kv_connector":"NixlConnector","kv_role":"'"$3"'","kv_connector_extra_config":{"backends":["LIBFABRIC"]}}'
  FI_PROVIDER=efa NIXL_LOG_LEVEL=INFO VLLM_NIXL_SIDE_CHANNEL_HOST="$1" \
    VLLM_KV_CACHE_LAYOUT=HND \
    exec vllm serve "$MODEL" --host "$1" --port "$2" --tensor-parallel-size "$TP" \
    --kv-transfer-config "$kv"
}

# wait_for <url> <seconds>: fail early if this node's server has exited.
wait_for() {
  local end=$((SECONDS + $2))
  until curl -sf "$1" > /dev/null; do
    if ! kill -0 "$SERVER_PID" 2> /dev/null; then
      echo "This node's server exited before $1 was up" >&2
      return 1
    fi
    if ((SECONDS >= end)); then
      echo "Timed out after $2 s waiting for $1" >&2
      return 1
    fi
    sleep 5
  done
}

case "$NODE_RANK" in
1)
  # Runs until its container is stopped; its log is the container's output.
  serve "$DECODE_IP" "$DECODE_PORT" kv_consumer
  ;;
0)
  serve "$PREFILL_IP" "$PREFILL_PORT" kv_producer > "$LOG_DIR/prefill.log" 2>&1 &
  SERVER_PID=$!
  PROXY_PID=
  cleanup() {
    local pid
    for pid in $PROXY_PID $SERVER_PID; do kill -TERM "$pid" 2> /dev/null || true; done
    wait 2> /dev/null || true
    echo "--- prefill server log (last 200 lines) ---"
    tail -n 200 "$LOG_DIR/prefill.log" || true
  }
  trap cleanup EXIT
  wait_for "http://${PREFILL_IP}:${PREFILL_PORT}/health" "$SERVER_UP_SECONDS"
  wait_for "http://${DECODE_IP}:${DECODE_PORT}/health" "$SERVER_UP_SECONDS"

  # One LIBFABRIC backend per TP worker, and no UCX.
  libfabric=$(grep -c "Backend LIBFABRIC was instantiated" "$LOG_DIR/prefill.log" || true)
  ucx=$(grep -c "Backend UCX was instantiated" "$LOG_DIR/prefill.log" || true)
  if [[ "$libfabric" != "$TP" || "$ucx" != 0 ]]; then
    echo "Expected $TP LIBFABRIC and 0 UCX backends, got $libfabric and $ucx" >&2
    exit 1
  fi

  python3 "$TEST_DIR/toy_proxy_server.py" --port "$PROXY_PORT" \
    --prefiller-hosts "$PREFILL_IP" --prefiller-ports "$PREFILL_PORT" \
    --decoder-hosts "$DECODE_IP" --decoder-ports "$DECODE_PORT" \
    > "$LOG_DIR/proxy.log" 2>&1 &
  PROXY_PID=$!
  wait_for "http://localhost:${PROXY_PORT}/healthcheck" 120

  # DECODE_URLS makes the test also check that the decoder pulled KV over NIXL
  # with no failed transfers. no:cacheprovider: the checkout may be read-only.
  TEST_MODEL=$MODEL DECODE_URLS="http://${DECODE_IP}:${DECODE_PORT}" \
    python3 -m pytest -v -s -x -p no:cacheprovider "$TEST_DIR/test_accuracy.py"
  ;;
*)
  echo "NODE_RANK must be 0 or 1, got '${NODE_RANK}'" >&2
  exit 2
  ;;
esac
