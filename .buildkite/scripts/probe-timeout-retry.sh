#!/bin/bash
# Throwaway probe for vllm#74731. Do not merge.
# Attempt 0 starts both nodes and sleeps until Buildkite's step timeout kills it.
# The automatic retry (exit -1/255) must then start two nodes on the same agent.
set -euo pipefail

IMAGE=$1
ATTEMPT=${BUILDKITE_RETRY_COUNT:-0}

show_state() {
    echo "agent=${BUILDKITE_AGENT_NAME:-unknown} attempt=$ATTEMPT"
    echo "networks:"
    docker network ls --filter name=docker-net --format '  {{.Name}} {{.Labels}}'
    echo "containers:"
    docker ps -a --filter name=docker-net --format '  {{.Names}} {{.Status}} {{.Networks}}'
}

echo "--- :mag: State before launch"
show_state

if [[ $ATTEMPT == 0 ]]; then
    echo "--- :hourglass: Holding both nodes until the step timeout"
    ./.buildkite/scripts/run-multi-node-test.sh /vllm-workspace 2 2 "$IMAGE" "sleep 3600" "sleep 3600"
    echo "FAIL: attempt 0 should have been killed by the timeout"
    exit 1
fi

echo "--- :rocket: Retry: real launcher with the two-node checks"
./.buildkite/scripts/run-multi-node-test.sh /vllm-workspace 2 2 "$IMAGE" \
    "VLLM_TEST_SAME_HOST=0 torchrun --nnodes 2 --nproc-per-node=2 --rdzv_backend=c10d --rdzv_endpoint=node0 tests/distributed/test_same_node.py | grep 'Same node test passed' && NUM_NODES=2 torchrun --nnodes 2 --nproc-per-node=2 --rdzv_backend=c10d --rdzv_endpoint=node0 tests/distributed/test_node_count.py | grep 'Node count test passed'" \
    "VLLM_TEST_SAME_HOST=0 torchrun --nnodes 2 --nproc-per-node=2 --rdzv_backend=c10d --rdzv_endpoint=node0 tests/distributed/test_same_node.py | grep 'Same node test passed' && NUM_NODES=2 torchrun --nnodes 2 --nproc-per-node=2 --rdzv_backend=c10d --rdzv_endpoint=node0 tests/distributed/test_node_count.py | grep 'Node count test passed'"

echo "--- :mag: State after the retry"
show_state
echo "PASS: retry after a Buildkite timeout started two nodes and passed on ${BUILDKITE_AGENT_NAME:-unknown}"
