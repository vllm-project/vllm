#!/bin/bash
# Source from a `parallelism: N` step whose jobs act as the N nodes of a
# multi-node test, each in its own pod. Job 0 is the head: it publishes its pod
# IP through build meta-data. Exports NODE_RANK, NUM_NODES, MASTER_ADDR and
# VLLM_HOST_IP for the commands that follow.

NODE_RANK=${BUILDKITE_PARALLEL_JOB:?multi-node-pod-env.sh needs a parallel step}
NUM_NODES=${BUILDKITE_PARALLEL_JOB_COUNT}
VLLM_HOST_IP=$(hostname -I | awk '{print $1}')
_head_key="multi-node-head-${BUILDKITE_STEP_ID}"

if [[ $NODE_RANK == 0 ]]; then
    MASTER_ADDR=$VLLM_HOST_IP
    buildkite-agent meta-data set "$_head_key" "$MASTER_ADDR" || return 1
else
    _deadline=$((SECONDS + ${MULTI_NODE_JOIN_TIMEOUT:-900}))
    until MASTER_ADDR=$(buildkite-agent meta-data get "$_head_key" 2>/dev/null); do
        if ((SECONDS >= _deadline)); then
            echo "Head job did not publish its address in time" >&2
            return 1
        fi
        sleep 5
    done
fi

export NODE_RANK NUM_NODES MASTER_ADDR VLLM_HOST_IP
echo "Node ${NODE_RANK}/${NUM_NODES} at ${VLLM_HOST_IP}, head at ${MASTER_ADDR}"
