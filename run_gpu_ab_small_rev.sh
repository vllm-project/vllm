#!/usr/bin/env bash
set -euo pipefail

# Reverse policy order to expose any engine-start/driver warm-up order bias.
source /home/jhb/vllm-opt/.venv/bin/activate
cd /home/jhb/vllm-opt/vllm-kv-cache
export PYTHONPATH=/home/jhb/vllm-opt/vllm-kv-cache

RESULTS=benchmarks/kv_cache_eviction/results
WORKLOADS=(shared scan multi_session mixed)
SEEDS=(1 2 3)

for policy in prefix_cost_2q arc 2q native; do
    tag="small_ab_rev_${policy}"
    echo "START ${policy} $(date -u +%FT%TZ)" >&2
    python benchmarks/kv_cache_eviction/run_vllm_bench.py \
        --policy "${policy}" \
        --workloads "${WORKLOADS[@]}" \
        --seeds "${SEEDS[@]}" \
        --n 60 \
        --max-model-len 512 \
        --kv-cache-memory-bytes 67108864 \
        --tag "${tag}" \
        > "${RESULTS}/${tag}.log" 2>&1
    echo "DONE ${policy} $(date -u +%FT%TZ)" >&2
done

echo ALL_DONE
