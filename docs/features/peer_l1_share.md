# Peer L1 KV cache sharing

`PeerL1Connector` lets a data-parallel (DP) rank load prompt-prefix KV blocks
from another rank's GPU KV cache instead of recomputing them. L1 here means the
GPU KV cache. It helps DP+EP MoE deployments in which requests that share a
prefix, such as the turns of one session, reach different DP ranks.

Peer KV is an optional cache: if no rank holds the prefix, the request computes
it as usual. All missing KV blocks of a hit must come from one source rank.
DP ranks of the same instance copy through CUDA/HIP IPC.

## Requirements

- Linux.
- A MoE model with prefix caching enabled.
- `kv_role` set to `kv_both`.
- TP, PP, DCP and PCP sizes of 1. Scale with DP and, optionally, expert
  parallelism.
- A C++17 compiler and `ninja`. Set `CXX` to choose the compiler. vLLM builds
  a small native library on first start under `VLLM_CACHE_ROOT/peer_l1/`.

On ROCm, set these variables before starting vLLM so that peer copies run on a
high-priority queue:

```bash
export DEBUG_HIP_IGNORE_STREAM_PRIORITY=0
export ROCPROFILER_QUEUE_INTERPOSITION=1
```

Without them, vLLM logs a warning, and peer copies can delay model execution.
Legacy ROCm profiler interception also removes the queue priority.

## Enable sharing within one instance

Enable the connector on all DP ranks of the instance:

```bash
vllm serve ibm-research/PowerMoE-3b \
  --data-parallel-size 2 --enable-expert-parallel --enable-prefix-caching \
  --kv-transfer-config '{"kv_connector":"PeerL1Connector","kv_role":"kv_both"}'
```

All DP ranks of the instance must run on one host.

## Limitations

- Sleep mode is not supported.
- Prefix-cached layers must use full or sliding-window attention.
- With `MultiConnector`, each request loads from one child: the first child
  that reports a hit. Other prefix sources, such as offloading connectors or
  LMCache, are not supported together with `PeerL1Connector`.

## Behavior under load and on failure

Each source rank limits how many of its KV blocks readers can hold at once.
When a source is busy, the reader retries for up to about one second. It then
computes the prefix itself.

If an IPC copy fails, the engine stops instead of recomputing, because the
source blocks might still be in use.

## Cache sizing

Peer sharing can only return blocks that some rank still caches, so the free
prefix-cache capacity of each rank bounds the hit rate. Lowering
`--max-num-batched-tokens` leaves more KV blocks for cached prefixes, especially
on hybrid models such as DeepSeek-V4, whose state blocks for a scheduled chunk
share the block pool. Raising `--gpu-memory-utilization` also adds capacity;
keep headroom for allocations outside the memory profiler.

## Metrics

Metrics use the `vllm:peer_l1_` prefix and vLLM's per-engine labels.

| Name | Type | Labels | Meaning |
| --- | --- | --- | --- |
| `reader_lookups_total` | Counter | | Peer prefix lookups, including retries. |
| `reader_tokens_total` | Counter | `transport`, `owner_role` | Prompt tokens selected from peer caches, including reads that are later cancelled or fail. |
| `reader_granted_blocks_total` | Counter | | KV blocks in selected peer reads. |
| `reader_truncations_total` | Counter | `reason` | Peer hits shortened to a per-read block limit. |
| `reader_deadline_fallbacks_total` | Counter | | Requests that stopped waiting for a busy source and computed the prefix. |
| `worker_copy_bytes_total` | Counter | `transport`, `owner_role` | Bytes submitted to peer copies. |
| `owner_rejections_total` | Counter | `reason`, `stage` | Peer reads this rank refused as a source. |

## Troubleshooting

If the native build is interrupted, a later start can wait forever on a `lock`
file in `VLLM_CACHE_ROOT/peer_l1/vllm_peer_l1_<hash>/`. Make sure no build is
still running, then delete that file.
