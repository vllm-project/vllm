# Peer L1 KV cache sharing

`PeerL1Connector` lets a data-parallel (DP) rank load prompt-prefix KV blocks
from another rank's GPU KV cache instead of recomputing them. L1 here means the
GPU KV cache. It helps DP+EP MoE deployments in which requests that share a
prefix, such as the turns of one session, reach different DP ranks.

Peer KV is an optional cache: if no rank holds the prefix, the request computes
it as usual. All missing KV blocks of a hit must come from one source rank.
DP ranks of the same instance copy through CUDA/HIP IPC. Ranks of other
instances are read through an RDMA transport; MoRI-IO is provided.
Same-instance sources are preferred. An RDMA source is used only when it
provides a noticeably longer prefix.

## Requirements

- Linux.
- A MoE model with prefix caching enabled.
- `kv_role` set to `kv_both`.
- TP, PP, DCP and PCP sizes of 1. Scale with DP and, optionally, expert
  parallelism.
- A C++17 compiler and `ninja`. Set `CXX` to choose the compiler. vLLM builds
  a small native library on first start under `VLLM_CACHE_ROOT/peer_l1/`.
- For cross-instance sharing: an installed RDMA transport (MoRI-IO), working
  RDMA devices, and network reachability between instances.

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

Without `instance_id`, all DP ranks of the instance must run on one host.

## Enable sharing across instances

Give every instance its own `instance_id` and a numeric control IP that the
other instances can reach. Instances share KV only if they use the same
`kv_compatibility_id`. Set the same value only on instances that serve the same
weights and tokenizer with the same KV cache settings. vLLM checks the KV
layout and prefix hash settings, but it cannot check the weights.

This instance discovers the instance whose control endpoint is
`10.0.0.1:28500`:

```bash
export PEER_L1_SECRET='replace-with-a-deployment-secret'
vllm serve ibm-research/PowerMoE-3b \
  --data-parallel-size 2 --enable-expert-parallel --enable-prefix-caching \
  --kv-transfer-config '{
    "kv_connector": "PeerL1Connector",
    "kv_role": "kv_both",
    "kv_load_failure_policy": "recompute",
    "kv_connector_extra_config": {
      "instance_id": "instance-b",
      "kv_compatibility_id": "weights-and-config-v1",
      "control_host": "10.0.0.2",
      "control_port": 28600,
      "peer_seeds": ["tcp://10.0.0.1:28500"],
      "shared_secret_env": "PEER_L1_SECRET"
    }
  }'
```

- Cross-instance sharing requires `"kv_load_failure_policy": "recompute"`.
- With direct discovery, an instance reads only from instances it reaches
  through `peer_seeds`. To share in both directions, list each instance in
  the other's seeds.
- Every instance needs the same `kv_compatibility_id` and the same secret.
- DP rank `r` listens on TCP port `control_port + 2 * r` and the next port.
  Open these ports for every DP rank.
- All instances must use the same prefix-caching hash algorithm and the same
  `PYTHONHASHSEED`. With an `xxhash` algorithm, `PYTHONHASHSEED` must be set.

### MoRI-IO

Install MoRI-IO to use the `mori` transport. The connector sets
`MORI_DISABLE_AUTO_XGMI=1` for the whole process, which also applies to a
MoRIIO PD connector in the same process. Startup fails if this variable is set
to another value.

### Prefill instances in PD disaggregation

On the prefill instance of a PD deployment, combine the PD connector with
`PeerL1Connector` in `MultiConnector`, PD connector first. The
`PeerL1Connector` child needs its own `kv_role` and, across instances, its own
`kv_load_failure_policy`. Add the usual [MoRIIO](moriio_connector_usage.md)
settings to the MoRIIO child:

```json
{
  "kv_connector": "MultiConnector",
  "kv_role": "kv_both",
  "kv_load_failure_policy": "recompute",
  "kv_connector_extra_config": {
    "connectors": [
      {
        "kv_connector": "MoRIIOConnector",
        "kv_role": "kv_producer",
        "kv_connector_extra_config": {"read_mode": true}
      },
      {
        "kv_connector": "PeerL1Connector",
        "kv_role": "kv_both",
        "kv_load_failure_policy": "recompute",
        "kv_connector_extra_config": {
          "instance_id": "prefill-a",
          "kv_compatibility_id": "weights-and-config-v1",
          "control_host": "10.0.0.1",
          "control_port": 28500,
          "peer_seeds": ["tcp://10.0.0.2:28600"],
          "shared_secret_env": "PEER_L1_SECRET"
        }
      }
    ]
  }
}
```

Decode instances can also lend their cached KV blocks to prefill; see
[Decode instance cache lending](peer_l1_decode_lending.md).

## Start a placement index

Direct discovery is the default. To use an index, set the same secret in the
environment of the index and every engine, then start the membership service
on a numeric IP address reachable by all ranks.

```bash
python -m vllm.distributed.kv_transfer.kv_connector.v1.peer_l1.index \
  --endpoint tcp://10.0.0.1:28000 --shared-secret-env PEER_L1_SECRET
```

The membership service uses the endpoint port (28000 here). The placement
feed uses the next port (28001). Allow all ranks to reach both. On each
instance, set these options in `kv_connector_extra_config`, using that
instance's own `control_host` and an available base port for its rank listeners.

```json
{
  "index_endpoint": "tcp://10.0.0.1:28000",
  "control_host": "10.0.0.2",
  "control_port": 28600,
  "shared_secret_env": "PEER_L1_SECRET"
}
```

Omit `peer_seeds`. Within one instance the ranks still copy through IPC.
Across instances, also set `instance_id`, `kv_compatibility_id` and
`kv_load_failure_policy` as in the cross-instance example.

## Options

Set these options in `kv_connector_extra_config`. Unknown keys are rejected.

| Option | Default | Meaning |
| --- | --- | --- |
| `role` | `full` | `full` reads from peers and lends to them. `decode` only lends; see [decode lending](peer_l1_decode_lending.md). |
| `instance_id` | Empty | Unique name of this instance. Required across instances; omit for same-instance sharing. |
| `kv_compatibility_id` | Empty | Instances share KV only if this value matches. Required across instances. |
| `control_host` | Empty | Numeric IP address that other instances use to reach this instance. Required across instances. |
| `control_port` | `0` | Base TCP port, from 1 to 64999. DP rank `r` uses `control_port + 2 * r` and the next port. |
| `peer_seeds` | `[]` | Control endpoints of other instances, as `tcp://<IP>:<port>`. At most 128. |
| `index_endpoint` | Unset | TCP membership endpoint of the placement index. Requires `control_host`, `control_port` and `shared_secret_env`. |
| `shared_secret_env` | Empty | Name of an environment variable that holds the shared secret. Required with `control_host`. The variable must be set and nonempty for every worker. The secret cannot be set directly. |
| `rdma_transport` | Unset | RDMA transport name; `mori` is the only one provided. If unset, exactly one transport must be installed. |
| `protected_cap_blocks` | Derived | `decode` role only. Maximum KV blocks that peer reads can hold on the decode instance, including blocks set aside for new reads. The default is twice the KV blocks of one `max_model_len` prompt, at most 65536. `0` stops lending. |
| `read_timeout_s` | `1.0` | RDMA only. A read that makes no progress for this many seconds fails, and the prefix is recomputed. |
| `rebuild_sliding_window` | `false` | DeepSeek-V4 on ROCm. A JSON boolean; see [DeepSeek-V4 on ROCm](#deepseek-v4-on-rocm). |

### DeepSeek-V4 on ROCm

With `"rebuild_sliding_window": true`, DeepSeek-V4 keeps its sliding-window
cache and compressor states out of prefix caching. Peer reads then carry only
the compressed KV, and the scheduler recomputes the last window of each hit.
The rebuilt sliding-window state is an approximation; see the
[UMBP connector](umbp_store_connector_usage.md#deepseek-v4-on-rocm).

In a PD deployment, set the option in every `MultiConnector` child on both PD
instances. MoRIIO also needs READ mode and `pd_replay_retention`; see
[MoRIIO](moriio_connector_usage.md#deepseek-v4-swa-replay-on-rocm). Instances
with and without this option must not share a `kv_compatibility_id`.

## Limitations

- Sleep mode is not supported.
- Prefix-cached layers must use full or sliding-window attention.
- With `MultiConnector`, each request loads from one child: the first child
  that reports a hit. Other prefix sources, such as offloading connectors or
  LMCache, are not supported together with `PeerL1Connector`.
- One thread per worker posts all RDMA reads, so a slow source can delay reads
  from other sources.

## Behavior under load and on failure

Each source rank limits how many of its KV blocks readers can hold at once.
When a source is busy, the reader retries for up to about one second. It then
computes the prefix itself.

If an IPC copy fails, the engine stops instead of recomputing, because the
source blocks might still be in use.

If an RDMA read fails, the request recomputes the prefix and does not use RDMA
again; same-instance sources stay eligible. vLLM skips the failing source for
a period that grows with repeated failures, up to 30 seconds. If vLLM cannot
confirm that a failed read has stopped writing, its target blocks stay
reserved, possibly until the process exits. When too many blocks are reserved
this way, vLLM stops starting RDMA reads until they are released.

## Cache sizing

Peer sharing can only return blocks that some rank still caches, so the free
prefix-cache capacity of each rank bounds the hit rate. Lowering
`--max-num-batched-tokens` leaves more KV blocks for cached prefixes, especially
on hybrid models such as DeepSeek-V4, whose state blocks for a scheduled chunk
share the block pool. Raising `--gpu-memory-utilization` also adds capacity;
keep headroom for allocations outside the memory profiler.

## Metrics

Metrics use the `vllm:peer_l1_` prefix and vLLM's per-engine labels. The label
`transport` is `ipc` or `rdma`, and `owner_role` is the role of the source
instance, `full` or `decode`. No request ID or peer identity is used as a
label.

| Name | Type | Labels | Meaning |
| --- | --- | --- | --- |
| `reader_lookups_total` | Counter | | Peer prefix lookups, including retries. |
| `feed_frames_applied_total` | Counter | | Placement feed frames applied to selected owners on this rank. |
| `reader_tokens_total` | Counter | `transport`, `owner_role` | Prompt tokens selected from peer caches, including reads that are later cancelled or fail. |
| `reader_granted_blocks_total` | Counter | | KV blocks in selected peer reads. |
| `reader_truncations_total` | Counter | `reason` | Peer hits shortened to a per-read block limit. `protected_cap` means the remaining `protected_cap_blocks` of a decode source; `pin_window` and `pin_cap` mean the fixed maximum for one read. |
| `reader_deadline_fallbacks_total` | Counter | | Requests that stopped waiting for a busy source and computed the prefix. |
| `worker_copy_bytes_total` | Counter | `transport`, `owner_role` | Bytes submitted to peer copies, including RDMA reads that later fail. |
| `worker_rdma_reads_total` | Counter | | RDMA reads that were posted. |
| `worker_rdma_failures_total` | Counter | `reason`, `owner_role` | Failed RDMA reads, counted once each. |
| `reader_quarantine_refs` | Gauge | | KV blocks reserved because a failed RDMA read might still write to them. |
| `reader_rdma_quarantine_disabled` | Gauge | | `1` while RDMA reads are stopped because too many blocks are reserved this way. |
| `owner_protected_blocks` | Gauge | | `decode` role: KV blocks held by peer reads plus blocks set aside for new reads. |
| `owner_protected_high_water` | Gauge | | `decode` role: highest value of `owner_protected_blocks` since startup. |
| `decode_gate_open` | Gauge | | `decode` role: `1` while the instance accepts new peer reads. |
| `owner_rejections_total` | Counter | `reason`, `stage` | Peer reads this rank refused as a source. |
| `decode_order_blocks_total` | Counter | `action` | `decode` role: eviction-order changes; see [decode lending](peer_l1_decode_lending.md#metrics). |

`worker_rdma_failures_total` reasons are `deadline_before_post`,
`deadline_after_post`, `status_failed`, `exception`, `queue_full`,
`owner_changed` and `cancelled`.

`owner_rejections_total` has the stage `immediate` for a read refused when
requested, and `deferred` for a queued read refused later. The reasons are:

- `pin_window`, `pin_cap`, `protected_cap`, `budget`: the source had no room for more
  blocks held by readers.
- `gate`: a decode source was not accepting new reads.
- `missing_peer_key`: a requested block was evicted before a queued read started.
- `lease_expiry`: a queued RDMA read waited too long.
- `frozen`: the source was resetting its prefix cache.

## Troubleshooting

If the native build is interrupted, a later start can wait forever on a `lock`
file in `VLLM_CACHE_ROOT/peer_l1/vllm_peer_l1_<hash>/`. Make sure no build is
still running, then delete that file.

## Security

Cross-instance sharing requires `shared_secret_env`, and the secret
authenticates peers without encrypting traffic, so keep the control, DP and
RDMA ports on a trusted network. See
[Peer L1 KV cache sharing](../usage/security.md#peer-l1-kv-cache-sharing) in
the security guide and the [design document](../design/peer_l1_share.md).
