# MoRIIOConnector Usage Guide

`MoRIIOConnector` is a high-performance KV connector used for KV cache transfer in PD disaggregated deployments, built on ROCm's [MoRI-IO](https://github.com/rocm/mori) communication library for point-to-point communication with ultra-low overhead.

## Prerequisites

### Installation

**Docker:** MoRI is shipped with the official ROCm vLLM image: `vllm/vllm-openai-rocm:nightly`.

**Manual installation:** MoRI wheel can be installed with

```bash
pip install amd_mori
```

Refer to the [Dockerfile.rocm_base](../../docker/Dockerfile.rocm_base) for more information, or [official MoRI repository](https://github.com/rocm/mori) for instructions on how to build MoRI from source.

For instructions on installing appropriate NIC userspace libraries, see [Installing NIC userspace libraries](#appendix-installing-nic-userspace-libraries).

## Basic usage (single host)

Start the proxy first; the producer and consumer instances will retry registration until the proxy is reachable.

### Producer (prefiller) configuration

Start a prefiller instance that produces KV caches

```bash
# Prefill instance (GPU 0-3) 
export VLLM_ROCM_USE_AITER=1
export CUDA_VISIBLE_DEVICES=0,1,2,3
export HIP_VISIBLE_DEVICES=0,1,2,3
 
vllm serve Qwen/Qwen3-235B-A22B-FP8 \
  -tp 4 \
  --port 20005 \
  --gpu-memory-utilization 0.9 \
  --kv-transfer-config '{
    "kv_connector": "MoRIIOConnector",
    "kv_role": "kv_producer",
    "kv_connector_extra_config": {
      "proxy_ip": "127.0.0.1",
      "proxy_ping_port": "36367",
      "http_port": "20005",
      "handshake_port": "6301",
      "notify_port": "6105"
    }
  }'
```

### Consumer (decoder) configuration

Start a decoder instance that consumes KV caches:

```bash
# Decode instance (GPU 4-7)
export VLLM_ROCM_USE_AITER=1
export CUDA_VISIBLE_DEVICES=4,5,6,7
export HIP_VISIBLE_DEVICES=4,5,6,7

vllm serve Qwen/Qwen3-235B-A22B-FP8 \
  -tp 4 \
  --port 40005 \
  --gpu-memory-utilization 0.9 \
  --kv-transfer-config '{
    "kv_connector": "MoRIIOConnector",
    "kv_role": "kv_consumer",
    "kv_connector_extra_config": {
      "proxy_ip": "127.0.0.1",
      "http_port": "40005",
      "proxy_ping_port": "36367",
      "handshake_port": "7301",
      "notify_port": "7501"
    }
  }'
```

### Proxy server

The proxy fronts the producer and consumer instances and routes incoming requests to them. `vllm-router` is the recommended proxy; it can be installed manually or run as a Docker container. Note that the port `36367` below is the `proxy_ping_port` configured on each vLLM instance.

**Docker:**

```bash
docker run \
  --network host \
  vllm/vllm-router:nightly \
  vllm-router \
  --vllm-pd-disaggregation \
  --kv-connector moriio \
  --vllm-discovery-address "0.0.0.0:36367"
```

**Manual install:**

```bash
pip install vllm-router
vllm-router \
  --vllm-pd-disaggregation \
  --kv-connector moriio \
  --vllm-discovery-address "0.0.0.0:36367"
```

Alternatively, you can use the reference implementation proxy shipped with vLLM:

```bash
cd <path_to>/vllm
pip install quart aiohttp msgpack
python examples/disaggregated/disaggregated_serving/moriio_toy_proxy_server.py
```

## Configuration

The connector is configured at two levels: the application level and the transport level.

### Application-level configuration

**Modes:** MoRI has two modes of operation: WRITE and READ mode.

- In WRITE mode, the producer actively pushes computed KV blocks after every layer into the consumer's memory.
- In READ mode, the consumer pulls the KV blocks from the producer all at once, as soon as it has been notified those blocks are ready.

WRITE mode is used by default. READ mode can be configured by setting `--kv-transfer-config.kv_connector_extra_config.read_mode true`.

**Control-plane configuration:** MoRI moves KV bytes over RDMA/xGMI, but producers and consumers also need out-of-band TCP channels for handshake, block id exchange, liveness, and completion signaling. These keys live under `kv_connector_extra_config`:

- `proxy_ip`: IP address of the disaggregation proxy/router that fronts the prefiller and decoder. Each vLLM instance uses it to register itself and to send heartbeats so the proxy knows where to route incoming requests.
- `proxy_ping_port`: TCP port on `proxy_ip` where the proxy listens for instance heartbeats and registration messages. Used to detect dead vLLM instances and keep routing tables fresh.
- `http_port`: HTTP port that this vLLM instance exposes its OpenAI-compatible API on. The proxy registers this port, and forwards user requests to this port once it has picked an instance.
- `handshake_port`: TCP port used for the one-time MoRI engine handshake between a prefiller and a decoder. The two sides exchange RDMA engine descriptors here before any KV transfer can happen.
- `write_recv_timeout`: WRITE mode, decoder only. Seconds the decoder waits for the prefiller's completion notification before it fails the request with an error (default `540`, finite and greater than zero), under any `kv_load_failure_policy`. The timer runs from the allocation of the request's blocks until the decoder's scheduler sees the whole load complete, so it includes the time the request is queued on the prefiller and, with a `MultiConnector` that splits a load, the other connectors' parts: set it above your worst-case prefill queueing plus transfer time, and below your client timeout. With a prefiller that renews the request (see `kv_lease_duration`), the timer restarts at each renewal, so queue time no longer counts. A timed-out request keeps its KV blocks and its `--max-num-inflight-kv-loads` slot until the transfer completes, because a late RDMA write could still land in them. If the prefiller died, only a decoder restart frees them. A retry needs a new `transfer_id`.
- `kv_lease_duration`: WRITE mode, decoder only. Lease in seconds that the prefiller renews while it still has the request (default `30`). The prefiller renews about every `kv_lease_duration / 6` seconds from the moment the request enters its scheduler, so time in its queue does not count against the request. Each renewal gives the decoder another `2/3` of the lease. When renewals stop, the decoder checks whether the prefiller's notify port still accepts a TCP connection: if it does (a frozen process or a very long step), the decoder keeps waiting for up to `write_recv_timeout` after the last renewal, otherwise it fails the request. Blocks are kept in both cases, as for `write_recv_timeout`. Before the first renewal, and for a prefiller whose vLLM version does not send renewals, only `write_recv_timeout` applies.
- `notify_port`: TCP port used for control and synchronization messages between prefiller and decoder. Used differently in the two modes:
    - WRITE mode: **Block allocation:** the decoder notifies the prefiller about its block ids, so the prefiller can push its computed KV blocks into the correct place on the decoder instance. **Completion:** once all blocks have been transferred, the prefiller notifies the decoder that it's safe to use its blocks.
    - READ mode: **Completion:** once the decoder has read all blocks from the prefiller, it notifies the prefiller so it can free its KV cache blocks.

!!! note
    `notify_port` and `handshake_port` are *base* ports: each (PP rank, DP rank, TP rank) worker within an instance uses `base + offset` where the offset is based on the ranks. Make sure the ranges starting at both ports are free on the host.

### Hybrid attention and recurrent state

WRITE mode supports hybrid attention plus Mamba/KDA models, including DSpark. Use matching cache layouts on both instances, keep prefix caching enabled, and `read_mode: false` in each instance's `kv_connector_extra_config`. Both peers must support hybrid WRITE. WRITE also supports sliding-window groups, MLA or not (for example DeepSeek-V4, or a DSpark drafter with a sliding window), with or without speculative decoding; P writes only the window blocks D backs. Speculative methods other than DSpark on Mamba/KDA models remain unsupported in WRITE mode.

For DSpark, configure the same draft model on both instances through `--speculative-config`. Target and draft attention groups retain their own block IDs and token spans; only the running recurrent state is transferred, not speculative scratch slots. The producer transfers the state after the first N-1 prompt tokens, and the consumer recomputes the last prompt token. Convolution and SSM transfers must both finish before the layer is complete.

Hybrid READ transfers every attention group, so drafters that share the target's attention groups (such as MTP) also work. Plain-attention WRITE retains its existing notification format.

For Mamba/KDA hybrids with independent sliding-window draft groups, READ and WRITE peers both select
the window ending at the producer-computed prompt prefix (`max(1, N-1)` tokens on decode).
This includes the cache manager's extra retained tokens, but excludes allocated
speculative lookahead pages. Each group uses its own block size and DCP sharding,
including replicated draft groups. Both peers must use this prompt-relative selection;
mixing it with older tail-relative window clipping is not supported. The extra retained
tokens depend on the speculative config, so run both instances with the same one: the
handshake refuses a peer that advertises a different per-group window reach. Peers on
builds that do not advertise it are not checked.

### Kimi-K3 specialized decode

Kimi-K3 on MI355X supports specialized decode on built-in MoRIIO READ and WRITE consumers. Set `--additional-config '{"decode_backend":"latency_specialized"}'` on the consumer and keep the producer on the default `decode_backend=auto`.

Use matching transfer modes and cache layouts. See [supported deployments](https://github.com/vllm-project/vllm/blob/main/vllm/models/kimi_k3/amd/specialized_decode/README.md#supported-deployments) for the hardware, state dtype, and execution requirements.

### Attention cache layouts

MoRIIO supports standardized 4D attention caches whose scheduler blocks are
split into smaller kernel blocks. For example, AITER FA can use 32-token kernel
blocks with `--block-size 64` and `VLLM_ROCM_SHUFFLE_KV_CACHE_LAYOUT=0` on both
servers. The connector transfers each
complete scheduler block, including all of its kernel blocks. Both peers must
use matching kernel-block layouts. Split blocks must form non-overlapping,
contiguous scheduler pages; incomplete groups are
rejected. This grouping supports equal-TP transfers; split layouts that cannot
be sliced by head remain unsupported between different TP sizes.

For AITER FA with `VLLM_ROCM_SHUFFLE_KV_CACHE_LAYOUT=1`, MoRIIO transfers the
separate dense K/V planes in READ and WRITE mode. Use the same backend, KV dtype,
shuffle setting, block size, and TP size on both servers. Blocks must not be split
into smaller kernel blocks; the tested Qwen3 BF16 configuration uses
`--block-size 16`.
These packed planes do not support transfers between different TP sizes.

### Different prefill and decode TP sizes

In WRITE mode, the prefill and decode instances can use different tensor-parallel sizes, as long as one is a multiple of the other. Each prefill rank writes its shard into the decode ranks that hold it:

- With a larger decode TP size, MLA latents and replicated KV heads are copied to every decode rank that needs them, while split KV heads and Mamba/KDA state are sliced so that each decode rank receives its own part.
- With a larger prefill TP size, the prefill ranks feeding a decode rank write their parts side by side into its blocks. Identical copies (MLA latents, replicated KV heads) are written once.
- Caches that every TP rank holds whole (MLA latents, and attention caches whose KV cache spec declares `max_tp_shards=1`, such as sparse indexer rings) are copied whole like MLA latents.
- GQA layers of an MLA model (e.g. a GQA drafter) are sliced by head like in any GQA model. With a larger prefill TP size, such a layer must not have more KV heads than the decode TP size; otherwise the handshake refuses the decode instance, naming the layer, and its requests fail.

The number of KV heads must be a multiple or a divisor of each TP size. Blocks are copied as units, so both instances must use the same number of tokens per attention block. Hybrid models size attention blocks to the per-rank recurrent state; with MLA attention (e.g. Kimi-Linear) that size changes with the TP size, so pass the same `--block-size`, at least the larger of the two automatic sizes, to both instances. Mismatched block sizes fail with an error naming the layer. Both instances must advertise their KV head and recurrent-state layouts in the MoRIIO handshake, so they must run a vLLM version with this support; otherwise a transfer between different TP sizes fails with an error naming the layer.

!!! note
    On a single node with the xGMI backend, a larger decode TP size does not work yet: MoRI cannot open a session from a prefill rank to memory on a decode rank's second or later visible GPU when the prefill rank sees fewer GPUs, and the transfer fails with an error naming the decode rank. A larger prefill TP size works on xGMI, and the RDMA backend is not affected.

### Pipeline-parallel prefill

In WRITE mode the prefill instance can run with `--pipeline-parallel-size` greater than 1, for example `--tensor-parallel-size 1 --pipeline-parallel-size 4` against a decode instance with `--tensor-parallel-size 4`. Each pipeline stage writes the layers it holds into the decode blocks, and a decode rank starts decoding only after every stage has reported its writes. The block allocations from the decode instance is sent to the first pipeline stage, which then forwards them to the other stages.

Pipeline parallelism is supported only on a prefill instance (`kv_producer`) in WRITE mode. A pipeline-parallel decode or `kv_both` instance and READ mode fail at startup. With a block-outermost KV cache layout (required by some attention backends) a stage's block row holds only its own layers, so each stage addresses the decode's blocks and linear-attention (KDA) state slots by the strides the decode advertises. The decode instance must run a vLLM version that advertises them; otherwise the handshake is refused and the decode fails the request. All pipeline stages must run on one node, since the first stage forwards the decode instance's messages to the other stages on its own host. A prefill instance over several nodes (`--nnodes` greater than 1) fails at startup.

!!! note
    GLM-5 (`GlmMoeDsaForCausalLM`) layers reuse the sparse-attention top-k selection of the nearest earlier layer that runs the indexer, so a pipeline stage must start on a layer that runs its own indexer (for GLM-5.2: layers 0, 1, 2, 6, 10, ..., 74). vLLM's default split of the 78 layers at pipeline size 4 (19, 20, 20, 19) does not; set `VLLM_PP_LAYER_PARTITION=22,20,20,16`.

### Decode context parallelism

In WRITE mode a prefill instance without DCP can feed a decode instance with `--decode-context-parallel-size` (DCP) greater than 1, for MLA models, including hybrid models whose other layers keep a recurrent state. The decode instance deals the tokens of a request to the ranks of a DCP group in groups of `--cp-kv-cache-interleave-size` tokens, and each prefill rank writes a decode rank only the tokens that rank holds, so every token is written once per DCP group instead of once per decode rank. A recurrent state is not split by token: each decode rank receives the state of its TP heads, as without DCP.

- `--cp-kv-cache-interleave-size` is optional on the decode instance and must divide the KV cache block size. Each group of interleaved tokens is one copy, so when it is not set the decode instance uses the block size, which gives the fewest copies. With speculative decoding it stays 1, which DCP on ROCm's MLA attention backend (`ROCM_AITER_MLA`) needs. When both instances use DCP, set it to the same value on both.
- Instances with the same DCP size in WRITE or READ modes work as before with any interleave that is the same on both prefill and decode, if they also have the same tensor parallel size. Instances whose DCP sizes or interleaves differ in any other way refuse each other at the handshake.
- A refused handshake logs the reason and fails the requests that need it: the decode instance returns an error for each, or recomputes it with `kv_load_failure_policy` set to `recompute`.
- Both instances must run a vLLM version with this support: a prefill instance without it cannot detect a DCP decode instance and writes into the wrong blocks.

### Transport configuration

MoRI has two transport backends: RDMA and xGMI. You can select backend using `--kv-transfer-config.kv_connector_extra_config.backend $BACKEND`, with `$BACKEND` being `rdma` or `xgmi`. RDMA is the default backend and should be used in multi-node deployments.

The configuration options for each backend are as follows.

#### RDMA backend

- `qp_per_transfer`: number of RDMA Queue Pairs (QPs) used per transfer. More QPs let a single transfer be striped over multiple QPs to increase NIC concurrency, at the cost of more RDMA resources.
- `post_batch_size`: how many RDMA Work Requests (WR) are batched into one `ibv_post_send` doorbell. Defaults to -1, meaning the backend default. Larger batches reduce the posting overhead per WR.
- `num_workers`: number of worker threads MoRI uses to post and poll transfer completions.

Advanced users can also configure MoRI itself using environment variables such as `MORI_IO_QP_MAX_SEND_WR`, `MORI_IO_QP_MAX_CQE`, etc. These are MoRI library variables and are separate from vLLM's own `VLLM_MORIIO_*` settings. Refer to the [MoRI repository](https://github.com/rocm/mori) for more information.

#### xGMI backend

Use xGMI when the prefiller and decoder run on the same physical host so transfers go over the AMD GPU fabric and skip the NIC entirely. Currently only configured using MoRI-specific environment variables; see the [MoRI repository](https://github.com/rocm/mori).

## Multi-node deployment

The example below shows how to run a 1P1D deployment on two nodes. We run the proxy on the same node as the prefill instance.

### On both nodes

```bash
# Set on both nodes before running any command
export PREFILL_IP=<node1-ip>
export DECODE_IP=<node2-ip>
```

### On node 1

Start the proxy first as described in [Proxy server](#proxy-server), then start the prefill instance:

```bash
docker run \
  --name moriio-prefill \
  --init --network host --ipc host --privileged \
  --security-opt seccomp=unconfined \
  --ulimit memlock=-1 --ulimit stack=67108864 --shm-size 256G \
  --group-add video --group-add render \
  --device /dev/kfd --device /dev/dri --device /dev/infiniband \
  -e VLLM_ROCM_USE_AITER=1 \
  vllm/vllm-openai-rocm:nightly \
  deepseek-ai/DeepSeek-R1-0528 \
    --port 8100 \
    --tensor-parallel-size 8 \
    --enable-expert-parallel \
    --gpu-memory-utilization 0.8 \
    --trust-remote-code \
    --kv-transfer-config '{
      "kv_connector": "MoRIIOConnector",
      "kv_role": "kv_producer",
      "kv_connector_extra_config": {
        "proxy_ip": "'"${PREFILL_IP}"'",
        "proxy_ping_port": "36367",
        "http_port": "8100",
        "handshake_port": "6301",
        "notify_port": "61005"
      }
    }'
```

### On node 2

Decode instance:

```bash
docker run \
  --name moriio-decode \
  --init --network host --ipc host --privileged \
  --security-opt seccomp=unconfined \
  --ulimit memlock=-1 --ulimit stack=67108864 --shm-size 256G \
  --group-add video --group-add render \
  --device /dev/kfd --device /dev/dri --device /dev/infiniband \
  -e VLLM_ROCM_USE_AITER=1 \
  vllm/vllm-openai-rocm:nightly \
  deepseek-ai/DeepSeek-R1-0528 \
    --port 8200 \
    --tensor-parallel-size 8 \
    --gpu-memory-utilization 0.8 \
    --trust-remote-code \
    --enable-expert-parallel \
    --kv-transfer-config '{
      "kv_connector": "MoRIIOConnector",
      "kv_role": "kv_consumer",
      "kv_connector_extra_config": {
        "proxy_ip": "'"${PREFILL_IP}"'",
        "proxy_ping_port": "36367",
        "http_port": "8200",
        "handshake_port": "6301",
        "notify_port": "61005"
      }
    }'
```

## Troubleshooting

### `availDevices.size() > 0` assertion failure

**Problem:** vLLM fails to launch with the following log:

```bash
libibverbs: Warning: Driver bnxt_re does not support the kernel ABI of 6 (supports 1 to 1) for device /sys/class/infiniband/rdma4
...
ker: /app/mori/src/io/rdma/backend_impl.cpp: mori::io::RdmaManager::RdmaManager(const RdmaBackendConfig, application::RdmaContext *): Assertion `availDevices.size() > 0' failed.
```

**Fix:** The installed RDMA userspace libraries do not match the driver and firmware version installed on the host. You must install NIC userspace libraries corresponding to your RDMA kernel module and firmware version. See [Installing NIC userspace
libraries](#appendix-installing-nic-userspace-libraries) for more information.

## Appendix: installing NIC userspace libraries

To run MoRI with RDMA, your environment must have the necessary RDMA userspace libraries installed that match the associated kernel module and firmware version.

The official image `vllm/vllm-openai-rocm:nightly` comes pre-installed with userspace libraries for the following NICs and kernel module versions:

- AINIC (AMD Pensando Pollara): version `1.117.5-a-77`, ships `libionic1=54.0-187-1`, tested with `ionic-dkms=26.03.3.001`
- Thor2 (Broadcom): version `235.2.86.0`, tested with `bnxt-en-dkms=1.10.3.235.2.86.0`, `bnxt-re-dkms=235.2.86.0`

Refer to [Dockerfile.rocm](../../docker/Dockerfile.rocm) for more details. For users with NICs, kernel modules, and/or FW other than those stated above we refer to
the vendors' own installation instructions.

## Further reading

- [Next-Level Inference: Why Your Single-Node vLLM Setup Needs Prefill-Decode Disaggregation](https://vllm.ai/blog/2026-04-07-moriio-kv-connector).
