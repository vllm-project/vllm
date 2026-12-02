# MoRIIOConnector Usage Guide

`MoRIIOConnector` is a high-performance KV connector used for KV cache transfer in PD disaggregated deployments, built on ROCm's [MoRI-IO](https://github.com/rocm/mori) communication library for point-to-point communication with ultra-low overhead.

## WRITE completion and cancellation

Both peers must use compatible WRITE lifecycle handling. Terminal messages
identify contributing writers; the new cancellation messages are not a
mixed-version rolling-upgrade protocol.

1. D allocates destination blocks; P loads/prefills and posts writes.
2. P serializes cancellation on its writer thread, suppresses queued writes,
   and waits for already-posted work before sending terminal notifications.
3. D preserves the transfer mapping until all writers report completion or
   cancellation. A cancelled P request with both a CPU receive and an outgoing
   transfer retains its blocks until both directions complete.

A rejected retry sharing an admitted request's transfer ID does not own that
receive. Its cleanup must preserve the original mapping and cannot release the
producer's blocks while the WRITE is pending. Rejection before any receive was
admitted still releases the producer normally.

If posting, fencing or notification fails, worker polling raises the recorded
error. It does not send a successful ACK for unfenced writes. This is fail-stop,
not a transparent request retry: a dead peer can leave blocks held until
coordinated restart. Heartbeats and timeouts do not fence WRITE operations.
Restart both peers together after replacing a worker; retained connections do
not provide transparent peer recovery.

Check `/proc/<worker-pid>/limits` for the actual process's memlock allowance,
and use node-local, version-specific AITER JIT caches on both peers. The tested
setup used unlimited worker memlock and unmodified vLLM Router0.1.17. No private
Router patch is required.

The configured two-GPU ROCm RDMA contract suite is:

```sh
MORIIO_DUMMY_E2E_BACKEND=rdma MORI_DISABLE_AUTO_XGMI=1 MORI_RDMA_TC=104 \
  .venv/bin/python -m pytest -v -s \
  tests/v1/kv_connector/moriio_integration/test_write_dummy_e2e_rocm.py
```

Use the traffic class appropriate to the cluster;104 is the validated test
environment's value. The suite covers READ compatibility, normal WRITE,
corrupted-state negative controls, submission failure and receiver abort.
Historical runs used two GPUs on one host and a reduced model with
FULL_DECODE_ONLY fallback. Delaying terminal delivery does not prove RDMA
physically remains in flight. Exact-source cross-node fault qualification
remains pending; the split itself introduces no new GPU result.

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
- `notify_port`: TCP port used for control and synchronization messages between prefiller and decoder. Used differently in the two modes:
    - WRITE mode: **Block allocation:** the decoder notifies the prefiller about its block ids, so the prefiller can push its computed KV blocks into the correct place on the decoder instance. **Completion:** once all blocks have been transferred, the prefiller notifies the decoder that it's safe to use its blocks.
    - READ mode: **Completion:** once the decoder has read all blocks from the prefiller, it notifies the prefiller so it can free its KV cache blocks.

- `alloc_signal` (WRITE mode, optional, set the same value on prefiller and decoder): by default the decoder allocates a request's KV blocks as soon as the request arrives, and holds them while the prefiller still queues, restores and computes it. With `"prefill_finish"` the decoder allocates only when the prefiller has computed the request (its per-layer writes wait for the block list, as they already do when the decoder is out of blocks); with `"prefill_admit"` when the prefiller first allocates the request. Until then the decoder scheduler skips the request and it holds no blocks.
    - `alloc_signal_port_offset` (default `500`): the decoder scheduler listens on `notify_port + alloc_signal_port_offset`.
    - `alloc_signal_max_wait` (seconds, default `900`): a request without a signal for this long is allocated as in the default mode.
    - A configured listener that cannot bind fails startup. Local send failures are retried by subsequent scheduler steps for up to `defer_timeout`; cancellation or transfer cleanup removes pending retries. Successful enqueue is not a delivery acknowledgment, so the decoder's maximum-wait fallback still applies.

!!! note
    `notify_port` is used as a *base* port: each (DP rank, TP rank) pair within an instance uses `notify_port + offset` where the offset is based on the rank. Make sure the range starting at `notify_port` is free on the host.

### Hybrid attention and recurrent state

WRITE mode supports hybrid attention plus Mamba/KDA models, including DSpark. Use matching cache layouts on both instances, `--mamba-cache-mode align`, and `read_mode: false` in each instance's `kv_connector_extra_config`. Both peers must support hybrid WRITE. Ordinary sliding-window attention is supported within this grouped hybrid path; ordinary sliding-window WRITE without Mamba/KDA and hybrid speculative methods other than DSpark remain unsupported.

For DSpark, configure the same draft model on both instances through `--speculative-config`. Target and draft attention groups retain their own block IDs and token spans; only the running recurrent state is transferred, not speculative scratch slots. The producer transfers the state after the first N-1 prompt tokens, and the consumer recomputes the last prompt token. Convolution and SSM transfers must both finish before the layer is complete.

Hybrid READ supports packed Mamba/KDA groups and separate target/draft attention groups. Configure the same DSpark draft and cache layout on both peers, and retain `enable_kv_transfer` for draft groups. Multiple-attention-group READ requires both peers to support the grouped payload: attention groups first, followed by Mamba groups. Each attention group uses its own block size and DCP sharding; sliding-window groups transfer the retained producer prompt span without consumer speculative tail blocks. Only the running Mamba state is transferred. Single-attention-group READ and WRITE keep their existing payload formats.

### Kimi-K3 specialized decode

Kimi-K3 on MI355X supports specialized decode on built-in MoRIIO READ and WRITE consumers. Set `--additional-config '{"decode_backend":"latency_specialized"}'` on the consumer and keep the producer on the default `decode_backend=auto`.

Use matching transfer modes and cache layouts. See [supported deployments](https://github.com/vllm-project/vllm/blob/main/vllm/models/kimi_k3/amd/specialized_decode/README.md#supported-deployments) for the hardware, state dtype, and execution requirements.

### Different prefill and decode TP sizes

In WRITE mode, the prefill and decode instances can use different tensor-parallel sizes, as long as one is a multiple of the other. Each prefill rank writes its shard into the decode ranks that hold it:

- With a larger decode TP size, MLA latents and replicated KV heads are copied to every decode rank that needs them, while split KV heads and Mamba/KDA state are sliced so that each decode rank receives its own part.
- With a larger prefill TP size, the prefill ranks feeding a decode rank write their parts side by side into its blocks. Identical copies (MLA latents, replicated KV heads) are written once.

The number of KV heads must be a multiple or a divisor of each TP size. Blocks are copied as units, so both instances must use the same number of tokens per attention block. Hybrid models size attention blocks to the per-rank recurrent state; with MLA attention (e.g. Kimi-Linear) that size changes with the TP size, so pass the same `--block-size`, at least the larger of the two automatic sizes, to both instances. Mismatched block sizes fail with an error naming the layer. Both instances must advertise their KV head and recurrent-state layouts in the MoRIIO handshake, so they must run a vLLM version with this support; otherwise a transfer between different TP sizes fails with an error naming the layer.

!!! note
    On a single node with the xGMI backend, a larger decode TP size does not work yet: MoRI cannot open a session from a prefill rank to memory on a decode rank's second or later visible GPU when the prefill rank sees fewer GPUs, and the transfer fails with an error naming the decode rank. A larger prefill TP size works on xGMI, and the RDMA backend is not affected.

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

### RDMA registration counts KV memory twice

Some AMDGPU drivers count NIC-registered HIP allocations again against the
process's GPU allocation limit. MoRI's HIP GEM allocator avoids this accounting
path by importing GEM buffers through DMA-BUF. This still uses RDMA for transfer.

With a MoRI build that provides `make_hip_gem_mem_pool` (ROCm/mori#1051), set
`"use_dmabuf_kv": true` in the MoRIIO connector's `kv_connector_extra_config`
on both prefill and decode. The default is `false`. The option requires the
`rdma` backend, DMA-BUF-capable RDMA NICs, and access to the GPU render devices.
It does not support XGMI or HIP IPC. `MORI_HIP_GEM_PIN_DEVICE` can select the
NIC MoRI uses for the allocator's residency registration.

The connector retains the memory pool and registered tensors for its lifetime.
Only KV allocations inside the connector's memory-pool context use this
allocator; model weights and normal workspaces keep their original allocator.
Registration rejects KV tensors outside that pool instead of falling back to
the HIP allocation path. Do not combine it with another connector that also
requests a custom memory pool.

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
