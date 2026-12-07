# MooncakeConnector Usage Guide

## About Mooncake

Mooncake aims to enhance the inference efficiency of large language models (LLMs), especially in slow object storage environments, by constructing a multi-level caching pool on high-speed interconnected DRAM/SSD resources. Compared to traditional caching systems, Mooncake utilizes (GPUDirect) RDMA technology to transfer data directly in a zero-copy manner, while maximizing the use of multi-NIC resources on a single machine.

For more details about Mooncake, please refer to [Mooncake project](https://github.com/kvcache-ai/Mooncake) and [Mooncake documents](https://kvcache-ai.github.io/Mooncake/).

## Prerequisites

### Installation

Install mooncake through pip: `uv pip install mooncake-transfer-engine-cuda13`.

vLLM defaults to CUDA 13. On a CUDA 12 environment install `mooncake-transfer-engine` instead — the two are the same release built against different CUDA majors, and the wrong one fails to import with `libcudart.so.<major>: cannot open shared object file`.

Refer to [Mooncake official repository](https://github.com/kvcache-ai/Mooncake) for more installation instructions

## Usage

### Prefiller Node (192.168.0.2)

```bash
vllm serve Qwen/Qwen2.5-7B-Instruct --port 8010 --kv-transfer-config '{"kv_connector":"MooncakeConnector","kv_role":"kv_producer"}'
```

### Decoder Node (192.168.0.3)

```bash
vllm serve Qwen/Qwen2.5-7B-Instruct --port 8020 --kv-transfer-config '{"kv_connector":"MooncakeConnector","kv_role":"kv_consumer"}'
```

### Proxy

```bash
python examples/disaggregated/mooncake_connector/mooncake_connector_proxy.py --prefill http://192.168.0.2:8010 --decode http://192.168.0.3:8020
```

Now you can send requests to the proxy server through port 8000.

For multimodal Encode-Prefill-Decode (encoder embeddings rather than KV
cache), see [ECMooncakeConnector Usage Guide](mooncake_ec_connector_usage.md).

## HiSparse decoding (experimental)

Keep the prefiller's `MooncakeConnector` configuration above. On the decoder,
set `--kv-transfer-config` to:

```json
{
  "kv_connector": "MultiConnector",
  "kv_role": "kv_consumer",
  "kv_connector_extra_config": {
    "connectors": [
      {"kv_connector": "HiSparseConnector", "kv_role": "kv_both",
       "kv_connector_extra_config": {"host_pool_gib": 64}},
      {"kv_connector": "MooncakeConnector", "kv_role": "kv_consumer"}
    ]
  }
}
```

Set `host_pool_gib` to the host-cache capacity in GiB per data-parallel replica.
The prefiller and decoder can use different TP sizes, such as TP2 and TP4.

## Environment Variables

- `VLLM_MOONCAKE_BOOTSTRAP_PORT`: Port for Mooncake bootstrap server
    - Default: 8998
    - Required only for prefiller instances
    - For headless instances, must be the same as the master instance
    - Each instance needs a unique port on its host; using the same port number across different hosts is fine

- `VLLM_MOONCAKE_CONNECTOR_TIMEOUT`: Per-request timeout (in seconds) for MooncakeConnector HTTP calls to the bootstrap server, including prefiller worker registration at startup and metadata queries. (Optional)
    - Default: 30.0
    - Global rank 0 hosts the bootstrap server in the same process that mounts the Mooncake transfer engine's host segment, so a large `MOONCAKE_GLOBAL_SEGMENT_SIZE` can delay responses for several seconds during startup
    - Raise this if bootstrap server timeout warnings appear on hosts with very large host-memory segments
    - Bootstrap registration uses up to 3 attempts internally, with exponential backoff capped at 10 seconds; connection errors and timeouts are both retried
    - Once registration attempts are exhausted the caller raises instead of blocking, so failures surface rather than hanging
    - Metadata queries reuse the same timeout and 3-attempt limit, with a fixed 100ms delay between attempts. If all attempts fail, the error is logged and waiting queries are notified

- `WITH_NVIDIA_PEERMEM`: Selects how mooncake registers GPU memory for RDMA. Read by mooncake, not vLLM.
    - Default: 1, which uses `ibv_reg_mr()` and requires the `nvidia-peermem` kernel module to be loaded
    - Set to 0 to use the DMA-BUF path, which does not need that module. Required on hosts where `nvidia-peermem` is not loaded, such as GB200
    - With the container image, pass it at run time: `docker run -e WITH_NVIDIA_PEERMEM=0 ...`
    - Symptom when left unset on such a host: `Failed to register memory <addr>: Bad address [14]` from `rdma_context.cpp`, and KV transfers fail

- `VLLM_MOONCAKE_ABORT_REQUEST_TIMEOUT`: Timeout (in seconds) for automatically releasing the prefiller’s KV cache for a particular request. (Optional)
    - Default: 480
    - If a request is aborted and the decoder has not yet notified the prefiller, the prefill instance will release its KV-cache blocks after this timeout to avoid holding them indefinitely.
    - When `kv_lease_duration` is set, the lease decides when those blocks are released instead. This timeout still bounds how long a pull waits for a prefill that has not finished.
    - A decoder does not wait out this timeout for a prefill worker that is gone. A pull fails as soon as its connection to the worker closes or is refused, as when the prefill process exits, or after the worker leaves ZMQ heartbeats unanswered for 10 seconds, as when it hangs or its host drops off the network. The failure is handled per `kv_load_failure_policy`.

Compression and `raw_aggregate` use a session helper process per TP rank. The
legacy `KVSERVE_SESSION_PROCESS=0` backend has been removed; unset this variable
to use the helper. Selecting the removed backend raises an error at worker
startup. Native raw Mooncake transport does not use this setting.

## KV Transfer Config

### KV Role Options

- **kv_producer**: For prefiller instances that generate KV caches
- **kv_consumer**: For decoder instances that consume KV caches from prefiller
- **kv_both**: Enables symmetric functionality where the connector can act as both producer and consumer. This provides flexibility for experimental setups and scenarios where the role distinction is not predetermined.

### kv_connector_extra_config

- **num_workers**: Size of thread pool for one prefiller worker to transfer KV caches by mooncake. (default 10)
- **mooncake_protocol**: Mooncake connector protocol. (default "rdma")
- **device_name**: Comma-separated whitelist of RDMA devices (e.g. `"mlx5_0,mlx5_1"`) to restrict topology discovery to. Empty discovers every device. Useful on hosts exposing a mix of InfiniBand and RoCE ports, where both peers must settle on the same link layer.
- **kv_lease_duration**: Seconds the prefiller holds a finished request's KV blocks before the decoder must renew them. (default unset)
    - Unset keeps the fixed `VLLM_MOONCAKE_ABORT_REQUEST_TIMEOUT`.
    - When set, the decoder renews the lease every `kv_lease_duration / 6` seconds from the time the request arrives until its pull settles, and each renewal extends it to at least `kv_lease_duration * 2 / 3` seconds from then, as in [NixlConnector](../design/nixl_kv_cache_lease.md). Blocks of a decoder that crashed are freed within about `kv_lease_duration` seconds, while requests queued on a busy decoder keep their blocks.
    - Set the same value on prefill and decode instances. A decoder without it does not renew, so its requests that wait longer than the lease lose their prefilled KV; a prefiller without it rejects renewals, and the decoder logs a warning. Prefill instances from releases without this option log an error for each renewal they receive, so upgrade them before enabling it on decode instances.
- **bootstrap_server_address**: Optional `"host:port"` of an already running Mooncake bootstrap server. All prefiller ranks register with this endpoint instead of launching an embedded server. The caller owns the server lifetime and must configure the proxy to use the same endpoint. The example proxy assumes the bootstrap server is on the prefiller API host; a different host requires a proxy that supplies that address in `remote_bootstrap_addr`. Omit this option to use the embedded server and `VLLM_MOONCAKE_BOOTSTRAP_PORT`.
- **mamba_checkpoint_backoff**: For a prefix-cached Mamba (recurrent) model, stop the prefiller at the last Mamba prefix-cache checkpoint so the decoder caches that state. (default `false`)
    - Off, P stops at the plain backoff (`N - 1` for Mamba) and D's steps stay decode-only, but D holds no prefix-cached state for the prompt, so a follow-up turn routed straight to D (conditional P/D) recomputes the whole history.
    - On, D recomputes the tail past the checkpoint, up to one checkpoint stride, as a prefill chunk inside its decode steps. Turn it on when follow-up turns go straight to D.
    - P and D must use the same value.
    - Example: `--kv-transfer-config '{"kv_connector":"MooncakeConnector","kv_role":"kv_producer","kv_connector_extra_config":{"mamba_checkpoint_backoff":true}}'`

## Prometheus metrics

The following Prometheus metrics are exported when MooncakeConnector is active, each with the standard `model_name` and `engine` labels:

| Metric name | Type | Description |
| ------------- | ------ | ------------- |
| `vllm:mooncake_xfer_time_seconds` | Histogram | Per-transfer copy duration (seconds). |
| `vllm:mooncake_bytes_transferred` | Histogram | Bytes moved per transfer. |
| `vllm:mooncake_num_descriptors` | Histogram | Descriptor count per transfer. |
| `vllm:mooncake_num_failed_transfers` | Counter | Cumulative count of failed KV-block transfers. |
| `vllm:mooncake_num_failed_recvs` | Counter | Cumulative count of failed KV-block receives. |
| `vllm:mooncake_num_kv_expired_reqs` | Counter | Requests whose KV blocks expired on the prefiller before the decoder read them (tracked on the P instance). |

!!! note
    Mooncake is push-based: the prefiller (P) performs the transfer, so the
    three histograms are only populated on P instances, while the decoder (D)
    reports only the failures it observes.

!!! tip
    High `vllm:mooncake_num_kv_expired_reqs` indicates that the prefiller's
    lease duration is too short for your network or workload. Increase
    `VLLM_MOONCAKE_ABORT_REQUEST_TIMEOUT`, or set `kv_lease_duration` on both
    instances so that queued requests keep their blocks.

## Example Scripts/Code

Refer to these example scripts in the vLLM repository:

- [run_mooncake_connector.sh](../../examples/disaggregated/mooncake_connector/run_mooncake_connector.sh)
- [mooncake_connector_proxy.py](../../examples/disaggregated/mooncake_connector/mooncake_connector_proxy.py)

## Optional KV compression

Both P and D must run the compression-enabled connector and the same fixed
profile. Disabled compression uses the native Mooncake path and needs no
compression dependencies.

The current implementation supports dense BF16 FullAttention KV caches, including
FullAttention regions of hybrid models. Other regions use raw transfer,
including SWA layers sharing a group with FullAttention when the hybrid KV
cache manager is disabled.
Compressed P/D requires identical TP and PP sizes and a common logical
block size across FullAttention groups. `kv_both`, MLA, and FP16/FP8
compressed KV are unsupported and fail explicitly. No adaptive selection or
Mooncake Store compression is implemented here.
Sleep mode is unsupported when compression or raw aggregation is enabled;
disabled compression retains native Mooncake's RDMA sleep support.
`kv_lease_duration` is also unsupported with compression or raw aggregation;
leave it unset to retain the existing session timeout. Native Mooncake keeps
its lease-renewal support.
The compression pipeline requires the connector's `LBHNC` (`HND`) layout;
`LBNHC` (`NHD`) is unsupported and rejected before pipeline initialization.
Backend-specific K/V packing (such as B12x planes) and pooled token/state
layouts are rejected. Padding and strided layer views of dense K/V are supported.

The compression runtime, algorithms, Python/CUDA backends and kernel tests are
maintained in [KVServe](https://github.com/hpdss-group/KVServe), outside vLLM.
vLLM adapts cache geometry and retains Mooncake transfer and session ownership.
The adapter requires KVServe runtime API v2 with `resource_requirements` and
`ChunkIO`. Install the same revision on both endpoints in the vLLM environment.

```bash
# CUDA 13; use runtime-cu12 for CUDA 12. Keep the installed vLLM/Torch versions.
uv pip install 'kvserve_v1[runtime,runtime-cu13] @ https://github.com/hpdss-group/KVServe/archive/5efa848bef363a47d82fac0951ccddac409f74f7.tar.gz'
```

The P/D endpoints exchange a versioned descriptor and valid buffer lengths.
Both endpoints must use the same compression profile and transfer protocol
version. Disabled compression imports no KVServe code.

Use the same lossless profile on both workers. Set `kv_role=kv_producer` on P
and `kv_role=kv_consumer` on D.

```json
{
  "kv_connector": "MooncakeConnector",
  "kv_role": "kv_producer",
  "kv_connector_extra_config": {
    "compression": {
      "enable-compression-pipeline": true,
      "split_type": "layer",
      "pipeline": ["codec"],
      "slot_count": 2,
      "logical_blocks_per_chunk": 64
    }
  }
}
```

`logical_blocks_per_chunk` trades codec/IPC overhead against workspace size
and the quantization range. Its current default is 1; the example explicitly
uses 64. `slot_count` controls reusable in-flight buffers. Connector GPU memory
is reserved before automatic KV-cache sizing. With explicit
`kv_cache_memory_bytes`, that value continues to specify KV-cache bytes only;
the connector pool requires additional memory.

Head profiles use `split_type=head` and `score_path` pointing to a finite
layer-by-global-KV-head score matrix. Both workers need identical profile
contents. Channel, token, and tensor quantization axes are supported by Python.
The optional CUDA backend (`KVSERVE_COMPRESSION_BACKEND=cpp`) supports one
FullAttention group and channel/token axes. It needs a matching CUDA toolkit,
C++ compiler, and Ninja, and compiles during cache binding before requests.
It preserves the wire profile of compatible Python configurations.
Its startup probe does not invoke the Python Hadamard stage.

The helper emits a heartbeat; a stalled helper fails the worker rather than
publishing completed blocks. Shutdown waits for a bounded interval and retains
registered buffers if jobs cannot quiesce; vLLM's executor terminates that worker.
Native RDMA submissions are unchanged. TCP submissions use at most 1,024
descriptors and a 64 MiB aggregate target; a larger individual region stays intact.

The supported stage order is `transformer`, `quantizer`, `codec`; stages may
be omitted. ANS alone preserves the KV values exactly. Adding a quantizer is
lossy and can change model outputs. Omitting the pipeline selects a preset
that includes quantization. Evaluate quality with the intended profile.
Setting `enable-compression-pipeline=false` restores native raw transfer. The separate
`raw_aggregate` transport gathers and scatters raw KV without transformation,
quantization, or ANS. It uses the same helper and slot lifecycle.
