# Disaggregated Prefilling (experimental)

This page introduces you to the disaggregated prefilling feature in vLLM.

!!! note
    This feature is experimental and subject to change.

## Why disaggregated prefilling?

Two main reasons:

- **Tuning time-to-first-token (TTFT) and inter-token-latency (ITL) separately**. Disaggregated prefilling put prefill and decode phase of LLM inference inside different vLLM instances. This gives you the flexibility to assign different parallel strategies (e.g. `tp` and `pp`) to tune TTFT without affecting ITL, or to tune ITL without affecting TTFT.
- **Controlling tail ITL**. Without disaggregated prefilling, vLLM may insert some prefill jobs during the decoding of one request. This results in higher tail latency. Disaggregated prefilling helps you solve this issue and control tail ITL. Chunked prefill with a proper chunk size also can achieve the same goal, but in practice it's hard to figure out the correct chunk size value. So disaggregated prefilling is a much more reliable way to control tail ITL.

!!! note
    Disaggregated prefill DOES NOT improve throughput.

## Usage example

Now supports 9 types of connectors:

- **ExampleConnector** is a disk-backed connector for testing and debugging only. See the [offline example](../examples/disaggregated/example_connector.md). For production disaggregated prefilling, use a connector such as [NixlConnector](nixl_connector_usage.md) or [MooncakeConnector](mooncake_connector_usage.md).
- **LMCacheConnectorV1**: refer to [examples/disaggregated/lmcache/disagg_prefill_lmcache_v1/disagg_example_nixl.sh](../../examples/disaggregated/lmcache/disagg_prefill_lmcache_v1/disagg_example_nixl.sh) for the example usage of LMCacheConnectorV1 disaggregated prefilling which uses NIXL as the underlying KV transmission. LMCache also offers a multi-process (MP) mode via `LMCacheMPConnector`, where a standalone `lmcache server` holds the KV cache shared by one or more vLLM instances; see the [LMCache examples](../../examples/disaggregated/lmcache/README.md) and the [LMCache docs](https://docs.lmcache.ai) for setup.
- **NixlConnector**: refer to [tests/v1/kv_connector/nixl_integration/run_accuracy_test.sh](../../tests/v1/kv_connector/nixl_integration/run_accuracy_test.sh) for the example usage of NixlConnector disaggregated prefilling which support fully async send/recv. For detailed usage guide, see [NixlConnector Usage Guide](nixl_connector_usage.md). For feature compatibility details, see [NixlConnector Compatibility Matrix](nixl_connector_compatibility.md). You may specify one or multiple NIXL transfer backends, such as:

  ```bash
  --kv-transfer-config '{"kv_connector":"NixlConnector","kv_role":"kv_both", "kv_buffer_device":"cuda", "kv_connector_extra_config":{"backends":["UCX", "GDS"]}}'
  ```

- **MooncakeConnector**: refer to [examples/disaggregated/mooncake_connector/run_mooncake_connector.sh](../../examples/disaggregated/mooncake_connector/run_mooncake_connector.sh) for the example usage of MooncakeConnector disaggregated prefilling. For detailed usage guide, see [MooncakeConnector Usage Guide](mooncake_connector_usage.md). For multimodal encoder-cache transfer, see [ECMooncakeConnector Usage Guide](mooncake_ec_connector_usage.md).
- **MoRIIOConnector** (ROCm only): see [MoRI-IO Usage Guide](moriio_connector_usage.md) for example usage and detailed documentation.
- **MultiConnector** accepts an ordered list of connector configurations in `kv_connector_extra_config`. This test configuration combines `NixlConnector` with the testing-only `ExampleConnector`.

  ```bash
  --kv-transfer-config '{"kv_connector":"MultiConnector","kv_role":"kv_both","kv_connector_extra_config":{"connectors":[{"kv_connector":"NixlConnector","kv_role":"kv_both"},{"kv_connector":"ExampleConnector","kv_role":"kv_both","kv_connector_extra_config":{"shared_storage_path":"local_storage"}}]}}'
  ```

  Each child connector inherits the parent `engine_id` unless its configuration
  explicitly sets `engine_id`.

- **OffloadingConnector**: enable offloading of KV data to CPU memory, customizing the CPU block size (in tokens) and total CPU memory bytes to allocate:

  ```bash
  --kv-transfer-config '{"kv_connector":"OffloadingConnector","kv_role":"kv_both","kv_connector_extra_config":{"block_size": 64, "cpu_bytes_to_use": 1000000000}}'
  ```

  For multi-tier offloading (e.g., CPU + filesystem tier) and the full configuration reference, see the [KV Offloading Usage Guide](kv_offloading_usage.md).

- **FlexKVConnectorV1**: refer to [examples/disaggregated/flexkv_connector/prefix_caching_flexkv.py](../../examples/disaggregated/flexkv_connector/prefix_caching_flexkv.py) for the example usage of FlexKVConnectorV1. FlexKV is a distributed KV Store and multi-level cache management system for ultra-large-scale LLM inference.

  ```bash
  --kv-transfer-config '{"kv_connector":"FlexKVConnectorV1","kv_role":"kv_both"}'
  ```

## Benchmarking long-prefix prefill

`PrefillBenchConnector` fills a synthetic KV prefix so a fixed prompt suffix can attend to a long context.
Set `uncached_prompt_tokens` to a positive integer and disable automatic prefix caching.
Prompts at or below that length are computed in full. Use one output token to measure prefill in isolation.
The connector shares `fill_mean`, `fill_std`, and `startup_fill` with `DecodeBenchConnector`.

```bash
vllm serve "$MODEL" --no-enable-prefix-caching \
  --kv-transfer-config '{"kv_connector":"PrefillBenchConnector","kv_role":"kv_both","kv_connector_extra_config":{"uncached_prompt_tokens":2048}}'
vllm bench serve --model "$MODEL" --dataset-name random \
  --random-input-len 131072 --random-output-len 1 --ignore-eos
```

## Piecewise prefix loading with MultiConnector

By default, `MultiConnector` loads from the first child with a positive hit and
saves through all children. Set `"load_policy": "range_aware"` in
`kv_connector_extra_config` to let ordered children load adjacent ranges of one
prefix. A suffix loader must implement `supports_load_range` and
`update_state_after_alloc_for_range`.

Load ranges follow the scheduler's and each child's alignment requirements.
Multi-source loading is used when compatible ranges cover the longest hit and
the selected sources use compatible load modes. Otherwise, the child with the
longest hit handles the load. Async loading waits for every selected source to
finish before execution resumes.

### Hybrid cache support

Full-attention KV is split by token range. Each sliding-window attention (SWA)
cache group independently selects a source that provides its complete window.
The scheduler finalizes the load plan and window sources using the adopted
prefix length.

Recurrent state and legacy hybrid loaders use the existing single-source load
path, with bounded replay handled by the backend.

## Reusing prefill token ids on decode

!!! note
    This applies to disaggregated prefill and decode serving on the `/v1/chat/completions` and `/v1/responses` endpoints, using a KV connector configured as in the Usage example above. It is experimental and subject to change. Aggregated servers without a connector ignore forwarded ids by default; `--enable-prompt-token-ids` explicitly opts into direct reuse.

In disaggregated serving, the prefill and decode stages both render the chat prompt from `messages` and tokenize it. Because the prefill stage has already produced the token ids, the decode stage can reuse them and skip its own templating and tokenization. The output is otherwise identical to a normal chat completion: it is detokenized to text, and tool and reasoning parsing, streaming, and structured output constraints all still apply.

The token ids are passed to the decode stage through `kv_transfer_params`, the dict already attached to the decode request to coordinate the transfer:

1. Send the prefill request with `return_token_ids` enabled, and read `prompt_token_ids` from the response.
2. Set `kv_transfer_params["prompt_token_ids"]` to those ids on the decode request. `messages` is still required, but its content is not tokenized when reuse is enabled.

```python
prefill = client.chat.completions.create(
    model=model,
    messages=messages,
    extra_body={
        "return_token_ids": True,
        "kv_transfer_params": {"do_remote_decode": True},
    },
)
ids = prefill.prompt_token_ids

decode = client.chat.completions.create(
    model=model,
    messages=messages,
    stream=True,
    extra_body={
        "kv_transfer_params": {"do_remote_prefill": True, "prompt_token_ids": ids}
    },
)
```

If `messages` has non-text content, or `echo` or `return_prompt_text` is set, the ids are ignored and `messages` is rendered instead, so it must match the prefill request. On a server without a KV connector, the ids and any accompanying `prompt_features` are also ignored by default and `messages` is rendered. Set the frontend flag `--enable-prompt-token-ids` to honor the ids without a connector only when callers are trusted to supply ids matching the model tokenizer and rendered prompt. Offload-only connectors, including `OffloadingConnector`, `LMCacheMPConnector`, `SimpleCPUOffloadConnector` and `HiSparseConnector`, do not implicitly enable reuse: local cache offload does not establish that a caller rendered the same prompt. This includes `OffloadingConnector` deployments that use its P2P tier for disaggregated prefill and decode, which need `--enable-prompt-token-ids` to keep reusing the ids. A `MultiConnector` with at least one non-offload connector retains connector-backed reuse. A GPU-less render server started with `vllm launch render` has no KV connector, so it needs `--enable-prompt-token-ids` to reuse the ids. When reuse is enabled, `kv_transfer_params["prompt_token_ids"]` must be a non-empty list of non-negative integers, or the request fails with HTTP 400, as it always does on `/v1/chat/completions/batch`. Public gateways should strip `kv_transfer_params` from untrusted client traffic rather than rely on the server's connector choice.

!!! warning "Behavior change for aggregated servers without a KV connector"
    Forwarded `prompt_token_ids` used to be honored on any server. They are now ignored unless the server has a connector that supports prompt-id reuse or is started with `--enable-prompt-token-ids`. Offload-only configurations are included in the ignore path. A deployment that forwards ids to an aggregated server, such as a KV-cache-aware router that tokenizes once, goes back to rendering and tokenizing `messages` after the upgrade. The request still succeeds, but `usage.prompt_tokens` can differ from the forwarded list, and a one-time warning names `--enable-prompt-token-ids`. Start the server with that flag to keep reusing the ids.

`prompt_features` (forwarded multimodal tensors) additionally require `--enable-prompt-token-ids` even on a decode worker: connector-backed reuse covers text ids only, and forwarded tensors skip `--limit-mm-per-prompt` and `--trust-request-mm-kwargs`. When the features are not honored, both keys are consumed and `messages` is rendered, so no half-forwarded payload reaches the engine.

### Forwarding multimodal features (`prompt_features`)

A router that already rendered the prompt — including multimodal preprocessing — can forward the render result alongside the ids, so media requests skip templating, tokenization and multimodal preprocessing on the decode side too (one render per request). Render first (the render endpoints return a `GenerateRequest` with `token_ids` and `features`), then forward both on the decode request:

```python
rendered = client.post(
    "/v1/chat/completions/render",
    json={
        "model": model,
        "messages": messages,
        "return_token_ids": True,
        # "tensors" by default; "none" strips kwargs_data/mm_metadata from
        # `features` for cache-aware routers that only need the layout
        "mm_payload": "tensors",
    },
).json()

decode = client.chat.completions.create(
    model=model,
    messages=messages,
    stream=True,
    extra_body={
        "kv_transfer_params": {
            "do_remote_prefill": True,
            "prompt_token_ids": rendered["token_ids"],
            "prompt_features": rendered["features"],
        }
    },
)
```

`prompt_features` uses the same `MultiModalFeatures` schema as the [Generate API](../serving/online_serving/token_in_token_out.md):

| Field | Type | Description |
| --- | --- | --- |
| `mm_hashes` | `dict[str, list[str]]` | Per-modality item hashes, used for processor-cache lookup. |
| `mm_placeholders` | `dict[str, list[PlaceholderRangeInfo]]` | Per-modality placeholder ranges (`offset`, `length`) in the token sequence. Must stay within `prompt_token_ids`. |
| `kwargs_data` | `dict[str, list[str \| None]]` | Per-modality serialized tensor data (base64 `MultiModalKwargsItem`). On `/inference/v1/generate`, `None` entries are resolved from cache; on the chat path, an item with no tensor, no reference and no metadata makes the server render `messages` instead, since it may never have cached that image. |
| `mm_metadata` | `dict[str, list[str \| None]]` | Per-modality metadata-only items (no inline tensor, no reference). They need a server started with `--allow-missing-mm-embeddings`, plus either `ec_transfer_params` on an EC consumer or the remote-prefill handoff (`kv_transfer_params.do_remote_prefill=true`) on a KV consumer. |

Shared-memory cache handles are process-local: `verify_signature` checks a handle against the
key index of the process that published it, so a handle from a separate render server is always
rejected with HTTP 400. A deployment whose renderer runs in another process (for example an
llm-d router rendering on a prefill pod) therefore forwards full tensors, not handles; handles
only pay off when renderer and worker share one `--mm-processor-cache-type shm` region.

The payload goes through the same checks as the Generate API's `features` field: placeholder bounds; for metadata-only items, the consumer requirement and transferred-KV coverage; the multimodal processor's preprocessed-input validation; and shared-memory cache-handle authentication (`--mm-processor-cache-type shm`). Violations fail with HTTP 400 before the engine sees the request. When shared-memory processor caching is enabled, `kwargs_data` items carrying SHM handles must originate from this deployment's render responses — forged handles are rejected.

Notes:

- `prompt_features` without `prompt_token_ids` is ignored (with a server-side warning) — forward both or neither.
- The Harmony (GPT-OSS) chat path does not support forwarded features; the ids are ignored there and `messages` are re-rendered.
- When absent, behavior is unchanged: media requests fall back to rendering from `messages` on the decode side.

## Generate API output modes

When the prefill and decode stages use the [Generate API](../serving/online_serving/token_in_token_out.md) (`/inference/v1/generate`), only the decode response reaches the client, so set `output_mode` on the decode request only. A proxy that reuses the client's request body for the prefill request must reset `output_mode` to `tokens` there. A prefill instance started with `--tokens-only` has no tokenizer and rejects `output_mode: "text"` with a 400.

A decode instance that returns text needs a tokenizer, so start it with `--enable-scale-out` and without `--tokens-only`. Prefill instances can keep `--tokens-only`.

## KV cache checksums

Set `"enable_kv_checksum": true` in `--kv-transfer-config` to verify transferred KV blocks across prefill and decode instances.
The producer computes per-block checksums after prefill completes, and the consumer computes checksums on the loaded blocks and compares them against the producer values.
A checksum mismatch or an unverified load follows `kv_load_failure_policy` (`"fail"` or `"recompute"`).

Enable `enable_kv_checksum` on both the producer and the consumer:

```bash
# Producer (prefill)
vllm serve <MODEL> \
  --kv-transfer-config '{"kv_connector":"NixlConnector","kv_role":"kv_producer","enable_kv_checksum":true}'

# Consumer (decode)
vllm serve <MODEL> \
  --kv-transfer-config '{"kv_connector":"NixlConnector","kv_role":"kv_consumer","enable_kv_checksum":true,"kv_load_failure_policy":"fail"}'
```

Notes and current limits:

- **Connector support:** Connectors that forward `kv_transfer_params` (such as `NixlConnector` pull mode) carry checksums automatically. `NixlPushConnector` and `MooncakeConnector` carry checksums on their transfer side channels.
- **Topology support** includes different tensor-parallel (TP), pipeline-parallel (PP), prefill context-parallel (PCP) and decode context-parallel (DCP) sizes, block sizes and KV cache layouts. The connector's topology limits still apply. For DCP-sharded groups, workers must split tokens across ranks that hold the same KV heads.
- **Prefix cache hits** must leave the first loaded block aligned with a producer block. With 16 tokens per local block and DCP 2 on the producer, each checksum covers 32 tokens in a sharded group. A consumer with DCP 1 can verify a load starting at token 32. A load starting at token 16 is unverified and follows `kv_load_failure_policy`.
- **Platform requirements:** `enable_kv_checksum` requires Triton on CUDA, ROCm, or XPU.
- **Mamba state support:** Hybrid and Mamba models verify each request's transferred Mamba state slot. Layers that declare TP-sharded components (`MambaSpec.component_specs`, such as Gated Delta Net, Mamba2, linear attention, and short conv) match across different TP sizes and conv state layouts. Other Mamba layers verify when both sides use the same TP size or replicate state across TP, and fail verification otherwise.

## Development

We implement disaggregated prefilling by running 2 vLLM instances. One for prefill (we call it prefill instance) and one for decode (we call it decode instance), and then use a connector to transfer the prefill KV caches and results from prefill instance to decode instance.

All disaggregated prefilling implementation is under `vllm/distributed/kv_transfer`.

Key abstractions for disaggregated prefilling:

- **Connector**: Connector allows **kv consumer** to retrieve the KV caches of a batch of request from **kv producer**.
- **LookupBuffer**: LookupBuffer provides two API: `insert` KV cache and `drop_select` KV cache. The semantics of `insert` and `drop_select` are similar to SQL, where `insert` inserts a KV cache into the buffer, and `drop_select` returns the KV cache that matches the given condition and drop it from the buffer.
- **Pipe**: A single-direction FIFO pipe for tensor transmission. It supports `send_tensor` and `recv_tensor`.

!!! note
    `insert` is non-blocking operation but `drop_select` is blocking operation.

Here is a figure illustrating how the above 3 abstractions are organized:

![Disaggregated prefilling abstractions](../assets/features/disagg_prefill/abstraction.jpg)

The workflow of disaggregated prefilling is as follows:

![Disaggregated prefilling workflow](../assets/features/disagg_prefill/overview.jpg)

The `buffer` corresponds to `insert` API in LookupBuffer, and the `drop_select` corresponds to `drop_select` API in LookupBuffer.

Now every process in vLLM will have a corresponding connector. Specifically, we have:

- Scheduler connector: the connector that locates in the same process as the scheduler process. It schedules the KV cache transfer ops.
- Worker connectors: the connectors that locate in the worker processes. They execute KV cache transfer ops.

Here is a figure illustrating how the above 2 connectors are organized:

![Disaggregated prefilling high level design](../assets/features/disagg_prefill/high_level_design.png)

The figure below shows how the worker connector works with the attention module to achieve layer-by-layer KV cache store and load:

![Disaggregated prefilling workflow](../assets/features/disagg_prefill/workflow.png)

## Third-party contributions

Disaggregated prefilling is highly related to infrastructure, so vLLM relies on third-party connectors for production-level disaggregated prefilling (and vLLM team will actively review and merge new PRs for third-party connectors).

We recommend three ways of implementations:

- **Fully-customized connector**: Implement your own `Connector`, and call third-party libraries to send and receive KV caches, and many many more (like editing vLLM's model input to perform customized prefilling, etc.). This approach gives you the most control, but at the risk of being incompatible with future vLLM versions.
- **Database-like connector**: Implement your own `LookupBuffer` and support the `insert` and `drop_select` APIs just like SQL.
- **Distributed P2P connector**: Implement your own `Pipe` and support the `send_tensor` and `recv_tensor` APIs, just like `torch.distributed`.
