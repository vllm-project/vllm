# PrefillOffloadConnector Usage Guide

`PrefillOffloadConnector` offloads KV cache blocks on disaggregated prefill (P)
instances to a pinned host-DRAM (DDR) pool, reuses cached prefixes across
requests, filters `MAIN` KV H2D transfers on sparse attention models using
GPU-built `top-k` 3D state masks (`TOKEN_ROW`, `COMPRESSED_STATE_ROW`, or
`BLOCK_KV_HEAD`), and exports full-history host-DRAM descriptors
(`P-DDR -> D-GPU`) for downstream decode (D) instances.

## Requirements

- Pure eager execution on disaggregated prefill (P) instances (`--enforce-eager`).
- Tensor Parallelism (`TP`), Pipeline Parallelism (`PP`, requires explicit
  `num_ddr_blocks`), and Data/Expert Parallelism (`DP` / `EP`) are supported.
- Context Parallelism (`prefill_context_parallel_size > 1` or
  `decode_context_parallel_size > 1`) is not supported.

## Basic configuration

### On-demand sparse KV loading

```bash
vllm serve <sparse-model> \
  --enforce-eager \
  --enable-prefix-caching \
  --kv-transfer-config '{
    "kv_connector": "PrefillOffloadConnector",
    "kv_role": "kv_producer",
    "kv_connector_extra_config": {
      "ddr_capacity_bytes": 68719476736,
      "enable_sparse_load": true,
      "sparse_min_history_tokens": 32768
    }
  }'
```

## Configuration options

Set these options in `kv_connector_extra_config`:

| Option | Default | Meaning |
| --- | --- | --- |
| `ddr_capacity_bytes` | `16 GiB` | Node-wide pinned host-DRAM pool budget, divided across local ranks unless `ddr_bytes_per_rank` is set. |
| `ddr_bytes_per_rank` | `ddr_capacity_bytes // local_ranks` | Explicit host-DRAM budget per local worker rank. |
| `num_ddr_blocks` | Derived from budget | Explicit host-DRAM block count (required when `pipeline_parallel_size > 1`). |
| `share_tp_replicated_ddr` | `true` | Map TP-replicated KV groups (such as MLA and replicated indexers) into one shared POSIX `/dev/shm` pinned region per host. |
| `prefetch_window_layers` | `2` | Sliding lookahead window `K` for auxiliary and dense KV groups. |
| `enable_sparse_load` | `false` | Filter `MAIN` KV H2D transfers using GPU-built `top-k` bitmaps on sparse attention models. |
| `sparse_min_history_tokens` | Model-inferred (`>= 256`) | Minimum matched history tokens `H` required to use on-demand sparse loading. |
| `sparse_lookahead_delta` | Model-inferred | Optional lookahead distance override between producer indexer and consumer main KV layers. |
| `sparse_init_blocks` | Model-inferred | Initial anchor blocks always retained for `BLOCK_KV_HEAD` sparse models. |
| `sparse_local_blocks` | Model-inferred | Trailing local window blocks always retained for `BLOCK_KV_HEAD` sparse models. |
| `enable_pd_ddr_bridge` | `false` | Pin completed request blocks in host DRAM and export `DDRLayerRegionDescriptor` / `RequestDDRExport` metadata for zero-copy `P-DDR -> D-GPU` handoff. |
