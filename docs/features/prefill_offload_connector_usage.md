# PrefillOffloadConnector Usage Guide

`PrefillOffloadConnector` offloads KV cache blocks on disaggregated prefill (P)
instances to a pinned host-DRAM (DDR) pool, reuses cached prefixes across
requests, folds `L` logical transformer layers onto `B` circular GPU HBM slots
per cache role (`MAIN`, `INDEXER`, `SLIDING_WINDOW`) gated by dual stream
events (`d2h_done` and `attn_done`), and exports full-history host-DRAM
descriptors (`P-DDR -> D-GPU`) for downstream decode (D) instances.

## Requirements

- Pure eager execution on disaggregated prefill (P) instances (`--enforce-eager`).
- Tensor Parallelism (`TP`), Pipeline Parallelism (`PP`, requires explicit
  `num_ddr_blocks`), and Data/Expert Parallelism (`DP` / `EP`) are supported.
- Context Parallelism (`prefill_context_parallel_size > 1` or
  `decode_context_parallel_size > 1`) is not supported.

## Basic configuration

### Layerwise HBM slot reuse

```bash
vllm serve <model> \
  --enforce-eager \
  --enable-prefix-caching \
  --kv-transfer-config '{
    "kv_connector": "PrefillOffloadConnector",
    "kv_role": "kv_producer",
    "kv_connector_extra_config": {
      "ddr_capacity_bytes": 68719476736,
      "enable_layerwise_reuse": true,
      "num_layerwise_rooms": 3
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
| `prefetch_window_layers` | `2` | Sliding lookahead window `K` for unrotated KV groups. |
| `enable_layerwise_reuse` | `false` | Fold `MAIN` KV layers onto `num_layerwise_rooms` physical HBM slots. |
| `num_layerwise_rooms` | `3` | Physical HBM slot count (`>= 2`) for rotated `MAIN` KV layers. |
| `enable_indexer_layerwise_reuse` | `false` | Fold `INDEXER` KV layers onto `num_indexer_rooms` physical HBM slots. |
| `num_indexer_rooms` | `num_layerwise_rooms` | Physical HBM slot count (`>= 2`) for rotated `INDEXER` KV layers. |
| `enable_swa_layerwise_reuse` | `false` | Fold `SLIDING_WINDOW` KV layers onto `num_swa_rooms` physical HBM slots. |
| `num_swa_rooms` | `num_layerwise_rooms` | Physical HBM slot count (`>= 2`) for rotated `SLIDING_WINDOW` KV layers. |
| `enable_pd_ddr_bridge` | `false` | Pin completed request blocks in host DRAM and export `DDRLayerRegionDescriptor` / `RequestDDRExport` metadata for zero-copy `P-DDR -> D-GPU` handoff. |
