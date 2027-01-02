# KV Offloading Usage Guide

This guide covers configuration of the [`OffloadingConnector`](disagg_prefill.md), which extends the prefix cache by offloading completed KV blocks to slower but larger tiers (CPU host memory, plus optional secondary tiers) as they are produced. Hits in the offload tiers are promoted back to GPU on demand. Transfers between GPU and CPU use DMA (`cudaMemcpyAsync`) and run asynchronously alongside model computation, so offloading adds minimal CPU- and GPU-core overhead.

!!! note
    The `OffloadingConnector` currently supports CUDA, ROCm, and XPU only.

## Overview

Three specs are available, selected by the `spec_name` key in `kv_connector_extra_config`:

- `CPUOffloadingSpec` (default): single CPU tier. Completed GPU blocks are copied into pinned host memory.
- `TieringOffloadingSpec`: multi-tier. A CPU primary tier plus one or more secondary tiers.
- `FSOffloadingSpec`: single file tier with direct GPU access. Blocks move between GPU memory and files without staging through host memory. See [Direct Storage Setup](#direct-storage-setup).

Within `TieringOffloadingSpec`, only the CPU primary tier has direct GPU access. Secondary tiers cannot read from or write to GPU memory; all GPU↔secondary transfers are staged through the CPU primary tier.

```mermaid
flowchart LR
    GPU <--> CPU["CPU primary tier"]
    CPU <--> S0["Secondary tier 0"]
    CPU <--> S1["Secondary tier 1"]
    CPU <--> SN["..."]
```

## Loading a prefix from CPU and another connector

`OffloadingConnector` can share a load with another range-capable connector
when it covers all full-attention KV cache groups (at least one exact
`FullAttentionManager`) and every other offloaded group uses the exact
`SlidingWindowManager` or `MambaManager` class (subclasses are rejected). This
includes both `CPUOffloadingSpec` and `TieringOffloadingSpec`, as well as hybrid
models whose sliding-window groups are replayed rather than offloaded. On hybrid
models, `MultiConnector` assigns full-attention token ranges across connectors
and delegates each sliding-window or Mamba group at the prefix end to one
connector that holds it. Enable
[piecewise prefix loading](disagg_prefill.md#piecewise-prefix-loading-with-multiconnector)
by setting `"load_policy": "range_aware"` in the parent `MultiConnector`'s
`kv_connector_extra_config`. List `OffloadingConnector` first to prefer the CPU
cache.

For example, suppose the GPU already holds blocks 0–1, the CPU cache covers
blocks 0–7, and the next connector can supply blocks 0–9. The CPU restores
blocks 2–7 and the next connector loads blocks 8–9. Both transfers use the
same GPU block table. With asynchronous loads, decoding waits for both.

Both connectors must support range loading and agree on synchronous or
asynchronous loading. Leave `sync_load_budget_bytes` at its default of `0`
when pairing CPU offload with an asynchronous source. If the two sources
cannot share the load, `range_aware` selects the longest single-source hit.
Without `load_policy`, the first connector with a hit serves the load.

## Support Matrix

What works with each offloading mode, for the KV cache layout vLLM picks by default. CPU is `CPUOffloadingSpec`; Tiered is `TieringOffloadingSpec`, either storing each worker's pages as they are (direct, the default) or with [`"canonical_layout": true`](#canonical-layout). Each cell names its evidence:

- Reload validated: a test or a reported run stored the blocks, loaded them back after they left the GPU prefix cache, and checked the output.
- Mapping test only: tests of the canonical mapping (including byte or file round trips through it) pass, but no completed reload is recorded.
- Registration test only: a test checks how the connector registers the KV cache tensors, but nothing was stored and reloaded.
- Not supported: rejected at startup or known to give wrong output.
- Not yet validated: nothing covers the combination yet; treat it as unsupported.

| Model family | CPU | Tiered (direct) | Tiered (canonical) | Restrictions |
| --- | --- | --- | --- | --- |
| Full attention | Reload validated | Reload validated | Reload validated ([#74558](https://github.com/vllm-project/vllm/pull/74558)) | Canonical: the KV heads must divide evenly across TP ranks, or TP must be a multiple of the KV head count with each head replicated ([#62160](https://github.com/vllm-project/vllm/pull/62160)); no per-token-head KV cache quantization. |
| Sliding-window attention | Reload validated | Reload validated ([run on #63718](https://github.com/vllm-project/vllm/issues/63718#issuecomment-8202085922)) | Mapping test only | Same as full attention. |
| MLA | Reload validated ([run on #63718](https://github.com/vllm-project/vllm/issues/63718#issuecomment-8202776524)) | Reload validated ([run on #63718](https://github.com/vllm-project/vllm/issues/63718#issuecomment-8202776524)) | Reload validated ([#74558](https://github.com/vllm-project/vllm/pull/74558)) | |
| Sparse MLA (for example DeepSeek-V3.2) | Reload validated with HiSparse only | Not yet validated | Mapping test only | Canonical: shared across TP sizes only at `DCP=1`. |
| Compressed MLA (for example DeepSeek-V4) | Registration test only | Reload validated ([#57145](https://github.com/vllm-project/vllm/pull/57145)) | Not supported | Each block is copied whole, as one region. |
| Mamba/SSM and hybrid models | Reload validated | Reload validated ([run on #63718](https://github.com/vllm-project/vllm/issues/63718#issuecomment-8202776524)) | Not supported | CPU only with the default layout; Tiered (direct) also with `BLHNC` and `BLNHC`, see [KV Cache Layouts](#kv-cache-layouts). |

The compressed-MLA Tiered (direct) result is from [#57145](https://github.com/vllm-project/vllm/pull/57145): DeepSeek-V4.1-Flash at TP4 on 4x H200, eager mode, an 8 GiB CPU tier, `blocks_per_chunk: 1` and an `fs` tier, reloaded from the CPU tier and from the `fs` tier after a server restart. The MLA CPU and Tiered (direct) results are from [a run on one RTX 5090](https://github.com/vllm-project/vllm/issues/63718#issuecomment-8202776524): GLM-4.7-Flash-NVFP4 with the default layout, reloaded from the CPU tier and by a fresh engine from an `fs` tier. The Tiered (direct) result for hybrid models is from the same run, with Nemotron-3-Nano-30B-A3B-NVFP4.

The Tiered (canonical) results are from [a run on 4x A800](https://github.com/vllm-project/vllm/pull/74558#issuecomment-8086039708): tiny_starcoder_py and DeepSeek-V2-Lite, stored in an `fs` tier at TP=4, DCP=2 and read by a fresh engine with another TP and DCP size.

In direct mode the storage namespace includes the KV cache layout ([#55907](https://github.com/vllm-project/vllm/pull/55907)), so instances share a secondary tier only when their layouts match; otherwise they miss each other's blocks. Canonical blocks use the canonical format identity instead.

## Per-request load control

Individual requests can cap how many tokens are loaded from offloaded storage
by setting `max_load_tokens` in `kv_transfer_params`. The cap applies to tokens
beyond those already available in the GPU prefix cache. Set it to `0` to
disable external loading for the request:

```json
{
  "kv_transfer_params": {
    "max_load_tokens": 0
  }
}
```

GPU prefix-cache reuse remains enabled, and tokens beyond the aligned load cap
are recomputed. Omitting the field leaves loading uncapped. The value must be a
non-negative integer; invalid values are ignored. Positive caps are rounded
down to a boundary supported by the configured KV cache groups. Offloading
remains enabled unless it is controlled separately with `max_offload_tokens`.

!!! warning
    `max_load_tokens` is experimental and subject to change.

`kv_load_tiers` continues to select secondary tiers. CPU is always included:
it can satisfy a resident hit directly and is the required staging tier for
secondary-to-GPU loads. Consequently, an empty tier list allows CPU hits but
does not query any secondary tier.

## Terminology: Chunks

The unit of operation is a **chunk** — a fixed-size piece of KV data covering a group of tokens. By default, a chunk maps to a single accelerator block. A configurable `blocks_per_chunk` parameter allows larger chunks, yielding larger I/Os to the host and secondary tiers.

For a CPU-only tier with mixed TP-replicated and split groups on one node using
`mp`, slots hold the largest single group copy, including alignment padding.
A replicated key uses one shared slot. Rank slices of a split key pack into
each slot when they fit; larger slices use one slot per rank.
All groups share the byte budget and eviction policy. Each key releases all its
slots together. A small group can still leave padding inside a slot.
The CPU tier metrics count these physical slots, so a key of a split group can
count as several.

## Hybrid attention and recurrent models

With prefix caching enabled, the CPU tier can
restore retained prompt-tail checkpoints between full-attention block
boundaries, including with decode context parallelism (DCP). Use
`blocks_per_chunk: 1` and a `prefix_match_unit` supported by the model's KV
cache groups. Under DCP, each recurrent block must divide the full-attention
block, and the hash unit must be divisible by the DCP size.

Partial-tail reuse follows the hit alignment and the EAGLE/MTP hash lookahead
resolved by the core prefix cache.

For hybrid full-attention and sliding-window models, a request can reach
its first reusable block boundary during generation. With
`offload_prompt_only: false`, `store_trigger: on_compute`, one block per
chunk and `prefix_cache_retention_interval=0`, the connector also checks
the last aligned decode boundary on a normal stop, length limit,
repetition stop or abort. This includes stop strings detected by the
output processor. The connector checks regular and sparse sliding windows
even after a preemption and restart. It skips resumable streaming requests
and DFlash windows. The connector does not pin GPU pages. It skips a
window if any page is missing or has been reassigned.

## Single-Tier Setup (CPU Only)

```bash
vllm serve <model> \
  --kv-transfer-config '{
    "kv_connector": "OffloadingConnector",
    "kv_role": "kv_both",
    "kv_connector_extra_config": {
      "block_size": 64,
      "cpu_bytes_to_use": 1000000000
    }
  }'
```

With tensor parallelism on one node and the `mp` backend, the CPU tier stores KV cache groups that are the same on every rank (for example, attention with a single KV head) once in host memory. Groups split across ranks keep one slice per rank. This applies to layer-outer and block-outer GPU caches, including several recurrent states packed into one block. Multi-tier setups use this layout only when every group is replicated.

## Multi-Tier Setup

Set `spec_name` to `"TieringOffloadingSpec"` and supply a `secondary_tiers` list. Each entry is a dict with a required `type` key plus tier-specific fields (and an optional `module_path` for out-of-tree tiers). The list is ordered: tier 0 is consulted before tier 1, and so on. See [Secondary Tiers](#secondary-tiers) for tier-specific keys.

```bash
vllm serve <model> \
  --kv-transfer-config '{
    "kv_connector": "OffloadingConnector",
    "kv_role": "kv_both",
    "kv_connector_extra_config": {
      "spec_name": "TieringOffloadingSpec",
      "cpu_bytes_to_use": 10737418240,
      "block_size": 16,
      "eviction_policy": "lru",
      "secondary_tiers": [
        {
          "type": "fs",
          "root_dir": "/mnt/kv_cache",
          "n_read_threads": 32,
          "n_write_threads": 16
        }
      ]
    }
  }'
```

Secondary tiers are not supported yet on engines whose workers span several nodes; such an engine fails at startup.

### Background initialization

On CUDA or XPU, set `"async_init": true` in `kv_connector_extra_config` to prepare the
CPU tier in the background. This is supported by both `CPUOffloadingSpec` and
`TieringOffloadingSpec`, and defaults to `false`. Other platforms initialize
synchronously and log a warning.

The engine can serve requests before CPU offloading is ready. Until every worker
finishes pre-faulting and pinning, external lookups miss and no CPU stores are
submitted. With Tiering, P2P and object storage tiers register their memory in
the background after every worker is ready. Filesystem tiers initialize
synchronously. A warming tier skips requests that start during its setup,
including lookups and stores that arrive after it becomes ready. A P2P tier rejects
fetches for skipped prefills for 60 seconds starting with its first poll after
registration. The decoder can then recompute without waiting for a fetch timeout.
An error constructing a tier fails engine startup in either mode. If background
memory registration fails, the engine logs the error and continues with the
remaining tiers. Configurations that include KVCR or a custom tier without
`allows_deferred_primary` use synchronous setup.

During shutdown, a P2P or object storage tier waits up to 5 seconds for an
active memory registration to finish, then up to 3 seconds for in-flight
transfers. If a registration or an object storage transfer is still running, the
engine logs the error and keeps the CPU memory mapped. A P2P tier releases its
remaining transfers instead. `vllm serve` can kill the engine process before these
waits end.

`async_init_pin_pace` controls the pause between background pin calls (default
`2.0`, as a multiple of each call's duration). Preparing memory later does not
reduce its eventual RAM requirement: an insufficient container memory limit can
cause an OOM kill after the server becomes healthy.

An engine can pass `/health` while a P2P tier is still preparing for handoff.

## Direct Storage Setup

Set `spec_name` to `"FSOffloadingSpec"` to transfer blocks directly between GPU memory and files under `root_dir`. The worker backend is selected by `fs_backend`:

- `gds` (default): NVIDIA GPUDirect Storage (cuFile). Requires an NVIDIA GPU, `libcufile`, and a GDS-capable filesystem.
- `hipfile`: AMD hipFile. Requires an AMD GPU, ROCm's `libhipfile`, and a filesystem `ais-check` reports as hipFile-capable (xfs or ext4 on local NVMe). hipFile does not yet accept the memory of the extensible KV cache, so this backend turns it off. The size in bytes of an offloaded KV block must be a multiple of 4096.

Both backends disable their library's compatibility mode and, at startup, round-trip one KV block through `root_dir`, so the engine fails to start rather than silently falling back to POSIX I/O through a host bounce buffer.

```bash
vllm serve <model> \
  --kv-transfer-config '{
    "kv_connector": "OffloadingConnector",
    "kv_role": "kv_both",
    "kv_connector_extra_config": {
      "spec_name": "FSOffloadingSpec",
      "fs_backend": "gds",
      "root_dir": "/mnt/nvme/kv_cache",
      "block_size": 64
    }
  }'
```

Files are named by block content hash, so blocks written by an earlier run or by another instance with the same model and parallel configuration are found by an asynchronous on-disk lookup. Set `access_mode` to `read` for an instance that only loads files written elsewhere and never writes; the default, `readwrite`, also stores the blocks it computes. Keys found on disk are remembered in an in-memory LRU index of `fs_index_size` entries so later requests skip the disk lookup; dropping a key from the index does not delete its file.

For direct storage, `llm.reset_prefix_cache(reset_connector=True)` clears the in-memory index and ignores results from file lookups started before the reset, even for requests that continue afterward. Files remain on disk and can be found again.

Use a separate `root_dir` for each weight version or give each version a distinct request `cache_salt`. Changing the salt for new requests does not update requests retained with `mode="keep"`. If you rely on the salt for isolation, finish or abort those requests before switching weights and submit any retries with the new salt.

`FSOffloadingSpec` can publish `BlockStored` KV events (medium `STORAGE`) for blocks it successfully stores. Set `enable_kv_events: true` to opt in. Events are published only when KV cache events are also enabled globally via `--kv-events-config`. Set the optional `locality` key to `LOCAL` or `REMOTE` to describe `root_dir` relative to the publishing vLLM instance. It publishes no `BlockRemoved` events.

## `kv_connector_extra_config` Reference

| Key | Required | Default | Scope | Notes |
| --- | --- | --- | --- | --- |
| `spec_name` | no | `CPUOffloadingSpec` | both | Set to `TieringOffloadingSpec` for multi-tier, or `FSOffloadingSpec` for direct storage. |
| `cpu_bytes_to_use` | yes | — | both | Total bytes of host memory reserved for the CPU tier across all workers (not per-worker). Not used by `FSOffloadingSpec`. When set, it must fit at least one aligned chunk (one per host with a replicated layout). |
| `fs_index_size` | no | `100000` | direct storage | Number of known file keys `FSOffloadingSpec` remembers in memory. |
| `enable_kv_events` | no | `false` | direct storage | Publish `BlockStored` KV events (medium `STORAGE`) for successfully stored blocks. Requires KV cache events to be enabled globally. |
| `locality` | no | unspecified | direct storage | `LOCAL` or `REMOTE` relative to the publishing vLLM instance. Included in the KV events only when explicitly configured. |
| `root_dir` | yes | — | direct storage | Directory holding the block files for `FSOffloadingSpec`. |
| `fs_backend` | no | `gds` | direct storage | Worker backend for `FSOffloadingSpec`: `gds` (NVIDIA cuFile) or `hipfile` (AMD hipFile). |
| `fs_backend_module_path` | no | — | direct storage | Python import path for a custom `FSOffloadingWorker` class named by `fs_backend`. Required only when `fs_backend` is not built-in (advanced). |
| `gds_max_io_threads` | no | `32` | direct storage | Thread pool size for the `gds` backend's cuFile calls. |
| `hipfile_max_io_threads` | no | `32` | direct storage | Thread pool size for the `hipfile` backend's hipFile calls. |
| `block_size` | no | GPU block size | both | Offloaded block size in tokens; must be a multiple of the GPU block size. Mutually exclusive with `blocks_per_chunk`. |
| `blocks_per_chunk` | no | `1` | both | Offloaded chunk size in GPU blocks; must be > 0. Alternative to `block_size` for models whose KV cache groups have different block sizes. |
| `eviction_policy` | no | `lru` | both | Primary tier policy: built-in `lru`/`arc`, or a custom `CachePolicy` name (see [Custom Eviction Policies](#custom-eviction-policies)). |
| `cache_policy_module_path` | no | — | both | Python import path for a custom `CachePolicy` not in the built-in registry. Required only when `eviction_policy` is not built-in and wasn't pre-registered via `CachePolicyFactory` (advanced). |
| `default_retention_ttl_s` | no | `300` | both | Lease TTL in seconds of a `cpu.retain` hint without `ttl_s`. Must be > 0 and at most `3600`. See [CPU hint retention](#cpu-hint-retention). |
| `store_threshold` | no | `0` | single-tier | Min lookups before a block is offloaded. Values ≥ 2 are rejected by `TieringOffloadingSpec`. |
| `max_tracker_size` | no | `max(64000, 4 x CPU chunks)` | single-tier | Max entries in the lookup tracker. |
| `async_init` | no | `false` | both | Prepare the CPU tier in the background; with Tiering, register P2P and object storage memory after every worker is ready. See [Background initialization](#background-initialization). CUDA and XPU only. |
| `async_init_pin_pace` | no | `2.0` | both | Pause after each background pin call, as a multiple of its duration. |
| `secondary_tiers` | no | `[]` | multi-tier | List of secondary tier configs (see below). |
| `tier_poll_interval_s` | no | `0.001` | multi-tier | Pause between tier-poll rounds for tiers that must be serviced between engine steps (currently `p2p`). See [Threading model](#threading-model). Set to `0` to disable the thread and service those tiers once per engine step instead. |
| `offload_prompt_only` | no | `true` | both | If `true`, only prompt (prefill) blocks are offloaded; decode blocks are skipped. Does not apply to `store_trigger="on_preemption"` (and cannot be set explicitly with `on_preemption`). |
| `store_trigger` | no | `on_compute` | all | When to store KV blocks: `on_compute` (eager, default) or `on_preemption` (spill all committed KV blocks only when a request is preempted; matching prefixes remain reusable by any subsequent request). `on_preemption` ignores `offload_prompt_only` (which cannot be set explicitly with `on_preemption`) and is supported by `CPUOffloadingSpec`, `TieringOffloadingSpec` (rejecting writable `p2p` secondary tiers while allowing read-only `p2p` and other built-in secondary tiers such as `fs`, `obj`, and `kvcr`), and `FSOffloadingSpec`. With `FSOffloadingSpec`, reusing GPU blocks from an in-flight spill waits for the conflicting file writes before compute, blocking the step on file I/O. For models with Mamba prefix-caching KV cache groups, `on_preemption` requires `prefix_cache_retention_interval=0` and `blocks_per_chunk=1`. Such a model spills up to its last aligned decode state, and spills nothing if a request is preempted before it has one. It stores no prompt-boundary or finished-request recurrent states. |
| `access_mode` | no | `readwrite` | all | Direction(s) in which this connector's managers may transfer data: `read` serves loads but never accepts stores, `write` accepts stores but never serves loads, `readwrite` does both. Applies to every built-in spec, including `FSOffloadingSpec`. Secondary tiers take their own `access_mode` field. |
| `sync_load_budget_bytes` | no | `0` | both | Per-step budget of KV bytes (per GPU) loaded within the same step, so those requests run immediately instead of waiting a step for an async load. Hits that don't fit the remaining budget, or would leave nothing to compute, stay async. `0` disables. `FSOffloadingSpec` rejects a nonzero value at startup, because a failed file read in the same step would stop the engine. Other specs treat it as `0` for models with Mamba layers (e.g. Qwen3.5). |
| `self_describing_kv_events` | no | `false` | both | Opt-in. When `true` *and* KV cache events are enabled (`--kv-events-config` with `enable_kv_cache_events`), the connector emits self-describing block-granular `BlockStored`/`BlockRemoved` payloads (constituent block hashes, whole-chunk `token_ids`, per-block `block_size`, parent hash, LoRA + group/cache-spec metadata) instead of the placeholder fallback, so external KV-event consumers can index offloaded blocks. The chunks of a store that follow each other share one `BlockStored`, as GPU blocks do, except for the state checkpoints below. Inert unless events are enabled. With `TieringOffloadingSpec`, a CPU promotion is self-describing when a local request observes its primary-tier `HIT` before event translation; otherwise its stored event may retain the placeholder, while a later `HIT` can backfill metadata for removal. Pending-removal/re-promotion races and externally initiated promotions may also produce placeholders, and consumers must ignore removals for unknown hashes. Recurrent (Mamba / linear-attention) state groups announce state checkpoints, with `kv_cache_spec_kind` `mamba`: an offloaded chunk or partial tail holds one recurrent state, valid at its last hash, so its `BlockStored` carries that single hash, its parent hash and an empty `token_ids`. Consumers align it by hash with the attention group's blocks; a hybrid prefix is reusable only up to a boundary where every group has a residency. A sliding-window or chunked-local attention chunk lists the hashes of the blocks after its last null page (a block that was behind the window when the chunk was stored), with the per-block `block_size` and an empty `token_ids`. A promoted chunk stays self-describing while the metadata captured at its store is kept; a chunk with no captured store keeps the placeholder fallback. In chunk mode (`block_size` > GPU block size, or `blocks_per_chunk` > 1), overlapping chunks re-announce shared per-block hashes, so consumers must reference-count (deduplicate) repeated store/remove announcements. |
| `spec_module_path` | no | — | both | Python import path for a custom `OffloadingSpec` not in the built-in registry. Required only when `spec_name` is not built-in (advanced). |
| `canonical_layout` | no | `false` | multi-tier | Store each offloaded block in a common canonical representation instead of each worker's local GPU page (enables sharing across TP and DCP sizes and single-copy storage of replicated KV). Specs that don't support it fail at startup; among the built-in specs, only `TieringOffloadingSpec` does. See [Canonical Layout](#canonical-layout). |

With `store_trigger="on_compute"`, the connector also offers cached attention
chunks to the CPU tier when a request starts or resumes. For example, if the
GPU supplies the first two chunks and the CPU supplies the third, the CPU
tier can refresh all three and restore any missing GPU-served chunks.
Request-level tiers such as P2P can receive these hits. The filesystem tier
only receives newly computed chunks. This behavior is automatic and requires
no additional setting.

## Extra keys in self-describing KV events

`BlockStored.extra_keys` contains one entry per announced hash,
using the GPU event format for LoRA names, multimodal identifiers and relative
offsets, the cache salt on the first block, and prompt-embedding digests.
With lookahead hashing enabled, multimodal offsets and prompt-embedding
digests cover the same lookahead window as GPU events. These fields remain
available when an asynchronous store completes after its request is released.
Recurrent checkpoints carry only the final block's extra keys and lookahead
tokens. If the checkpoint omits the first block, it also drops the cache salt.
Sliding-window and chunked-local stores report extra keys only for
the blocks after the last null page. If the connector did not capture the
windowed store, it emits a placeholder. Placeholder events carry no tokens,
parent hash, or namespace metadata.
For salted namespaces, enable `self_describing_kv_events` in the vLLM deployment.
Event consumers must ignore placeholder stores when matching salted prefixes.

## Canonical Layout

By default, each worker copies its own GPU page to the CPU tier unchanged, so an offloaded block is stored in whatever form that worker happens to hold it.

With `"canonical_layout": true`, workers instead convert their local pages into one common representation, the canonical page: the block's complete KV (every KV head and every token), with each worker writing its slice into a fixed position. The format is versioned and doesn't depend on how a particular engine splits the KV across its workers.

Having a single, well-defined representation enables several things:

- **Sharing across tensor-parallel and decode-context-parallel sizes.** Engines with different TP or DCP sizes that use the same logical offloaded block size (`block_size * dcp_size`), such as a TP=2 prefiller (`block_size=32`) and a TP=4, DCP=2 decoder (`block_size=16`), read and write the same canonical pages, so secondary tiers (FS, object store, P2P) store them under one shared namespace.
- **One copy of replicated KV.** For models where ranks hold identical KV bytes (for example MLA, or GQA with fewer KV heads than TP ranks), the ranks take turns storing each block, so the CPU tier holds one copy instead of one per rank.
- **A well-defined storage format.** The byte layout of an offloaded block is fixed by a format version rather than by the writer's runtime configuration.

```bash
vllm serve <model> \
  --tensor-parallel-size 4 \
  --kv-transfer-config '{
    "kv_connector": "OffloadingConnector",
    "kv_role": "kv_both",
    "kv_connector_extra_config": {
      "spec_name": "TieringOffloadingSpec",
      "cpu_bytes_to_use": 64000000000,
      "canonical_layout": true,
      "secondary_tiers": [{"type": "fs", "root_dir": "/mnt/kv"}]
    }
  }'
```

Enable it on **every** instance that shares a secondary tier. The canonical format identity (format version and KV layout family) is part of the storage namespace, so canonical and direct-layout blocks never mix; an instance without `canonical_layout` doesn't see canonical blocks, and the reverse.

Requirements and limitations:

- Supported layers: full and sliding-window attention, and MLA attention. The KV heads must divide evenly across TP ranks, or TP must be a multiple of the KV head count; then each head is replicated on TP / KV heads ranks, which take turns storing it. Per-token-head KV-cache quantization isn't supported; sparse-attention indexer caches (e.g., DeepSeek-V3.2 DSA) are portable across TP sizes at `DCP=1` only.
- Tensor parallelism and decode context parallelism (DCP) only: pipeline parallelism and prefill context parallelism (PCP) are not supported, and the offload workers must be exactly the TP group. Under DCP, each offloaded block covers `block_size * dcp_size` tokens, `cp_kv_cache_interleave_size` must divide the per-worker GPU `block_size`, and `dcp_size` must divide the KV replication factor across TP (`max(1, tp_size // total_num_kv_heads) % dcp_size == 0` for GQA/MQA, i.e., `tp_size` must be a multiple of `total_num_kv_heads` when `dcp_size > 1`; `tp_size % dcp_size == 0` for MLA).
- Format version upgrades: DCP portability bumped the canonical format from `v2` to `v3` (`v3-nhd` / `v3-hnd`). Because the format version is hashed into the storage namespace, existing `v2` canonical secondary-tier caches are isolated and start cold once after upgrading (direct-layout caches are unaffected).
- Packed cross-layer KV cache layouts are supported when each layer occupies one contiguous byte span per block (such as `BLHNC` and `BLNHC`); layouts that split a layer across multiple spans (such as multi-head `BHLNC` or `LHBNC`) are rejected at startup. Non-MLA single-head `BHLNC` falls back to opaque storage, so it is rejected only for parallelism-agnostic namespaces (while non-certifiable sibling setups store it opaque, and single-head MLA passes). Packed layouts use their own canonical format identity (`v3-blhnc` / `v3-blnhc`), separate from `LBNHC` / `LBHNC`.
- Among the built-in specs, only `TieringOffloadingSpec` supports it. Others, including `CPUOffloadingSpec` and `FSOffloadingSpec`, fail at startup; for direct storage, use `TieringOffloadingSpec` with an `fs` secondary tier instead.
- If `FSOffloadingSpec` wrote blocks with `canonical_layout: true` before it was rejected, give the `fs` tier a fresh `root_dir`. Those files hold a single worker's KV under canonical names, and the `fs` tier skips storing blocks whose files already exist.
- If a layer can't be mapped to the canonical layout, the engine fails at startup with an error that says to remove `canonical_layout`, rather than silently storing non-portable bytes.
- Every load and store goes through a scatter/gather copy instead of a straight page copy, which adds some transfer overhead. Leave it off if you need none of the capabilities above.

## KV Cache Layouts

The connector copies KV cache blocks as raw bytes, so the physical KV cache layout decides what works. vLLM names the six layouts (`KVCacheLayout`) by the order of the axes `[L, B, H, N, C]` (layer, block, head, token, content) in memory.

The layout is chosen once at startup:

- By default the connector asks for `LBHNC`. With HiSparse it asks for the same layout as `HiSparseConnector`: `BLHNC` for MLA models and `BLNHC` for the others ([#73213](https://github.com/vllm-project/vllm/pull/73213)). If the attention backend doesn't support that layout, vLLM logs a warning and uses the backend's first choice.
- `VLLM_KV_CACHE_LAYOUT` overrides the connector's choice. Startup fails if the attention backend doesn't support the layout you set.
- With the extensible KV cache (`--enable-extensible-kv-cache`, on by default on CUDA and ROCm with the V2 model runner), any KV connector limits the choice to the layouts in which each layer's page of a block is one contiguous run: `LBHNC`, `LBNHC`, `BLHNC` and `BLNHC`. Setting `VLLM_KV_CACHE_LAYOUT` to `LHBNC` or `BHLNC` then fails at startup.

### Advanced: support by layout

The `LHBNC` and `BHLNC` rows apply only with the extensible KV cache off.

| Layout | CPU | Tiered (direct) | Tiered (canonical) |
| --- | --- | --- | --- |
| `LBHNC` (the default) | Reload validated | Reload validated | Reload validated ([#74558](https://github.com/vllm-project/vllm/pull/74558)) |
| `LBNHC` | Registration test only | Registration test only | Mapping test only |
| `LHBNC` | Reload validated ([#69883](https://github.com/vllm-project/vllm/pull/69883)) | Reload validated ([run on #63718](https://github.com/vllm-project/vllm/issues/63718#issuecomment-8198847282)) | Not supported, except for MLA with its single KV head |
| `BLHNC` | Reload validated with HiSparse; otherwise registration test only | Reload validated ([run on #63718](https://github.com/vllm-project/vllm/issues/63718#issuecomment-8202085922)) | Mapping test only |
| `BLNHC` | Registration test only | Reload validated ([run on #63718](https://github.com/vllm-project/vllm/issues/63718#issuecomment-8202085922)) | Reload run without an output check ([#77424](https://github.com/vllm-project/vllm/pull/77424#discussion_r5052433355)) |
| `BHLNC` | Registration test only | Registration test only | Not supported, except for MLA with its single KV head |

The `LHBNC` CPU result is from [#69883](https://github.com/vllm-project/vllm/pull/69883): Qwen3-4B on one H100 with `VLLM_KV_CACHE_LAYOUT=LHBNC`, `--no-enable-extensible-kv-cache` and the `TRITON_ATTN` backend (the attention backend must accept `LHBNC`). The `LHBNC` Tiered (direct) result is from [a run on one RTX 5090](https://github.com/vllm-project/vllm/issues/63718#issuecomment-8198847282) with the same settings: Qwen3-0.6B, Gemma-3-1B-it and OPT-125M, stored in an `fs` tier and read by a fresh engine. The `BLHNC` and `BLNHC` Tiered (direct) results are from [a second run](https://github.com/vllm-project/vllm/issues/63718#issuecomment-8202085922) of that setup, with Qwen3-0.6B (BF16) and Qwen3-8B-NVFP4 (FP8 KV cache). It also covers a sliding window: Gemma-3-1B-it with the default layout.

Hybrid models with `BLHNC` and `BLNHC` are validated for Tiered (direct) by [a later run on an RTX 5090](https://github.com/vllm-project/vllm/issues/63718#issuecomment-8241434941): Nemotron-3-Nano (4B and 30B) and LFM3-1.7B, stored in an `fs` tier and read by a fresh engine. [#74055](https://github.com/vllm-project/vllm/pull/74055) had fixed wrong block addresses for these layouts before. The CPU mode alone and `BHLNC` are not yet validated for them. Layout support is tracked in [#63718](https://github.com/vllm-project/vllm/issues/63718).

## CPU hint retention

A request can ask the CPU tier to keep KV resident across requests, or to drop it, with `cpu.*` actions in its KV hints envelope: the `kv_hints` argument of `AsyncLLM.generate`, or the `kv_hints` field of a gRPC `GenerateRequest` to the Rust frontend. Retention is best-effort. The built-in `lru` and `arc` policies evict retained chunks last, only when not enough unretained chunks can be evicted, so stores still succeed when the whole tier is retained. Retention is optional for a custom policy, which can read `chunk.retained` or implement `on_retention_changed`.

```python
from vllm.v1.kv_hints import KvHintAction, KvHintsEnvelope

kv_hints = KvHintsEnvelope(
    protocol_version="0.1",
    message_id="turn-3",
    actions=[
        KvHintAction(
            action_id="retain-1",
            action_type="cpu.retain",
            action_version="1.0",
            payload={"lease_id": "session-42", "ttl_s": 600},
        )
    ],
)
```

| Action | Payload | Effect |
| --- | --- | --- |
| `cpu.retain` | `lease_id`, optional `ttl_s` | When the request finishes, all its complete chunks join the lease, which expires `ttl_s` seconds later. A chunk that the CPU tier does not hold at that time is retained when it is stored. With a request-scoped `cpu.invalidate` in the same envelope, only the chunks that the tier already held join. A retain on a live lease adds the request's chunks and can extend the expiry, never shorten it. |
| `cpu.release` | `lease_id` | Ends the lease when the request arrives, and cancels the retains of that lease that other unfinished requests carry. |
| `cpu.invalidate` | `lease_id`, or `scope: "request"` | With `lease_id`, ends the lease like `cpu.release` and drops its chunks from the CPU tier. With `scope: "request"`, drops the chunks the request stores when it finishes. Either way a chunk that another live lease retains stays, and a chunk in use is dropped once its transfers finish. |

- `lease_id` is a string of 1 to 256 characters. Without one, `cpu.retain` and `cpu.release` use the request's `session_id`, and are skipped when the request has none; `cpu.invalidate` needs it or `scope`.
- A request can carry several `cpu.retain` actions, each with its own `lease_id`. An agent that starts sub-agents from its context can retain the shared prefix once for each of them: the chunks stay retained until the last of these leases ends.
- `ttl_s` is a positive number of seconds, capped at 3600. When it is omitted or `null`, the lease gets `default_retention_ttl_s` from `kv_connector_extra_config` (300 by default).
- `cpu.retain` never makes the tier store a chunk. With a `store_threshold` of 2 or more, the tier does not store a chunk the first time a request brings it, so the new chunks of a session's first turn are retained only from the next turn on, if it comes before the lease ends.
- A lease ends when its TTL passes, on `cpu.release` or `cpu.invalidate`, when the CPU cache is reset, or when a refresh prunes its evicted keys and leaves it with no chunks to track. The tier tracks up to 64,000 leases; a `cpu.retain` that would start another one is dropped. A retain adds missing chunks only while all leases together track fewer of them than the tier has room for, so it can cover just the start of a prompt.
- An envelope whose `protocol_version` is not `0.1` is skipped, and so is a `cpu.*` action of another type, or one whose `action_version` major is not `1`, whose `action_id` repeats an earlier one in the envelope, or whose `lease_id`, `scope` or `ttl_s` is invalid. `vllm:kv_offload_hint_actions` counts each action by outcome (see [KV hint action metrics](#kv-hint-action-metrics)).

`vllm:kv_offload_cpu_cache_retained_perc` reports the share of the tier that live leases hold (see [CPU cache occupancy metrics](#cpu-cache-occupancy-metrics)).

### When to send the hints

A `cpu.retain` on every request gains little over sending no hints, and a large tier can even lose hits, unless a `cpu.invalidate` or `cpu.release` ends the leases of finished sessions. Retained chunks are evicted after all others, and in the usual order among themselves. A chunk joins its lease only when its request finishes, so a tier full of leased chunks evicts the new chunks of running requests first. Most of the gain comes from telling the tier which sessions are over:

- Send `cpu.retain` with every turn of a session, under the session's `lease_id`.
- Send `cpu.invalidate` with that `lease_id` once the session has ended or has compacted its context. You often know that only from its last response, so any later request can carry it. With data parallelism, it has to be a request to the engine that served the session, because each engine has its own leases.
- Put the `cpu.invalidate` first in the envelope. It cancels an earlier `cpu.retain` of the same lease, which matters for the first request after a compaction.
- The tier applies a `cpu.invalidate` when its request arrives, before it looks up the prompt of that request. A prefix that both sessions share is dropped too, unless another live lease retains it.
- Only the CPU copies are dropped. Copies in secondary tiers are kept, so a session that comes back after all can be loaded from there. They are best effort: a store to a secondary tier can fail or be skipped. If there is no secondary tier and the session may come back, send `cpu.release`, and its chunks stay until a store needs the space.
- If you cannot tell when a session ends, send `cpu.retain` only with follow-up turns. The gain is smaller, and there is none once the tier is large.
- Set `ttl_s` longer than the wait for the next turn.

### Retaining a session across a tool call

Send `cpu.retain` with the request that precedes the tool call. If you wait until you submit the tool result, nothing protects the prefix during the call.

This script simulates a weather lookup between two turns of the session `trip`. Without a `lease_id`, each `cpu.retain` uses the `session_id` of its request. The first request of the next session, `recipe`, carries the `cpu.invalidate` that ends the lease of `trip` and drops its chunks from the CPU tier.

Run it on a supported accelerator with 1 GiB of host memory available for KV.

```python
import asyncio

from vllm import AsyncEngineArgs, SamplingParams
from vllm.renderers import ChatParams
from vllm.v1.engine.async_llm import AsyncLLM
from vllm.v1.kv_hints import KvHintAction, KvHintsEnvelope


async def turn(engine, session, request_id, messages, *, ended=None):
    actions = [KvHintAction("retain", "cpu.retain", "1.0", {})]
    if ended is not None:
        end = KvHintAction("end", "cpu.invalidate", "1.0", {"lease_id": ended})
        actions.insert(0, end)
    hints = KvHintsEnvelope("0.1", request_id, actions)
    params = SamplingParams(temperature=0, max_tokens=32)
    chat = ChatParams(chat_template_kwargs={"add_generation_prompt": True})
    _, (prompt,) = await engine.renderer.render_chat_async([messages], chat)
    text = ""
    async for output in engine.generate(
        prompt, params, request_id, session_id=session, kv_hints=hints
    ):
        text = output.outputs[0].text
    print(request_id, text)
    return text


async def main():
    args = AsyncEngineArgs(
        model="Qwen/Qwen2.5-0.5B-Instruct", block_size=16, kv_offloading_size=1
    )
    engine = AsyncLLM.from_engine_args(args)
    try:
        question = "Name one outdoor activity in Seattle in five words."
        trip = [{"role": "user", "content": question}]
        idea = await turn(engine, "trip", "trip-1", trip)
        # The sleep stands in for the tool call.
        weather = await asyncio.sleep(2, result="Heavy rain")
        trip.append({"role": "assistant", "content": idea})
        update = f"Forecast: {weather}. Name one indoor alternative in five words."
        trip.append({"role": "user", "content": update})
        await turn(engine, "trip", "trip-2", trip)

        recipe = [{"role": "user", "content": "List the ingredients for sourdough."}]
        await turn(engine, "recipe", "recipe-1", recipe, ended="trip")
    finally:
        engine.shutdown()


if __name__ == "__main__":
    asyncio.run(main())
```

## CPU cache occupancy metrics

The CPU tier publishes five gauges, and they answer different questions. The `usage` family counts chunks that an unfinished transfer pins, so it drops back to 0.0 once the tier is full of KV that nobody is reading. The resident family counts what the pool holds at all. The retained gauge counts the part of it that a `cpu.retain` lease keeps out of eviction.

| Prometheus metric | Numerator | What it measures |
| --- | --- | --- |
| `vllm:kv_offload_cpu_cache_usage_perc` | Chunks pinned by in-flight stores and loads | Transfer pressure. Sustained values near 1.0 mean stores or promotions may be dropped for lack of room. |
| `vllm:kv_offload_cpu_cache_write_usage_perc` | Chunks pinned by in-flight stores | The store half of the gauge above. |
| `vllm:kv_offload_cpu_cache_read_usage_perc` | Chunks pinned by in-flight loads | The load half of the gauge above. |
| `vllm:kv_offload_cpu_cache_resident_perc` | Allocated chunks minus free chunks | How full the tier is, whatever the chunks are doing: 1.0 means every chunk slot holds KV. |
| `vllm:kv_offload_cpu_cache_retained_perc` | Resident chunks that carry a live lease | The share leases keep alive. It is a subset of the resident share, so subtracting it gives the room an unleased store can still claim. |

All five divide by `cpu_num_chunks`, the chunk slot count from `vllm:kv_offload_config_info`, so a chunk counts once however many leases it carries. A retained gauge that falls while the resident gauge stays near 1.0 means leased KV is being evicted to make room.

## KV hint action metrics

`vllm:kv_offload_hint_actions` counts the KV hint actions the CPU tier acted on, labeled by `action_type` and `outcome`. The `action_type` label is `cpu.retain`, `cpu.release`, `cpu.invalidate`, or `cpu.unknown` for a `cpu.*` type this tier does not know; caller-provided text never becomes a label value.

| Outcome | Meaning |
| --- | --- |
| `applied` | The action parsed and was accepted; a later release can still cancel a pending retain. |
| `ignored` | Unknown action type, unsupported action or protocol version, or a duplicate `action_id`. |
| `rejected` | Malformed payload: invalid lease id, scope or TTL. |

## KV hint key metrics

`vllm:kv_offload_hint_keys` counts the keys of applied `cpu.retain` and `cpu.invalidate` actions, labeled by `action_type` and `outcome`. Each retain lease counts every key of the request once, cached or not, except the ones the request itself invalidates; a lease invalidate counts the keys the lease held, and a request-scoped invalidate counts the keys the request stored.

| Outcome | Meaning |
| --- | --- |
| `applied` | The action covered the key: a retain's lease retains its chunk, or an invalidate drops it now or once its transfers finish. |
| `not_cached` | The chunk is absent or already invalidated. An absent chunk that a retain's lease has room for is retained when it is stored. A request-scoped invalidate also counts a replaced chunk here and leaves its replacement intact. |
| `lease_limit` | A new `cpu.retain` lease hit the active lease limit. |
| `retained` | A `cpu.invalidate` left the key cached because another live lease still retains it. |

## Transfer and lookup metrics

The connector publishes these series with every spec. A load copies KV from the offload medium to GPU memory, and a store copies it the other way. The medium is the CPU tier, or files with `FSOffloadingSpec`.

| Prometheus metric | Type | What it measures |
| --- | --- | --- |
| `vllm:kv_offload_load_bytes_total`, `vllm:kv_offload_store_bytes_total` | Counter | Bytes loaded, bytes stored. |
| `vllm:kv_offload_load_time_total`, `vllm:kv_offload_store_time_total` | Counter | Seconds spent in loads, in stores. |
| `vllm:kv_offload_load_size`, `vllm:kv_offload_store_size` | Histogram | Bytes of each load, of each store. |
| `vllm:kv_offload_lookup_sync_delay_seconds` | Histogram | Time one lookup for a request blocks the scheduler. |
| `vllm:kv_offload_lookup_async_delay_seconds` | Histogram | Time from a request's first deferred lookup until a later lookup resolves or the request finishes. |
| `vllm:kv_offload_allocation_failure_total` | Counter | Times a store found too little room in the offload medium. |
| `vllm:kv_offload_dropped_chunks_total` | Counter | Chunks never stored because a GPU block they come from was reused first. |

A lookup is deferred while its answer is pending, or while a chunk it found cannot be read yet, such as during a promotion from a secondary tier. `vllm:kv_offload_lookup_async_delay_seconds` therefore includes promotion time.

Each worker adds the bytes and seconds of its own transfers, and a failed transfer adds none. Bytes divided by seconds is therefore the average bandwidth of a single transfer on one worker, not of the engine:

```promql
sum(rate(vllm:kv_offload_load_bytes_total[5m]))
  / sum(rate(vllm:kv_offload_load_time_total[5m]))
```

`vllm:kv_offload_total_bytes_total`, `vllm:kv_offload_total_time_total` and `vllm:kv_offload_size` are the older transfer series, labeled by `transfer_type` (`CPU_to_GPU` or `GPU_to_CPU`). Use the `load` and `store` series instead.

The CPU tier adds two series about stores. `vllm:kv_offload_cpu_allocation_size` is a histogram of how many physical slots each store or promotion needs room for. `vllm:kv_offload_stores_skipped_total` counts chunks not stored because they had fewer lookups than `store_threshold`. It exists only if `store_threshold` is 2 or more.

## Tiering metrics

`TieringOffloadingSpec` publishes these series. A promotion copies chunks from a secondary tier to the CPU tier, and a cascade copies them from the CPU tier to a secondary tier. The `tier` label has the values of the [info metric](#info-metric-labels), such as `1:fs`. The first four counters also cover the CPU tier, as `0:primary`.

Chunks that a `p2p` or `kvcr` tier serves to its peers count in the cascade series too. An engine that only serves peers therefore shows `vllm:kv_offload_tiering_active_cascade_jobs` and `vllm:kv_offload_tiering_write_bytes_total` rising with no cascade running.

| Prometheus metric | Type | What it measures |
| --- | --- | --- |
| `vllm:kv_offload_tiering_chunk_queries_total` | Counter | Chunk lookups the tier answered with a hit or a miss. A request counts each chunk once per tier. |
| `vllm:kv_offload_tiering_chunk_hits_total` | Counter | The hits among these lookups. |
| `vllm:kv_offload_tiering_lookup_sync_time_seconds_total` | Counter | Time the tier's lookup calls blocked the scheduler, whatever they returned. |
| `vllm:kv_offload_tiering_lookup_keys_queried_total` | Counter | Keys these calls looked up. |
| `vllm:kv_offload_tiering_lookup_async_delay_seconds` | Histogram | Time from the tier's first undecided answer for a chunk until its hit or miss. |
| `vllm:kv_offload_tiering_read_bytes_total`, `vllm:kv_offload_tiering_write_bytes_total` | Counter | Bytes promoted from the tier, bytes cascaded to it. |
| `vllm:kv_offload_tiering_read_time_total`, `vllm:kv_offload_tiering_write_time_total` | Counter | Seconds of these transfers. Only the built-in `fs` and `obj` tiers measure them, and a tier that reports no time has no series. |
| `vllm:kv_offload_tiering_promotion_latency_seconds` | Histogram | Time from the creation of a promotion job until it completes, including the wait in the tier's queue. Also labeled by `result` (`success` or `failure`). |
| `vllm:kv_offload_tiering_promotion_job_failures_total`, `vllm:kv_offload_tiering_cascade_job_failures_total` | Counter | Failed promotion jobs, failed cascade jobs. |
| `vllm:kv_offload_tiering_promotion_failed_requests_total` | Counter | Requests with a failed promotion. Labeled by `reason` instead of `tier`: `no_space` if the CPU tier had no space for it, at once or after it was admitted, or `transfer_error` if its transfer failed. A request counts once per reason, and so does each fetch of a `p2p` peer. |
| `vllm:kv_offload_tiering_active_promotion_jobs`, `vllm:kv_offload_tiering_active_cascade_jobs` | Gauge | Promotion jobs in flight, cascade jobs in flight. |
| `vllm:kv_offload_tiering_primary_write_usage_perc`, `vllm:kv_offload_tiering_primary_read_usage_perc` | Gauge | Share of the CPU tier's chunks that promotions are writing, that cascades are reading. |
| `vllm:kv_offload_tiering_deferred_release_chunks` | Gauge | CPU chunks of failed promotions, held until the tier can no longer write to them. |
| `vllm:kv_offload_tiering_deferred_release_hold_seconds` | Histogram | How long such chunks were held, observed at their release. |
| `vllm:kv_offload_tiering_backpressure_store_latency_ema` | Gauge | Moving average of the tier's store latency, in seconds per MiB. Only for tiers with a `backpressure` config. |
| `vllm:kv_offload_tiering_backpressure_stores_dropped_total`, `vllm:kv_offload_tiering_backpressure_blocks_dropped_total` | Counter | Stores skipped under back-pressure, chunks in those stores. |

`vllm:kv_offload_tiering_tier_ready` is described under [Readiness Metrics](#readiness-metrics). `vllm:kv_offload_tiering_lookup_sync_delay_seconds` and `vllm:kv_offload_tiering_promotion_allocation_failures_total` are [deprecated](../usage/metrics.md#deprecation-policy).

A chunk is looked up in the CPU tier first and then in the secondary tiers in order, and the first hit ends the search. The hit rate of a tier therefore covers only the chunks that reached it:

```promql
sum by (tier) (rate(vllm:kv_offload_tiering_chunk_hits_total[5m]))
  / sum by (tier) (rate(vllm:kv_offload_tiering_chunk_queries_total[5m]))
```

Reads that run in parallel each add their own seconds, so this query gives the average bandwidth of a single read, not of the tier:

```promql
sum by (tier) (rate(vllm:kv_offload_tiering_read_bytes_total[5m]))
  / sum by (tier) (rate(vllm:kv_offload_tiering_read_time_total[5m]))
```

## Secondary tier metrics

The tiering manager adds a `tier` label to each metric a secondary tier reports.
For example, two KVCR tiers report separate `vllm:kvcr_state` series with
`tier="1:kvcr"` and `tier="2:kvcr"` for the same resource.
Custom tiers must leave `tier` out of their metric definitions and values.

## Info Metric Labels

The connector publishes one Prometheus gauge, `vllm:kv_offload_config_info`, and always sets it to 1. The labels hold static facts of the offloading configuration, so a user reads the resolved numbers instead of the launch flags. The gauge appears from the first scheduler step, so an idle engine exposes no series. Each engine reports its own configuration, and not the instance total.

The gauge holds one series for each configuration that the manager reports. A manager that holds one configuration gives one series. A manager that holds several adds a label of its own, which tells the series apart.

Tier configuration labels are available during background initialization.

| Label | Declared by | Meaning | Notes |
| --- | --- | --- | --- |
| `tier` | `TieringOffloadingSpec` | The tier that this series reports. | `<index>:<type>`. Index `0` is the CPU primary tier, and a secondary tier index starts at 1. `<type>` is the `type` key of the tier config, such as `1:fs`. |
| `cpu_num_chunks` | `CPUOffloadingSpec` or `TieringOffloadingSpec` | Chunk slots in the CPU tier. | Chunks, not GPU blocks. |
| `cpu_blocks_per_chunk` | `CPUOffloadingSpec` or `TieringOffloadingSpec` | GPU blocks in one chunk. | The chunk-to-block conversion factor. Set by `blocks_per_chunk`, or derived from `block_size`. |
| `cpu_kv_cache_size_bytes` | `CPUOffloadingSpec` or `TieringOffloadingSpec` | Size of the CPU tier in bytes. | `cpu_num_chunks` times the bytes of one chunk slot. Each slot is rounded up to the host page size, so this can include padding. |
| `cpu_kv_cache_size_tokens` | `CPUOffloadingSpec` or `TieringOffloadingSpec` | KV tokens the tier holds for requests of `max_model_len` tokens. | Computed like the GPU `kv_cache_size_tokens`. A group with a sliding window keeps a fixed chunk count, so this value can be larger than the byte capacity suggests. Reads `None` when `max_model_len` is 0 or the model has no KV cache group. |

`CPUOffloadingSpec` publishes the four `cpu_` labels on its one series. `TieringOffloadingSpec` publishes them on the `0:primary` series.

The spec declares the label names in the API server process, and the manager fills the values in the engine process. The names of every series bind once, at the declaration. A label that one series owns reads empty on every other series. For a worked example, the `example` secondary tier publishes one label, `example_info`.

A manager adds a label with `config_info_keys()` of its spec and `config_info()` of its own class. A name that a manager fills and the spec does not declare is dropped, and the engine log then holds one warning line.

## Readiness Metrics

`vllm:kv_offload_ready` reads 1 once the connector looks up and stores KV, else 0. Under `async_init` it reads 0 until every worker has finished its setup. Without `async_init` it reads 1 from the first payload.

`vllm:kv_offload_tiering_tier_ready` holds one series for each secondary tier of `TieringOffloadingSpec`, labeled by `tier` as in the table above, and reads 1 once that tier takes lookups and stores. A P2P or object storage tier under `async_init` reads 0 until its background memory registration succeeds. A tier set up in its constructor reads 1 from the first payload. A secondary tier moves its data through the primary tier, so it serves requests only while `vllm:kv_offload_ready` reads 1.

Both gauges are set on every stats payload, so a stale value that reaches an API server late is replaced by the next payload. Within a process a series only goes from 0 to 1. Like the info metric, the series appear from the first scheduler step of the engine, so a missing series means not ready.

## CPU chunk eviction metrics

A chunk residency runs from the completion of a store or promotion to the capacity eviction or invalidation of the chunk. Storing the key again starts a new residency.

A demand is a consumer asking for the chunk: a scheduled CPU-to-GPU load, a peer fetch, or a KVCR pin request. It counts when it is requested, whether or not the transfer later completes. Offering a chunk that is already cached, a cascade, a promotion, and a peer lookup with no fetch are not demands.

| Prometheus metric | Observed | What it measures |
| --- | --- | --- |
| `vllm:kv_offload_cpu_chunk_evictions_total` | Capacity eviction | Physical slots freed by eviction, split by `ever_used`: whether the owning key was demanded at least once. |
| `vllm:kv_offload_cpu_chunk_lifetime_seconds` | Capacity eviction or invalidation | Seconds the residency lasted, split by `reason`: `eviction` or `invalidation`. |
| `vllm:kv_offload_cpu_chunk_idle_before_evict_seconds` | Capacity eviction of a used chunk | Seconds since the last demand. For an unused chunk this equals the lifetime, so it is not observed. |
| `vllm:kv_offload_cpu_chunk_time_to_first_demand_seconds` | First demand of a residency | Seconds from readiness to the first demand. |

A failed or partial store and a cache reset record nothing. All times use the monotonic clock of this engine, never the peer's.

## Custom Eviction Policies

`eviction_policy` resolves through `CachePolicyFactory` (`vllm/v1/kv_offload/cpu/policies/factory.py`), which pre-registers the built-in `lru` and `arc` policies.

### Out-of-tree (recommended)

Implement `CachePolicy` (`vllm/v1/kv_offload/cpu/policies/base.py`) in your own package — no vLLM fork or patch required — and point `kv_connector_extra_config` at it directly:

```json
{
  "cpu_bytes_to_use": 10737418240,
  "eviction_policy": "MyCachePolicy",
  "cache_policy_module_path": "my_package.my_module"
}
```

Custom policies must implement `insert(self, key, chunk, position, req_context)`.
`position` is the key's end-token position in the storing request, or `None` when
the store has none (for example, a promotion for another instance), so a policy can
establish prefix ordering during insertion. Policies that do not use
request-specific insertion ordering can accept and ignore `position` and
`req_context`.

Policies that override `on_request_access(self, keys, positions, req_context)`
receive a mapping from each key with a known position to its end token.

Custom policies must also implement `on_request_finished`, which receives the
request's keys in head-to-tail order across KV cache groups and applies the
request's cache access once, when it finishes. `CachePolicy` no longer has a `touch` method;
recency updates belong in this hook.

`eviction_policy` is checked against the built-in registry first; if it isn't a registered name, vLLM imports `cache_policy_module_path` and looks up `eviction_policy` as a class name in that module — the same fallback `spec_module_path` provides for a custom `OffloadingSpec`. No import or registration call needs to run before the server starts.

### Registering a friendly short name (in-process only)

If you control the process that constructs the vLLM engine (e.g. an embedding application), you can register a short name once at startup instead of repeating the module path in every config:

```python
from vllm.v1.kv_offload.cpu.policies.factory import CachePolicyFactory

CachePolicyFactory.register_cache_policy("my_policy", "my_package.my_module", "MyCachePolicy")
```

Then set `"eviction_policy": "my_policy"` in `kv_connector_extra_config`, the same as `"lru"`/`"arc"`. This only takes effect within the process that ran the `register_cache_policy` call — it does not help when the server is launched as a separate process (e.g. via the `vllm serve` CLI), where the out-of-tree `cache_policy_module_path` config above is the only option.

## Secondary Tiers

Each entry in `secondary_tiers` is a dict with a required `type` field plus tier-specific fields.

The filesystem and object-store tiers can publish hash-only `BlockStored` KV events for blocks they successfully store. Both tiers use the coarse-grained wire medium value `STORAGE`; the medium does not distinguish filesystem from object-store storage. To recover location semantics, set the optional `locality` field (`LOCAL` / `REMOTE`) on the tier entry — that field, not the medium, tells consumers whether the tier's blocks are local to the publishing vLLM instance. Set `enable_kv_events: true` in the tier's entry to opt in; events are published only when KV cache events are also enabled globally via `--kv-events-config`.

Set the optional `locality` tier field to `LOCAL` or `REMOTE` to describe the tier's storage location relative to the publishing vLLM instance. `LOCAL` marks storage local to that instance, while `REMOTE` marks storage that is not local to it. When the setting is omitted, locality is unspecified. vLLM does not infer it from the tier type, so an `obj` tier is not implicitly `REMOTE`. A KV event includes `locality` only when the tier explicitly configures it. This metadata describes the tier property without implying that a consumer can already route requests to its blocks.

Secondary tiers, such as `fs` and `obj`, accept an optional `access_mode` field that restricts the direction of traffic:

| Value | Behavior |
| --- | --- |
| `readwrite` | Both loads and stores (default; same behavior as omitting `access_mode`). |
| `read` | Serves loads only. The tier is never written to except possibly at initialization for probing. Use it to consume a cache populated by another instance. |
| `write` | Accepts stores only. Lookups always miss, so the tier never serves loads. Use it to populate a shared cache that other instances read. |

A block held only by a secondary tier is promoted to the CPU tier when a request commits to loading it, not when it is looked up, so a request the scheduler skips moves nothing. A request commits all of its blocks or none: if the CPU tier cannot take every promotion the request needs, nothing is promoted and the request recomputes. A peer's P2P lookup promotes such a block through the same claim that pins resident blocks.

### Threading model

Tier methods run in the scheduler process, under the tiering manager's lock, so they are never entered concurrently. They are not always called from the same thread, though.

Most tiers only ever see the scheduler thread, which holds the lock for the length of one engine step. A tier whose counterpart is not driven by the engine — the `p2p` tier, answering a remote peer — needs servicing while the engine is busy running the model, because otherwise a peer's lookup or fetch waits for the next step boundary. On a saturated rank that wait can be seconds, dwarfing the transfer it gates. Such tiers set `tolerates_off_thread_polling`, and the tiering manager runs one tier-poll thread that, once per `tier_poll_interval_s`, polls them for finished jobs and lets them serve external requests. A tier that implements `serve_external_requests()` without setting the flag is served once per engine step only.

Two consequences worth knowing:

- Any tier can be reached from that thread indirectly, because serving a peer looks keys up through the tiering manager, which fans out to the other tiers. Tier state must therefore not assume a particular thread, only that the manager lock is held.
- Work the thread deliberately leaves alone is batched per step: a promotion it initiates is submitted at the next `on_schedule_end()`, not immediately. Because only an engine step submits that promotion and collects its completion, a multi-tier setup that includes an opted-in tier (for example `p2p` alongside `fs`) keeps the engine stepping even when idle, so pause and graceful shutdown wait there too. A setup whose only secondary tier is the opted-in one still goes idle, since a peer's claim cannot promote out of it. Work the thread can finish by itself, such as serving a peer's lookup and fetch, does not count as pending, so a producer that peers keep fetching from still goes idle. A promotion in flight still counts, since it emits KV events when it lands. Pause does not stop the P2P server either: it stops scheduling and quiesces the device, and a paused engine keeps serving peers from its CPU tier.

Setting `tier_poll_interval_s` to `0` disables the thread; opted-in tiers then get serviced once per engine step, as they were before it existed. With the thread disabled the engine keeps stepping for such a tier's lifetime, so an idle engine does not report itself idle and pause and graceful shutdown do not complete on their own. A round that keeps failing does not stop the thread: after 30 s of consecutive failures it backs off to a slower interval — the larger of 1 s and `tier_poll_interval_s` — and keeps retrying, so peers are still served while the engine is idle. Failing rounds log at most one message every 30 s: a full traceback for the first failure of a run, a one-line summary for the rest.

### Filesystem (FS)

The filesystem tier (`type: "fs"`) writes blocks to a filesystem directory.

| Key | Required | Default | Notes |
| --- | --- | --- | --- |
| `type` | yes | — | Must be `fs`. |
| `root_dir` | yes | — | Base directory; vLLM creates subdirectories beneath it (see [On-Disk Layout](#on-disk-layout)). |
| `n_read_threads` | no | `16` | Read-priority I/O threads (load path). |
| `n_write_threads` | no | `16` | Write-priority I/O threads (store path). |
| `enable_kv_events` | no | `false` | Publish `BlockStored` KV events (medium `STORAGE`) for successfully stored blocks. Requires KV cache events to be enabled globally. |
| `locality` | no | unspecified | `LOCAL` or `REMOTE` relative to the publishing vLLM instance. Included in the tier's KV events only when explicitly configured. |
| `access_mode` | no | `readwrite` | `read`, `write`, or `readwrite` (see [Secondary Tiers](#secondary-tiers)). |

Each thread group prefers its own queue but pulls from the other when its primary queue is empty, so a write-heavy or read-heavy burst won't leave the off-priority queue waiting. Size the totals to your storage's effective concurrency.

#### On-Disk Layout

Under `root_dir`, vLLM creates a subdirectory `<model>_<digest>`, where `<model>` is the model name with `/` replaced by `_` (so HuggingFace IDs like `meta-llama/Llama-3-8B` don't nest), and `<digest>` is a short SHA256 prefix derived from the run configuration (model, block size, parallelism, dtype, etc.). Runs with the same configuration share the same subdirectory; runs with different configurations live side-by-side under the same `root_dir` without colliding.

Inside that subdirectory, blocks are sharded across hash-prefix subdirectories to limit directory fan-out:

```text
<root_dir>/
  <model>_<digest>/
    config.json
  <model>_<digest>_r<rank>/
    <hhh>/                    # first 3 hex chars of the block hash
      <hh>_g<group_idx>/      # next 2 hex chars + KV cache group index
        <hash_hex>.bin        # full block hash (in hex)
```

`config.json` records the run (block size, number of KV groups, etc.) and is written on first start. Each rank writes blocks under its own `_r<rank>` sibling directory, so multiple ranks can safely share the same `root_dir`.

#### Cross-Process Sharing

KV cache sharing between multiple vLLM instances using the same `root_dir` (e.g., via a shared PVC) works by default: `NONE_HASH` (the chain-hash seed for block content hashes) is derived from a fixed default seed, so identical token content produces identical block filenames across instances that use the same `--prefix-caching-hash-algo`. To use a custom shared seed instead, set the `PYTHONHASHSEED` environment variable to the same value on every instance.

The exception is the non-cryptographic `xxhash` and `xxhash_cbor` values of `--prefix-caching-hash-algo`, which seed `NONE_HASH` randomly per process so the seed stays unpredictable. Sharing a cache across instances with those algorithms requires setting the same `PYTHONHASHSEED` on every instance.

```bash
PYTHONHASHSEED=<shared-value> vllm serve ...
```

### Object Store

Set `type: "obj"` to use the object-storage tier. The `client` field selects the storage client: `nixl-obj` (the default) for S3-compatible storage, `nixl-azure-blob` for Azure Blob Storage, or `nixl-infinia` for Infinia storage.

| Key | Required | Default | Notes |
| --- | --- | --- | --- |
| `type` | yes | — | Must be `obj`. |
| `client` | no | `"nixl-obj"` | Storage client: `nixl-obj` for S3-compatible storage, `nixl-azure-blob` for Azure Blob Storage, or `nixl-infinia` for Infinia storage. |
| `store_config` | yes | — | Object store connection parameters (see below). |
| `prefix` | no | `""` | Key prefix prepended to all object keys. |
| `io_threads` | no | `4` | Number of storage backend I/O threads. |
| `enable_kv_events` | no | `false` | Publish `BlockStored` KV events (medium `STORAGE`) for successfully stored blocks. Requires KV cache events to be enabled globally. |
| `locality` | no | unspecified | `LOCAL` or `REMOTE` relative to the publishing vLLM instance. Included in the tier's KV events only when explicitly configured. |
| `access_mode` | no | `readwrite` | `read`, `write`, or `readwrite` (see [Secondary Tiers](#secondary-tiers)). |

Object keys follow the same run-configuration digest scheme as the filesystem tier (see [On-Disk Layout](#on-disk-layout)) and are stored under the optional `prefix`. The [Cross-Process Sharing](#cross-process-sharing) behavior applies to shared buckets as well, so instances sharing a bucket produce identical keys for identical content; set a shared `PYTHONHASHSEED` if you want a custom seed. At startup the tier probes object store connectivity and fails fast with a configuration error if the bucket is unreachable.

#### S3-Compatible Storage

`store_config` fields for the default `nixl-obj` client (NIXL `OBJ` backend):

| Key | Required | Default | Notes |
| --- | --- | --- | --- |
| `bucket` | yes | — | Bucket name. |
| `endpoint_override` | yes | — | Object store endpoint host; the URL scheme is set separately via `scheme`. |
| `scheme` | no | `http` | `http` or `https`. |
| `access_key`, `secret_key`, `session_token` | no | `""` | Explicit credentials. When left empty, the NIXL OBJ plugin falls back to the AWS SDK default credential provider chain (IAM roles, environment variables, credential files), which enables workload-identity auth on Kubernetes. |
| `region` | no | `""` | Bucket region, if the endpoint requires one. |
| `ca_bundle` | no | `""` | CA bundle path for TLS verification. |
| `backend_params` | no | `{}` | Additional NIXL OBJ backend parameters, passed through as strings (booleans become `true`/`false`). Use it for options such as `use_virtual_addressing`, `req_checksum`, `resp_checksum`, `accelerated` and `type`; see the [NIXL OBJ plugin README](https://github.com/ai-dynamo/nixl/blob/main/src/plugins/obj/README.md). The connection fields above and `num_threads` cannot be overridden here. |

For example, to enable the accelerated (S3-over-RDMA) object-store engine of a specific vendor:

```json
{
  "bucket": "kv",
  "endpoint_override": "s3.example:9000",
  "backend_params": {"accelerated": true, "type": "dell"}
}
```

`type` selects the vendor-specific accelerated engine registered in the NIXL OBJ plugin; which values are available depends on the installed NIXL release (`dell` is the engine shipped in NIXL 1.5.2). `accelerated` without a `type` initializes an accelerated client that still transfers over plain S3 on that release.

#### Azure Blob Storage

Set `client: "nixl-azure-blob"`. The NIXL installation must include the
`AZURE_BLOB` plugin. Its `store_config` fields are:

| Key | Required | Default | Notes |
| --- | --- | --- | --- |
| `container_name` | yes | — | Existing Azure Storage container. |
| `account_url` | conditional | `""` | Account URL, e.g. `https://<account>.blob.core.windows.net`. Required unless `connection_string` is supplied. |
| `connection_string` | conditional | `""` | Alternative connection configuration, primarily for local Azurite testing. Takes precedence over `account_url`. Treat this value as a secret. |
| `ca_bundle` | no | `""` | Path to a custom TLS CA bundle. |

For example, add this entry to `secondary_tiers`:

```json
{
  "type": "obj",
  "client": "nixl-azure-blob",
  "store_config": {
    "account_url": "https://<account>.blob.core.windows.net",
    "container_name": "kv-cache"
  }
}
```

For more details, see the [NIXL Azure Blob documentation](https://github.com/ai-dynamo/nixl/blob/main/src/plugins/azure_blob/README.md).

#### Infinia Storage

Set `client: "nixl-infinia"`. The NIXL installation must include the
`INFINIA` plugin. Infinia identifies storage by cluster / tenant /
subtenant / dataset instead of bucket / endpoint. Its `store_config` fields
are:

| Key | Required | Example | Notes |
| --- | --- | --- | --- |
| `cluster` | no | `"cluster1"` | Infinia cluster identifier. |
| `tenant` | no | `"red"` | Infinia tenant identifier. |
| `subtenant` | no | `"red"` | Infinia subtenant identifier. |
| `dataset` | no | `"red"` | Infinia dataset identifier. |
| `backend_params` | no | `{}` | Additional NIXL INFINIA backend parameters, passed through as strings (booleans become `true`/`false`). Use it for tuning options such as `sthreads`, `num_buffers`, `num_ring_entries`, `coremasks`, `use_dmabuf`, `max_retries`, and `batch_size`; see the [NIXL INFINIA plugin README](https://github.com/ai-dynamo/nixl/blob/main/src/plugins/infinia/README.md). The identity fields above and `num_threads` cannot be overridden here. |

These tuning parameters can also be set via a TOML config file or environment variables; see the [NIXL INFINIA plugin README](https://github.com/ai-dynamo/nixl/blob/main/src/plugins/infinia/README.md) for the full, up-to-date parameter list and precedence rules across the three configuration methods.

### P2P (Including P/D)

The P2P tier (`type: "p2p"`) shares completed KV blocks between vLLM instances over RDMA via NIXL. Each instance binds a control socket on `host:port` and exchanges blocks directly with peers — no shared filesystem required.

Block content hashes must match across instances for peers to exchange blocks (see [Cross-Process Sharing](#cross-process-sharing)). This works by default via the deterministic `NONE_HASH` seed, so setting `PYTHONHASHSEED` is optional. If you do set it, it must be the same value on all nodes. During the connect handshake, each peer advertises its seed and the hash of a fixed reference block, which depends on `--prefix-caching-hash-algo`. A peer that advertises a different value is rejected. A peer on an older version that does not send this hash is accepted with a warning if its seed matches. With the `xxhash`/`xxhash_cbor` algorithms the seed is random per process, so `PYTHONHASHSEED` must be set on every peer or the handshake rejects them.

| Key | Required | Default | Notes |
| --- | --- | --- | --- |
| `type` | yes | — | Must be `p2p`. |
| `host` | no | `$VLLM_P2P_SIDE_CHANNEL_HOST` (`localhost`) | Address the control socket binds to, used verbatim as the identity peers dial back. When omitted, resolves from the env var below. The `localhost` default binds loopback only — for cross-host P2P you **must** set it to the node's routable IP (see below). |
| `port` | no | `$VLLM_P2P_SIDE_CHANNEL_PORT` (`5710`) | Base port for the control socket. Must be reachable from peers. The bound port is `base + data_parallel_index` (one socket per DP replica). When omitted, the base resolves from the env var below. The port must be an integer in `1-65535` both before and after the offset. |
| `backends` | no | `["UCX"]` | NIXL transport backends. See [NixlConnector Usage Guide](nixl_connector_usage.md#selecting-a-nixl-transport-backend-plugin) for available backends and selection guidance. |
| `num_threads` | no | `4` | NIXL agent worker threads. Must be a positive integer. Only used when `backends` is UCX-only. |
| `ucx_backend_params` | no | `{}` | Extra init params for the UCX backend, mirroring [`NixlConnector`'s `ucx_backend_params`](nixl_connector_usage.md) (e.g. `{"ucx_error_handling_mode": "none"}`). Rejected when `backends` contains a non-UCX entry. The transport-owned keys `engine_config`, `num_threads` and `num_workers` are rejected. |
| `unbound_store_timeout_s` | no | `60` | Seconds a producer holds stored blocks for a consumer that has not fetched them yet. Raise it for deployments whose prefills outlast the default; the blocks keep primary-tier CPU slots pinned for the whole window. Once it expires a late fetch is rejected in a single round trip, so the consumer falls back to local prefill immediately. |
| `access_mode` | no | `readwrite` | `read`, `write`, or `readwrite`. `read` fetches blocks from peers but never stages local blocks for them; `write` stages blocks for peers but never fetches (see [Secondary Tiers](#secondary-tiers)). |

The `backends` and `num_threads` options mirror the conditional logic used by [`NixlConnector`](nixl_connector_usage.md#selecting-a-nixl-transport-backend-plugin): when any non-UCX backend is configured, NIXL is initialised with `backends=...`; otherwise it falls back to a UCX-only agent with the configured `num_threads`. This lets the P2P tier use a different transport (e.g. `MOONCAKE`, `GDS_MT`, `LIBFABRIC`) than the main `NixlConnector` running in the same process.

`ucx_backend_params` sets UCX backend init params the tier does not own. The main use is `{"ucx_error_handling_mode": "none"}`, which makes same-host hops eligible for shared-memory lanes (sysv/posix/cma) instead of tcp loopback. A `null` value (e.g. a YAML key left empty) means the key is unset, not the string `"None"`. Two things to know before setting it. First, UCX wireup rejects endpoints whose error handling modes differ — on every transport, including cross-host tcp — so the effective mode — including an environment `NIXL_PLUGIN_UCX_ERROR_HANDLING_MODE` override — is verified against each peer during the connect handshake (like the hash seed): set it identically on **all** peers, or nowhere. Second, `none` disables the UCX endpoint error handler, so a peer dying mid-transfer no longer surfaces as `NIXL_ERR_REMOTE_DISCONNECT`; peer failures are then detected only by the control-plane heartbeat, and a stalled transfer holds its blocks until the retained-transfer deadline. On same-host DRAM transfers the mode makes no measurable latency difference (per-block transfer time is identical on both lane sets), so treat it as an option for lane/transport-policy reasons, not throughput.

Fetches queued while the peer handshake is pending fail locally if the request
finishes or its load deadline expires. They do not wait for an abort
acknowledgement, and a delayed handshake cannot send these retired fetches.

A producer parks a request's blocks until the consumer's `FetchMsg` arrives; if none arrives
within `unbound_store_timeout_s` the blocks are released so they stop pinning primary-tier
slots. Raise it when prefills legitimately take longer than the default:

```bash
vllm serve <model> \
  --kv-transfer-config '{
    "kv_connector": "OffloadingConnector",
    "kv_role": "kv_both",
    "kv_connector_extra_config": {
      "spec_name": "TieringOffloadingSpec",
      "secondary_tiers": [
        {
          "type": "p2p",
          "unbound_store_timeout_s": 180
        }
      ]
    }
  }'
```

#### Environment Variables

Rather than embedding `host`/`port` in each `secondary_tiers` entry, set them once at deploy time via environment variables (mirroring `VLLM_NIXL_SIDE_CHANNEL_HOST`/`VLLM_NIXL_SIDE_CHANNEL_PORT`). Explicit `host`/`port` config keys, when present, take precedence.

- `VLLM_P2P_SIDE_CHANNEL_HOST` (default `localhost`): address the P2P control socket binds to. It is used **verbatim** as both the bind address and the identity peers dial back — there is no auto-detection (this mirrors `VLLM_NIXL_SIDE_CHANNEL_HOST`). The default binds the loopback interface only, so peers on another host cannot reach it. **For any cross-host P2P deployment you must set this explicitly to the node's routable IP** (e.g. the pod IP) before launching `vllm serve` — otherwise remote peers will fail to connect. The NIXL agent name is a separate per-process identifier, so peers sharing a `host:port` never collide.
- `VLLM_P2P_SIDE_CHANNEL_PORT` (default `5710`): base port for the P2P control socket. The port actually bound is `VLLM_P2P_SIDE_CHANNEL_PORT + data_parallel_index` — one socket per DP replica, matching NIXL (for DP=1 the offset is 0). The peer's port is passed as `remote_port` in `kv_transfer_params`; the router/EPP that selects the DP rank (e.g. via the `X-data-parallel-rank` header) computes `remote_port = base + rank`. The DP-index offset separates replicas *within* one deployment; two co-located *deployments* (a prefiller and a decoder on the same host) still need distinct base ports (e.g. decoder base `5711`) to avoid a bind collision.

#### Orchestration-Layer Protocol

The P2P tier does not decide *which* peer to pull from — that is the orchestration layer's job (the router/EPP and its scheduler). The orchestrator drives every transfer through a request's `kv_transfer_params` dict: it picks the request's role, allocates a unique transaction ID, and supplies the remote peer's address. All block lookup, hash matching, and NIXL transfer happen at the tier level below; the orchestrator only sets the correct role keys and enforces the allowed combinations.

Every vLLM instance is a symmetric **peer**. Per request it acts as a **consumer** (pulls KV blocks from a remote peer's CPU cache instead of computing locally) or a **producer** (serves blocks from its own CPU cache to remote consumers) — or both, on the same session, for different requests. Roles are chosen per request by the keys below; there are no fixed prefiller/decoder processes.

Three role keys are defined, each mapping to a sub-dict. All are optional; a request with none of them uses the tier only as a local CPU cache.

Each key names the **remote counterpart** this peer transfers with (not this
peer's own role), so the name reads as "the remote ___ I transfer with".

| Key | Set on | Value fields | Meaning |
| --- | --- | --- | --- |
| `remote_decoder` | prefill producer request | `kv_request_id` | Peer computes KV and keeps it available in CPU cache for the remote decoder to pull. |
| `remote_prefiller` | decode consumer request | `kv_request_id`, `remote_host`, `remote_port` | Peer pulls KV from the remote prefiller at the given address (classic P/D disaggregation). |
| `remote_kv_source` | P2P consumer request | `kv_request_id`, `remote_host`, `remote_port` | Peer looks up and pulls whatever blocks the remote source currently holds in CPU cache. |

Field semantics:

- `kv_request_id` (str): unique transaction ID allocated by the orchestrator and pushed to every peer involved in the transfer; used to correlate the lookup, fetch, and transfer-done messages. The producer is implicit — it serves whatever block hashes it currently holds in its CPU cache for that ID.
- `remote_host` (str): IP/hostname of the remote peer's control socket to query. Must be the peer's routable node IP (see [Environment Variables](#environment-variables)).
- `remote_port` (int): the peer's bound control-socket port, i.e. `base + data_parallel_index` for the selected DP rank.

Allowed and forbidden combinations:

- **`remote_decoder` + `remote_kv_source`** is the only legal multi-key combination: a prefill producer may *also* act as a P2P consumer for the same request — skipping prefix prefill by pulling cached blocks from a source while still keeping its own computed blocks available for a downstream decoder.
- Forbidden: `remote_prefiller` + `remote_decoder` (contradictory roles), `remote_prefiller` + `remote_kv_source` (two competing fetch sources), and all three together.

Minimal examples (values that would appear in the request's `kv_transfer_params`):

```python
# Prefill producer — compute and keep KV for a remote decoder to pull
kv_transfer_params = {"remote_decoder": {"kv_request_id": "<unique-transfer-id>"}}

# Decode consumer — pull KV from a specific prefiller (classic P/D)
kv_transfer_params = {
    "remote_prefiller": {
        "kv_request_id": "<unique-transfer-id>",
        "remote_host": "<prefiller-node-ip>",
        "remote_port": 5710,
    }
}

# P2P consumer — pull whatever the source already has cached
kv_transfer_params = {
    "remote_kv_source": {
        "kv_request_id": "<unique-transfer-id>",
        "remote_host": "<source-node-ip>",
        "remote_port": 5710,
    }
}
```

Runtime handshake for a P2P (or P/D) pull, once the orchestrator has set the keys above:

1. Both peers already have listener threads on their control sockets (see [Environment Variables](#environment-variables)).
2. **Lookup.** The consumer's tiering manager does one batched lookup per lookup slice; in P2P mode an unresolved key returns `RETRY` and registers the key. At `on_schedule_end` the consumer sends one **`LookupMsg`** (`kv_request_id` + block hashes) to the peer, per request, per step.
3. The producer matches those hashes against its local CPU cache and replies with a **`LookupRespMsg`** carrying the hit block hashes.
4. **Resolve.** Retried lookups now return hit / miss / in-flight. The consumer calls `submit_load` for hits only, allocating CPU slots only for hits.
5. The consumer sends a **`FetchMsg`** (`kv_request_id`, block hashes, destination block indexes).
6. The producer performs the **NIXL WRITE** transfer and sends **`TransferDone`** with a success status.
7. On `get_finished`, hits are loaded into GPU as ordinary cache hits; misses are recomputed by the engine.

A transfer completion or abort acknowledgement already received when the
connection closes still settles its load. Disconnect suppresses messages that
would start new work; it does not discard these buffered terminal confirmations.

In classic **P/D mode** (`remote_prefiller` set, no `remote_kv_source`), the lookup phase (steps 2–4) is skipped: the decode consumer assumes the prefiller holds all of the request's blocks, so before the initial nonempty fetch is submitted, every block `lookup()` returns an immediate hit and the consumer jumps straight to the **`FetchMsg`** in step 5. After that submission, subsequent PD-tier lookups return MISS. The `LookupMsg`/`LookupRespMsg` round-trip only happens in P2P mode, where the consumer does not know in advance which blocks the peer has cached.

### Out-of-Tree Secondary Tiers

Implement `SecondaryTierManager` (`vllm/v1/kv_offload/tiering/base.py`) in your own package — no vLLM fork or patch required — and point the tier config at it directly:

```json
{
  "spec_name": "TieringOffloadingSpec",
  "cpu_bytes_to_use": 10737418240,
  "secondary_tiers": [
    {
      "type": "MyCustomTier",
      "module_path": "my_package.my_module",
      "custom_param": "value"
    }
  ]
}
```

`type` is checked against the built-in registry first; if it isn't a registered name, vLLM imports `module_path` and looks up `type` as a class name in that module.

Subclasses of `FileSystemTierManager` and `ObjectStoreSecondaryTierManager` inherit the `fs` and `obj` backpressure profiles, respectively. The factory passes the tier's `backpressure_profile` to the detector's `default_config()`, falling back to the configured `type` when no profile is set. Explicit backpressure settings still take precedence.

A `submit_load()` implementation receives its `TransferJob` un-materialized: promotion jobs allocate their primary-tier CPU slots lazily, so the tier must call `job_metadata.materialize()` before reading `keys` or `chunk_ids`, which raise `ValueError` until then. A `False` return means the primary tier could not fit the promotion. In that case, complete the job without transferring. The manager lets the request promote once more, then leaves those chunks to recomputation. The extra promotion comes back once a later promotion gets its slots, when the request is preempted, and on a cache reset. `job_metadata.materialize()` must be called under the `manager_lock`. It is safe to call `job_metadata.materialize()` inside `submit_load()`, without explicit lock acquisition, as `submit_load()` is called with the lock held. If materializing from a tier worker thread,

- The lock must be explicitly acquired and protected against deadlocks (see the FS tier's `_materialize_under_lock`).
- `materialize()` can raise for fatal errors. This exception must be propagated to the Scheduler thread so the engine crashes loudly. (see the FS tier's `_job_errors`)

A tier's `lookup()` receives an ordered batch of keys and returns one `LookupResult` per key, in order. The call is total: it does not stop at a miss or search for a sliding window — those scan rules stay in the connector. A batch may probe past the point where the caller's scan stops, so a tier can be asked about keys that will not be loaded.

## Tuning Tips

- `cpu_bytes_to_use`: a bigger CPU tier means fewer trips to slower secondary tiers and a higher hit rate. The value is total across all workers, not per-worker. Leave headroom for the rest of the host workload.
- For single-tier (CPU-only) setups, set `cpu_bytes_to_use` larger than the aggregate GPU KV cache. Because offloading is immediate, a smaller CPU tier just mirrors what the GPU already holds and adds no hit rate.
- `block_size` / `blocks_per_chunk`: larger offloaded chunks reduce per-block bookkeeping overhead but increase the granularity of lookups.
- FS thread counts: tune `n_read_threads` and `n_write_threads` to the parallelism your storage can sustain. Reads are latency-sensitive on the prefill path, so prefer more read threads when prefill hit rates are high.
- Sharing `root_dir` across runs: runs with the same model, `block_size`, parallelism layout (with pipeline parallelism, also the layers of each stage), dtype, and KV cache layout share files under the same `<digest>` subdirectory. Changing any of these produces a new subdirectory. Namespaces created before the KV cache layout or, with pipeline parallelism, the layers of each stage were recorded are no longer reused and can be deleted to reclaim storage; namespaces written with the canonical host byte format (`canonical_layout`) keep their previous identity. During a rolling upgrade, `p2p` peers without `canonical_layout` reject only peers on the other side of the upgrade. To share files between instances with different TP sizes, see [`canonical_layout`](#canonical-layout).

## Per-Request Selective Offload

Individual requests can cap how many of their tokens are eligible for offload by setting `max_offload_tokens` in the request's `kv_transfer_params`. Only the first `max_offload_tokens` tokens of the request are offloaded; blocks beyond that point are skipped on the store path. This is useful when a known prefix (e.g., a system prompt or shared context) is worth caching but later request-specific tokens are not.

| Key | Type | Notes |
| --- | --- | --- |
| `max_offload_tokens` | non-negative `int` | Upper bound on tokens to offload for this request. `0` disables offload for the request entirely; omit the key (or set to `None`) for no cap. Non-`int`, negative, or `bool` values are rejected with a warning and treated as no cap. |

!!! note
    `max_offload_tokens` is experimental and subject to change.

Example (OpenAI-compatible completions request):

```json
{
  "model": "<model>",
  "prompt": "...",
  "kv_transfer_params": {
    "max_offload_tokens": 1024
  }
}
```

## Huge pages for `SimpleCPUOffloadConnector`

With `kv_offload_backend="cpu"`, set `cpu_hugepage_block_size` to `"2MB"` or
`"1GB"` in `kv_connector_extra_config` to back the CPU KV caches with Linux
HugeTLB pages (Linux 5.14 or newer):

```json
{
  "kv_connector": "SimpleCPUOffloadConnector",
  "kv_role": "kv_both",
  "kv_connector_extra_config": {
    "cpu_bytes_to_use_per_rank": 137438953472,
    "cpu_hugepage_block_size": "1GB"
  }
}
```

Reserve enough pages on the host for every rank, rounding each rank's cache
size up to a whole page. Containers also need a matching hugetlb allowance, for
example Kubernetes `hugepages-1Gi`. If the pool or the limit is too small,
startup fails; there is no fallback to ordinary pages.

Without this key, the caches use ordinary pages, and `THP_MEM_ALLOC_ENABLE=1`
requests transparent huge pages. In both cases, the memory follows the worker's
NUMA policy, for example from `--numa-bind`.

## Explicit pool sizing for `SimpleCPUOffloadConnector`

`SimpleCPUOffloadConnector` accepts an optional `num_cpu_blocks` in
`kv_connector_extra_config`. The scheduler and every worker use this exact
number of offload blocks instead of automatic sizing from
`cpu_bytes_to_use_per_rank` or `cpu_bytes_to_use / world_size`.
Use the same positive integer on all ranks, chosen
to fit the smallest per-worker capacity. This supports pipeline stages with
different KV cache sizes without adding a collective during initialization.

```json
{
  "kv_connector": "SimpleCPUOffloadConnector",
  "kv_role": "kv_both",
  "kv_connector_extra_config": {
    "cpu_bytes_to_use_per_rank": 1073741824,
    "num_cpu_blocks": 64,
    "lazy_offload": false
  }
}
```

The example count must be adjusted for the model, KV layout, and parallelism.
The configured byte budget remains an upper bound: startup fails if the
requested count exceeds a worker's capacity. For the `disk` backend the count
selects disk slots and is checked against `disk_capacity_bytes`. Omitting
`num_cpu_blocks` preserves automatic per-worker sizing. This option applies
to `SimpleCPUOffloadConnector`, separately from `OffloadingConnector` above.

## Canonical KV with `SimpleCPUOffloadConnector`

Set `"canonical_kv": true` in `kv_connector_extra_config` to declare that
`SimpleCPUOffloadConnector` only restores canonical KV blocks
(`only_restores_canonical_kv`). Attention backends may then keep fast paths
that assume no foreign bytes reach the KV cache. The CPU pool is a per-process
mirror of the engine's own KV cache, and blocks are copied whole in both
directions. The claim covers only the default `cpu` backend; with
`kv_offload_backend="disk"` the key has no effect. Inside a `MultiConnector`,
every child must make the claim for the engine to qualify. The default is
`false`.

## Finish-time checkpoints with `SimpleCPUOffloadConnector`

In eager mode (`lazy_offload: false`), a normal request finish publishes
retained checkpoint keys before connector completion, and the finish flush
stores retained checkpoints and published partial-prefix keys that the ordinary
eager scan missed. This includes Mamba/GDN states and partial attention
blocks. A continuation can reuse these checkpoints from CPU after GPU
prefix-cache eviction, subject to available CPU cache capacity.

This does not change the cache managers' checkpoint boundaries or add new
decode checkpoint stores for aborted or failed requests. Lazy mode discovers
cached blocks near GPU eviction and does not use this finish-time flush.

## Chunked-local attention with `SimpleCPUOffloadConnector`

For chunked-local attention, CPU cache reuse requires the GPU-local prefix to
end at an attention-chunk boundary for every chunked-local cache group. Otherwise,
the connector keeps the GPU prefix and recomputes the remaining tokens. Requests
with no GPU-local prefix, or with a chunk-aligned prefix, can still reuse CPU KV.

## Fine-grained CPU hits with lazy `SimpleCPUOffloadConnector`

With prefix caching and a `prefix_match_unit` finer than the Mamba block, lazy
offload, like eager offload, can serve a CPU hit up to the prompt's last
`prefix_match_unit` boundary, even when that boundary is not a multiple of the
scheduler block size.

## Core dumps

On Linux, `SimpleCPUOffloadConnector` and `OffloadingConnector` leave their CPU
KV caches out of core dumps (`MADV_DONTDUMP`). A crashing worker still writes a
core file, but it no longer grows with `cpu_bytes_to_use`. The exception is the
single-tier `OffloadingConnector` on platforms other than CUDA and XPU, where
the CPU tier is a plain pinned tensor.

## Further Reading

- [vLLM blog: KV Offloading Connector](https://vllm.ai/blog/2026-01-08-kv-offloading-connector) — motivation, architecture (DMA-based async transfer), and benchmarks (TTFT and throughput).
