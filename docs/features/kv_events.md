# KV Cache Events

vLLM can publish KV cache events: which prefix-cache block hashes a server holds, and in which tier. Cache-aware routers and external KV cache indexes subscribe to them to send a request to a server that already holds its prefix.

This page is the contract between vLLM and those consumers: the transport, the encoding, what each event means, and which changes stay compatible.

## Enabling events

Pass `--kv-events-config` to `vllm serve`. Events describe the prefix cache, so prefix caching must stay enabled (the default).

```bash
vllm serve Qwen/Qwen3-0.6B \
  --kv-events-config '{"enable_kv_cache_events": true, "publisher": "zmq", "endpoint": "tcp://*:5557", "replay_endpoint": "tcp://*:5567", "topic": "kv-events"}'
```

See [KVEventsConfig][vllm.config.kv_events.KVEventsConfig] for every field.

The publisher binds an `endpoint` with a wildcard host, and connects to any other `tcp` endpoint. `tcp://*:0` binds the node IP (set `VLLM_HOST_IP` if it cannot be detected) on a port chosen by the OS.

Each data-parallel (DP) rank runs its own publisher:

- For `tcp` endpoints, the rank is added to the port of `endpoint`, `replay_endpoint` and `snapshot_endpoint`, so keep the ports at least the DP size apart.
- For `inproc` endpoints, `_dp<rank>` is appended.
- Other schemes support a single rank.

`GET /kv_event_sources` returns each rank's resolved publisher configuration, keyed by DP rank. The Rust frontend reports the same sources through the gRPC `GetKvEventSources` call, with `encoding` `msgpack` and `schema_version` 1.

## Transport

The publisher sends one message per batch on a ZeroMQ PUB socket:

| Frame | Content |
| --- | --- |
| 0 | `topic`, UTF-8. Empty by default. Subscribers filter on it by prefix. |
| 1 | Sequence number: 8-byte big-endian unsigned integer. |
| 2 | Payload: one msgpack-encoded `KVEventBatch`. |

The sequence number starts at 0 when the publisher starts and increases by one per batch. It identifies a batch only within one publisher lifetime.

The scheduler publishes at most one batch per step, after processing the step's output, and only when there are events.

With `snapshot_endpoint` set, each batch also carries the publisher's identity, and an idle publisher sends an empty batch every second; see [Snapshots](#snapshots).

### Delivery

ZeroMQ PUB/SUB does not guarantee delivery:

- The PUB socket drops batches for a subscriber that falls `hwm` batches behind.
- A subscriber receives nothing published before its subscription took effect.

Subscribers detect loss as a gap in sequence numbers. A sequence number that goes backwards means the publisher restarted, so everything the subscriber holds for it is stale.

### Replay

If `replay_endpoint` is set, a ZeroMQ ROUTER socket serves the most recent `buffer_steps` batches:

- **Request.** Send an empty delimiter frame followed by the first wanted sequence number, as an 8-byte big-endian unsigned integer. Use a DEALER socket: a REQ socket accepts only the first message of the reply.
- **Reply.** The publisher sends the retained batches with sequence numbers at or above the requested one, oldest first. Each arrives as an empty delimiter frame followed by the same three frames as live messages.
- **End marker.** The reply ends with an empty delimiter frame, an empty topic frame, a sequence frame holding -1 as an 8-byte big-endian *signed* integer (`0xFFFFFFFFFFFFFFFF`), and an empty payload.

If the first replayed batch is newer than the requested one, the missing batches are gone. The subscriber then drops what it holds for that publisher and rebuilds from the events that follow.

## Encoding

Payloads are msgpack. A decoded batch, shown as JSON:

```json
[
  1767225600.25,
  [
    {
      "type": "BlockStored",
      "block_hashes": [11, 12],
      "parent_block_hash": 10,
      "token_ids": [101, 102, 103, 104],
      "block_size": 2,
      "lora_id": null,
      "medium": "GPU",
      "lora_name": null,
      "group_idx": 0,
      "kv_cache_spec_kind": "full_attention"
    },
    {"type": "BlockRemoved", "block_hashes": [7], "medium": "GPU", "group_idx": 0}
  ],
  0
]
```

### Batch

`KVEventBatch` is a positional array:

| Position | Field | Type | Meaning |
| --- | --- | --- | --- |
| 0 | `ts` | float | Wall-clock time, in seconds since the epoch, when the batch was assembled. Events in the batch can be older. |
| 1 | `events` | array | Events in emission order. |
| 2 | `data_parallel_rank` | int | DP rank of the publisher. |
| 3 | `publisher_id` | binary | Present only with `snapshot_endpoint`: 16 bytes that change only when the publisher restarts. |

### Events

Each event is a map. Its `type` key holds the event name: `BlockStored`, `BlockRemoved` or `AllBlocksCleared`.

A field marked *always* is present on every event of that type and may be nil. A field marked *when set* is omitted when it has no value.

`BlockStored` announces one or more blocks of a prefix:

| Field | Type | Presence | Meaning |
| --- | --- | --- | --- |
| `block_hashes` | array of hash | always | Hashes of the stored blocks, in prefix order. Can be empty; see [Skipped blocks](#skipped-blocks). |
| `parent_block_hash` | hash or nil | always | Hash of the block that precedes the first token in `token_ids`. Nil at the start of a sequence. |
| `token_ids` | array of int | always | Tokens covered by the event, starting right after the parent. Empty for [hash-only stores](#hash-only-stores). |
| `block_size` | int | always | Tokens per hash in this event. 0 in some hash-only stores. |
| `lora_id` | int or nil | always | Deprecated: use `lora_name`. |
| `medium` | string or nil | always | Tier that holds this copy: `GPU`, `CPU` or `STORAGE`. See [Event sources](#event-sources) for exceptions. |
| `lora_name` | string or nil | always | Name of the LoRA adapter, if any. |
| `extra_keys` | array | when set | One entry per hash in `block_hashes`, nil for a block without extra keys. See [Block hashes](#block-hashes). |
| `group_idx` | int | when set | Index of the KV cache group. |
| `kv_cache_spec_kind` | string | when set | Attention type of the group, such as `full_attention`, `mla_attention`, `sliding_window`, `sliding_window_mla`, `chunked_local_attention`, `sink_full_attention`, `mamba` or `unknown`. |
| `kv_cache_spec_sliding_window` | int | when set | Sliding window of the group, in tokens. |
| `locality` | string | when set | `LOCAL` or `REMOTE`, relative to the publishing instance. |
| `ownership` | string | when set | Identifier of the offloading tier that owns this copy, for tiers that set one. |
| `session_id` | string | when set | Session of the request that triggered the store: its `session_id` field, `X-Session-ID` header or `vllm_xargs.session_id`. Blocks are shared across sessions. |
| `lookahead_token_ids` | array of array of int | when set | One list per hash in `block_hashes`: the tokens after the block that its hash also covers. See [Lookahead hashes](#lookahead-hashes). |

`BlockRemoved` withdraws one copy of each listed hash:

| Field | Type | Presence | Meaning |
| --- | --- | --- | --- |
| `block_hashes` | array of hash | always | Hashes of the removed blocks. |
| `medium` | string or nil | always | Tier the copies were removed from. |
| `group_idx` | int | when set | Index of the KV cache group. |
| `locality` | string | when set | As in `BlockStored`. |
| `ownership` | string | when set | As in `BlockStored`. |

`AllBlocksCleared` has no fields.

A *hash* is an unsigned 64-bit integer by default: the last 8 bytes of the block's digest, read big-endian. With `VLLM_KV_EVENTS_USE_INT_BLOCK_HASHES=0`, hashes are the full digest as msgpack binary: 32 bytes for SHA-256 and 16 bytes for xxHash.

## Event semantics

### Copies and reference counting

Each hash in a `BlockStored` announces one physical copy that the publisher holds and that a lookup for that hash can hit. A block boundary without a resident copy is not listed. [Reuse reports](#reuse-reports) are the one exception: they repeat copies that were already announced.

vLLM can hold several copies of the same hash. For example, a request can recompute a block that is already cached, and offloading adds copies in other tiers. Each copy is announced and withdrawn separately.

Consumers count references for each publisher, DP rank, hash, `medium`, `group_idx`, `locality` and `ownership`:

- Each hash in `BlockStored` adds one reference.
- Each hash in `BlockRemoved` drops one reference.
- The entry is gone once its count reaches zero.
- A removal for a hash the consumer does not hold is a no-op.

How hashes are grouped into events is unspecified. An emitter can send one event per hash or list several hashes in one event. Consumers apply each listed hash in order.

### Stores and removals in the GPU prefix cache

`BlockStored` fires when the scheduler commits a request's blocks to the prefix cache:

- For tokens the server computes, that is when the request is scheduled. Later requests can hit the hash from then on, while the forward pass that fills the block may still be running.
- For KV loaded asynchronously through a connector, that is when the load completes.

`BlockRemoved` fires when a cached block's hash leaves the prefix cache:

- when a freed block is reallocated for new data (freeing a block alone emits nothing);
- when a [partial block](#partial-blocks) is replaced or promoted to a full block;
- when a failed synchronous KV load or a fault-tolerance check invalidates the block. The scheduler evicts the failed block and the blocks after it in the request before it applies `kv_load_failure_policy`, so the removal fires under `recompute` as well as `fail`. Blocks of a failed asynchronous load were never announced, so they have no removal.

Every announced copy is withdrawn exactly once when it leaves the prefix cache, unless an `AllBlocksCleared` covers it.

### `AllBlocksCleared`

`AllBlocksCleared` fires when a pool's prefix cache is reset through `reset_prefix_cache`. A reset succeeds only when no request holds cache blocks.

The event carries no scope. Consumers drop the `GPU` entries reported by that publisher and DP rank and keep the entries of other tiers, as [snapshots](#how-a-snapshot-is-built) do. Later removals for hashes they no longer hold are no-ops.

Not every source is reset with the GPU pool, and not every source emits the event; see [Event sources](#event-sources). A tier that keeps its copies through a reset does not announce them again.

A reset that includes the connector clears the `OffloadingConnector` CPU tier and the `UMBPStoreConnector` store without an event of any kind. A consumer keeps their `CPU` entries although the copies are gone.

### Reuse reports

A request selects its report mode with `kv_cache_report_mode` in the request's `vllm_xargs` (offline: `SamplingParams.extra_args`):

- **`incremental`** (default): only new copies are announced.
- **`full`**: a prefix-cache hit also emits a `BlockStored` for the reused blocks, starting at the first block with a nil parent and carrying the request's `session_id`.

A `full`-mode report announces no new copy, and no removal matches it. Consumers that count references should treat those stores as hints, or keep requests in `incremental` mode.

### Several KV cache groups

Models with several KV cache groups report each group separately, tagged with `group_idx`. A hash depends only on the tokens and the extra keys, so the same hash appears in several groups.

#### Block sizes

Groups can differ in block size. A group whose block is larger than the [hashing block size](#block-hashes) reports the hash that ends each of its blocks. `block_size` gives the span of each hash.

#### Partial blocks

A group whose block spans several hashing units can also cache a hash that ends inside a block, such as the last hash of a prompt. Its `BlockStored` lists that one hash, with `block_size` set to the hashing block size. Its parent is the hash of the previous hashing unit, which no store may have announced. When the block fills, the partial hash is removed and the hash of the full block is stored.

#### Skipped blocks

Sliding-window and Mamba groups do not keep every block. Their `BlockStored` lists only the kept blocks, so `block_hashes` can hold fewer hashes than `token_ids` covers, or none. Such an event does not say which tokens each listed hash covers, and its parent may not be cached in that group.

### Hash-only stores

Some connector stores name a hash without its tokens: `token_ids` is empty. Such a store adds a copy in another tier for a hash that an earlier store announced with its tokens.

Consumers that do not know the hash ignore the store. The `OffloadingConnector` emits stores with their tokens and `extra_keys` instead when `self_describing_kv_events` is enabled; see [KV offloading](kv_offloading_usage.md). In that mode, a store of a Mamba group carries one hash with its parent and `extra_keys` but no tokens, and a block the connector did not capture still gets a hash-only store with neither a parent nor `extra_keys`.

### Ordering

- **Within a publisher:** batches arrive in sequence order. Within a batch, prefix-cache events come first, in the order they occurred, followed by connector events.
- **Across sources:** connector events lag the GPU events that caused them. An offload store can arrive after the GPU copy of the same hash was removed.
- **Across publishers:** there is no ordering between DP ranks or between servers.

## Event sources

Sources differ in what they emit besides `BlockStored`:

| Source | `medium` | `BlockRemoved` | `AllBlocksCleared` | Notes |
| --- | --- | --- | --- | --- |
| GPU prefix cache | `GPU` | yes | yes | Sets `session_id`. |
| HiSparse host pool | `CPU` | yes | yes | Reset together with the GPU pool, and emits its own event. |
| `SimpleCPUOffloadConnector` | `CPU`, or `STORAGE` in disk mode | yes | when the reset includes the connector | Sets `locality` to `LOCAL`. |
| `OffloadingConnector` CPU tier | `CPU` | yes | no | Hash-only stores unless `self_describing_kv_events` is enabled. A reset that includes the connector clears the tier without an event. |
| `OffloadingConnector` FS and OBJ tiers | `STORAGE` | no | no | Emit only with the tier's `enable_kv_events`. Set `locality` when the tier configures it. |
| `OffloadingConnector` KVCR tier | `CPU` or `STORAGE` | yes | no | Sets `ownership` to `kvcr`. |
| `UMBPStoreConnector` | `CPU` | yes | no | Sets `locality` to `LOCAL`. Leaves `lora_id` and `lora_name` unset. Announces no new store once it tracks `kv_event_max_objects` copies. A reset that includes the connector clears the store without an event. |
| `MooncakeStoreConnector` | `cpu` | no | no | Leaves `lora_id` and `lora_name` unset. |
| `LMCacheConnectorV1` | set by LMCache | no | no | LMCache defines the hashes, block size and medium. |
| `FlexKVConnectorV1` | set by FlexKV | set by FlexKV | set by FlexKV | Events come from the FlexKV library. |

A source without `BlockRemoved` never withdraws a copy, so consumers need their own expiry for it.

## Snapshots

A cache-aware router builds its index from the ZMQ KV event stream. When it
starts late, restarts or misses events, it can load a snapshot of a publisher's
current cache state and then follow the live stream from where the snapshot
ends. Snapshots do not depend on the replay buffer.

### Enable snapshots

```bash
vllm serve Qwen/Qwen3-0.6B --enable-prefix-caching \
  --kv-events-config '{"enable_kv_cache_events":true,"publisher":"zmq","endpoint":"tcp://*:5557","snapshot_endpoint":"tcp://*:5559","topic":"kv-events"}'
```

Give each service its own endpoint. TCP ports are offset by the data-parallel
rank, and `tcp://*:0` picks a free port. The `/kv_event_sources` route and the
Rust frontend's `GetKvEventSources` gRPC call report each rank's addresses,
including `snapshot_endpoint`. If the snapshot socket cannot bind, the publisher
fails to start, so the server never advertises a snapshot address that does not
work.

To try it, run the example subscriber:

```bash
.venv/bin/python examples/features/kv_events/kv_events_snapshot_subscriber.py \
  --endpoint tcp://localhost:5557 \
  --snapshot-endpoint tcp://localhost:5559 --topic kv-events
```

It loads a snapshot, follows live events, and starts over after a sequence gap,
a publisher restart or a missed heartbeat. It prints the events; building a
routing index is the router's job. Run one subscriber per publisher and
data-parallel rank. These sockets follow the existing trusted-network ZMQ model;
see [security guidance](../usage/security.md).

### Wire format

Without `snapshot_endpoint`, nothing changes. With it:

| Message | Frames |
| --- | --- |
| Live or replay batch | `topic`, `sequence`, `IdentifiedKVEventBatch` |
| Snapshot request, from a REQ socket | `snapshot` |
| Snapshot reply | `sequence`, `publisher_id`, zero or more `KVEventBatch` chunks |

- `IdentifiedKVEventBatch` is a `KVEventBatch` with one more trailing element,
  the 16-byte `publisher_id`, which changes only when the publisher restarts.
  Decoders that skip extra trailing elements, such as msgspec's `KVEventBatch`,
  read it unchanged. Decoders that require the exact element count reject it,
  among them llm-d-router builds without
  [llm-d/llm-d-router#2946](https://github.com/llm-d/llm-d-router/pull/2946).
  Upgrade those consumers before you set `snapshot_endpoint`.
- The live sequence starts at 0 and is an unsigned 8-byte big-endian integer.
  Replay requests and the replay end marker are unchanged.
- An idle publisher sends an empty batch every second, so a new subscriber can
  confirm delivery and notice a lost final batch.
- The reply sequence is a signed 8-byte big-endian integer: the last batch the
  snapshot covers. `-1` means nothing has been recorded yet. `-2` means
  snapshots are unavailable, and the reply has no chunks. An empty cache can
  reply with a sequence of 0 or more and no chunks.
- The whole snapshot comes back as one multipart reply. The publisher ignores
  any request other than `snapshot`.
- Chunks use the live encoding and data-parallel rank. Their stores carry each
  block's tokens, extra keys, lookahead tokens, LoRA, group, locality and
  ownership, and no `session_id`.

### Load a snapshot and follow live events

1. Subscribe to live events and wait for one message before you request a
   snapshot. A SUB socket drops messages until its subscription reaches the
   publisher.
2. Keep buffering live messages while the request is outstanding.
3. Apply the snapshot chunks in order, as ordinary events, to an index that
   holds nothing for this publisher. Chunks can store evicted ancestors and
   token-less offload entries and remove them again; the end state is the live
   state.
4. Drop buffered messages at or below the snapshot sequence. Apply the rest
   only if their `publisher_id` matches the reply and their sequences run on
   from the snapshot sequence plus one with no gaps.
5. Keep applying consecutive live messages. Empty heartbeat batches only
   advance the sequence.
6. On a gap, an identity change, a timeout, a bad reply or a full buffer, clear
   this publisher's state and start again. Never apply a partial snapshot or a
   `-2` reply; after `-2`, try again later.

`SnapshotClient` in the example does the transport part of these steps.
`bootstrap()` returns the snapshot chunks followed by the checked buffered
messages. Its `ready` flag only reports that the transport is in sync; the
caller decides when its own index is ready.

### How a snapshot is built

The recorder keeps one record per block hash: parent, tokens and hash inputs,
plus a reference count per scope (medium, KV cache group, locality,
ownership). It keeps a record while the block is resident anywhere, while a
kept record names it as parent, and for 64 event-carrying batches after the
block was last resident, because an offload store can land after the GPU copy
is gone.

The snapshot stores parents before their children. For each cache spec that
supplied the block's tokens, the first store includes the tokens and counts
as one reference in a live scope of that group. If the group has no live
scope, the snapshot emits a temporary store in the group's GPU scope so
consumers can resolve the block's descendants.

After storing the descendants, the snapshot adds any remaining references
by hash, without tokens, then removes only the temporary copies. Consumers
that track a set of resident blocks and consumers that count references
both recover the live blocks in each scope.

`AllBlocksCleared` from the GPU block pool clears GPU residency. Offloaded
blocks and their metadata stay. Consumers must treat the live stream the
same way.

KV cache groups with the same block size share one record per hash. Groups
that skip null or masked blocks, such as sliding-window or Mamba groups, list
fewer hashes than their token span. Their stores only add residency to blocks
another store taught, and a snapshot restores that residency with token-less
stores. Offload stores can omit `extra_keys` and `lookahead_token_ids`; the
recorder compares them once a store states them.

### Limits, cost and failures

- The recorder runs on its own thread in the engine process. Before each reply
  it folds every batch queued before the request, and it answers one request at
  a time. A requester that stops reading cannot block it.
- Its input queue holds 4,096 batches. When the queue is full, the publisher
  waits up to one second for room.
- Records and live references are each capped at `snapshot_max_blocks` (one
  million by default), recently dead records at 65,536 (the oldest leave
  first), and replies at `snapshot_max_response_bytes` (256 MiB by default).
  The example caps buffered bootstrap data at 64 MiB.
- The recorder shares the engine's Python GIL, so the engine slows down while a
  snapshot is built, for about as long as the build takes. A snapshot of 375K
  blocks takes about one second under load. Request a snapshot only when a
  consumer needs to catch up.
- Snapshots are best effort. A block cannot be rebuilt when no store taught its
  tokens, for example a store whose parent or own record is already gone, or a
  store that skips blocks no other store taught. A hash restated with other
  inputs cannot be rebuilt either; KV cache groups with different block sizes
  do this. A snapshot leaves such blocks and their descendants out, and
  consumers learn them when they are stored again.
- A queue that stays full for one second, an unsupported event, or an exceeded
  limit stops the recorder. It logs, frees its state and answers `-2` until the
  engine restarts. Live publishing continues. A consumer that falls behind a
  working recorder can request another snapshot.
- Use incremental KV event reporting. Per-request `full` reporting re-announces
  existing blocks as new stores, and reference counts cannot tell the two
  apart.

## Block hashes

Prefix-cache hashes form a chain. vLLM splits the token sequence into units of the hashing block size: the KV cache block size for single-group models, and a common divisor of the group block sizes for models with several groups. Each unit's hash covers the previous unit's hash, the unit's tokens and its extra keys:

```text
hash[i] = H((hash[i-1] or NONE_HASH, tokens[i], extra_keys[i] or None))
```

`H` is set by `--prefix-caching-hash-algo`:

| Algorithm | Serialization | Digest |
| --- | --- | --- |
| `sha256` (default) | Python pickle | SHA-256 |
| `sha256_cbor` | canonical CBOR | SHA-256 |
| `xxhash` | Python pickle | xxHash 128-bit |
| `xxhash_cbor` | canonical CBOR | xxHash 128-bit |

Only the CBOR variants can be reproduced outside Python.

`NONE_HASH` is `H(seed)`:

- If `PYTHONHASHSEED` is set, it is the seed.
- If not, the SHA-256 algorithms use the fixed seed `vllm-none-hash`, and the xxHash algorithms use a random per-process seed, so xxHash hashes differ between instances.

Hash inputs tag each extra key with its source. Events publish them untagged:

| Source | Hash input | `extra_keys` entry |
| --- | --- | --- |
| LoRA | `("lora", name, path)`, followed by `lora_version` when the request sets it | `name` |
| Multimodal input | `("mm", identifier, offset)` | `[identifier, offset]` |
| Cache salt, first block only | `("cache_salt", salt)` | `salt` |
| Prompt embeddings | `("prompt_embeds", digest)` | `digest` |

### Lookahead hashes

With EAGLE-style speculative decoding, the drafter's KV at the end of a block depends on the `L` tokens that follow it, so each hash covers those tokens as well. The extra keys in the hash input become `(extra_keys, *lookahead_tokens)`, and `lookahead_token_ids` publishes those tokens for each hash.

Lookahead hashes are always on for the methods that need them.

### Recomputing hashes from events

- Integer hashes are truncated, so a consumer that reproduces the chain recomputes it from tokens and cannot continue from a published parent.
- The adapter path and `lora_version` are not published, so hashes of LoRA blocks cannot be reproduced from events.
- The hashing block size is not published. For a group whose block spans several hashing units, `extra_keys` describe the whole block.

## Compatibility

vLLM evolves this format additively:

- New fields on existing events are optional and omitted when unset.
- `KVEventBatch` may gain trailing elements.
- Existing fields keep their name, type and meaning.
- Events keep firing under the conditions on this page.

Removing, renaming or retyping a field, or changing when an event fires, breaks consumers. Such changes must update this page and `tests/v1/core/test_kv_events_contract.py`, which pins the encoding.

Consumers stay compatible by:

- ignoring unknown fields and trailing batch elements;
- skipping events whose `type` they do not recognize;
- accepting values of `medium` and `kv_cache_spec_kind` they do not recognize.

Decoding a batch into a closed set of event types, such as `msgspec` decoding into `KVEventBatch`, rejects the whole batch when it contains a new event type. Decode events individually to skip unknown ones.
