# NIXL Peer Prefix Lookup and Pin

An engine (B) that receives a request can ask another engine (A) whether A already caches the KV of the request's prompt prefix. A looks the prefix up by block hash, pins the blocks it has, and replies with their block ids. A computes and schedules nothing for B. B reads the pinned blocks over NIXL, as a decoder reads a prefiller, and computes only the rest of the prompt.

This implements [RFC #65967](https://github.com/vllm-project/vllm/issues/65967). It builds on the lease, heartbeat and stale-read handling in [NIXL KV Cache Lease Renewal](nixl_kv_cache_lease.md). The feature is off by default and works only in the pull (NIXL READ) mode of `NixlConnector`.

Each section below covers one part and can be read on its own:

| Section | Covers |
|---|---|
| [Request flow](#request-flow) | Router to both engines, lookup, pin and read |
| [Discovery: the `peer_lookup` record](#discovery-the-peer_lookup-record) | What an engine reports on `/kv_event_sources` |
| [Router to consumer: `kv_transfer_params`](#router-to-consumer-kv_transfer_params) | Fields the router adds to the request |
| [Consumer to producer: the lookup](#consumer-to-producer-the-lookup) | `LookupPinRequest` and its transport |
| [Producer to consumer: the reply](#producer-to-consumer-the-reply) | `LookupPinReply` |
| [Response labels](#response-labels) | Every miss reason and outcome, and who sets it |
| [Producer: matching and pinning](#producer-matching-and-pinning) | `lookup_and_pin` and the pin budget |
| [Producer: the fence](#producer-the-fence) | Why and when a pin is revealed |
| [CPU staging](#cpu-staging) | Serving blocks that sit only in A's CPU offload cache |
| [Lease and heartbeats](#lease-and-heartbeats) | Lease length, renewal, expiry |
| [Consumer: using the reply](#consumer-using-the-reply) | Turning a hit into a remote prefill |
| [Releasing a pin](#releasing-a-pin) | Every path that frees the blocks |
| [Configuration](#configuration) | Settings and requirements |
| [Supported layouts and limitations](#supported-layouts-and-limitations) | What is not covered |

Paths below are relative to `vllm/distributed/kv_transfer/kv_connector/v1/nixl/` unless they start with `vllm/`.

## Request flow

```mermaid
sequenceDiagram
    autonumber
    participant R as Router
    participant B as Consumer B<br/>(scheduler + lookup thread)
    participant AL as Producer A<br/>side-channel listener
    participant AS as Producer A<br/>scheduler thread
    participant AW as Producer A<br/>NIXL worker

    note over R: At startup: GET /kv_event_sources on A,<br/>keep A's peer_lookup record
    R->>B: HTTP request with kv_transfer_params<br/>(do_remote_prefill, peer_lookup, A's address)
    B->>B: get_num_new_matched_tokens:<br/>check preconditions, take prompt block hashes
    opt A's capability is not cached
        B->>AL: ZMQ: (b"get_meta_msg", 0, 0)
        AL->>B: NixlHandshakePayload (peer_lookup=true?)
        note over B: peer_lookup false or absent:<br/>no lookup is sent, compute locally
    end
    B->>AL: ZMQ: (b"lookup_pin", LookupPinRequest)
    note over B: Returns (None, False):<br/>request skipped until the reply
    AL->>AS: inbox + engine wake-up
    AS->>AS: Lookup: identity check, budget,<br/>lookup_and_pin (no compute)
    alt Miss
        AS->>AL: LookupPinReply(miss_reason)
        AL->>B: Reply
        B->>B: Compute the whole prompt
    else Hit
        note over AS: Pin pending until the fence passes
        AS->>AW: reqs_to_send {pin_id: expiry}
        AS->>AL: LookupPinReply(block ids, pin id, lease)
        AL->>B: Reply
        B->>B: Request becomes a remote prefill from the pin
        loop While the request waits
            B->>AW: NIXL notif "HB:pin_id,..."
        end
        B->>AW: NIXL READ of the pinned blocks
        B->>AW: NIXL notif "pin_id:n" (read done)
        AW->>AS: finished_sending {pin_id}
        AS->>AS: release_pin
        B->>B: Compute the rest of the prompt and decode
    end
    B->>R: HTTP response
```

### Transports

The feature adds no gRPC service and no HTTP route.

| Hop | Transport | Encoding |
|---|---|---|
| Router to B | HTTP, OpenAI-compatible API | JSON `kv_transfer_params` |
| Router discovery | HTTP `GET /kv_event_sources` | JSON |
| B to A, lookup and reply | ZMQ `REQ` to `ROUTER` on A's NIXL side-channel port | msgpack (msgspec) |
| B to A, heartbeats and read done | NIXL notifications | UTF-8 text |
| B reads A's blocks | NIXL READ | raw KV |

## Discovery: the `peer_lookup` record

An engine that serves lookups adds a `peer_lookup` object to its rank's entry on `GET /kv_event_sources`. The Python and the Rust frontends both report it. A rank with the record but no KV events still gets an entry, with the disabled KV-events defaults. Ranks without the record are unchanged.

```json
{
  "0": {
    "enable_kv_cache_events": true,
    "publisher": "zmq",
    "endpoint": "tcp://*:5557",
    "topic": "",
    "peer_lookup": {
      "enabled": true,
      "engine_id": "8a4c...",
      "side_channel_host": "10.0.0.2",
      "side_channel_port": 5600,
      "tp_size": 1,
      "dcp_size": 1,
      "pp_size": 1,
      "connector": "NixlConnector",
      "connector_version": "<NIXL_CONNECTOR_VERSION>",
      "layout_fingerprint": "<compatibility hash>",
      "cpu_stage": false
    }
  }
}
```

`PeerLookupInfo` (`vllm/v1/engine/__init__.py`):

| Field | Type | Meaning |
|---|---|---|
| `enabled` | `bool` | Always `true` when present |
| `engine_id` | `str` | Goes into `remote_engine_id` |
| `side_channel_host` | `str` | Goes into `remote_host` |
| `side_channel_port` | `int` | Goes into `remote_port` (`VLLM_NIXL_SIDE_CHANNEL_PORT` plus the DP index) |
| `tp_size` | `int` | The producer's transfer TP size, goes into `tp_size` |
| `dcp_size` | `int` | Goes into `dcp_size` |
| `pp_size` | `int` | Goes into `pp_size` |
| `connector` | `str` | `kv_transfer_config.kv_connector`, for example `NixlConnector` |
| `connector_version` | `str` | `NIXL_CONNECTOR_VERSION` |
| `layout_fingerprint` | `str` | The NIXL compatibility hash the producer checks on each lookup |
| `cpu_stage` | `bool` | Whether the producer can copy blocks from its CPU offload tier on a lookup. Absent from older engines, read as `false` |

The record is built at startup (`NixlBaseConnectorScheduler.get_peer_lookup_info`) and carried to the frontend in `EngineCoreReadyResponse.peer_lookup`. It is absent unless `peer_lookup` is enabled, the connector is in pull mode, and the compatibility hash is known.

## Router to consumer: `kv_transfer_params`

```json
"kv_transfer_params": {
  "do_remote_prefill": true,
  "peer_lookup": true,
  "remote_engine_id": "<engine_id>",
  "remote_host": "<side_channel_host>",
  "remote_port": 5600,
  "tp_size": 1,
  "dcp_size": 1,
  "pp_size": 1
}
```

| Field | Type | Required | Meaning |
|---|---|---|---|
| `do_remote_prefill` | `bool` | yes | A hit is loaded as a remote prefill. Without it the lookup is skipped (`local_precondition`) |
| `peer_lookup` | `bool` | yes | Look the prefix up on the named producer |
| `remote_engine_id` | `str` | yes | Producer `engine_id` |
| `remote_host` | `str` | yes | Producer side-channel host |
| `remote_port` | `int` | yes | Producer side-channel port |
| `tp_size` | `int` | for heartbeats, reads and orphan release | Producer TP size |
| `dcp_size`, `pp_size` | `int` | no, default 1 | Producer sizes |

The router sends no block hashes. B hashes its own prompt (`Request.block_hashes`).

After the lookup, B writes these back into the request's params: `peer_lookup` (set to `false`), `do_remote_prefill` (`false` on a miss), `peer_miss_reason` (on a miss), and on a hit `remote_block_ids`, `remote_request_id`, `remote_num_tokens`, `remote_blocks_expiry_time` and `remote_lease_extension`.

## Consumer to producer: the capability probe

A `lookup_pin` frame sent to an engine that predates this feature does not get a miss. That engine's listener decodes every frame as `(msg, pp_rank, tp_rank)` outside any `try`, so the two-element frame raises and the listener thread ends for good, which also breaks that engine's ordinary P/D handshakes. The `peer_lookup` record only tells the router which engines serve lookups. It cannot protect an engine from a stale address or a router that is wrong, so B never sends a lookup unprobed.

The probe is a separate request that every engine answers safely: `msgpack((b"get_meta_msg", 0, 0))`, the handshake request. The reply is the engine's `NixlHandshakePayload`, which now has one optional field:

```python
@dataclass
class NixlHandshakePayload:
    compatibility_hash: str
    agent_metadata_bytes: bytes
    peer_lookup: bool = False     # True on an engine that serves lookups
```

A producer sets it only when it can actually serve: `peer_lookup` is enabled (pull mode), the bound cache manager supports prefix pinning, and block hashes are reproducible across processes. An engine that would refuse every lookup does not attract them. If the metadata is set before the cache manager is bound, it is re-encoded at bind. msgspec skips unknown fields, so an older engine still decodes a newer engine's payload, and a new decoder reads an older engine's payload as `peer_lookup=False`. `NIXL_CONNECTOR_VERSION` stays 17. Both directions are covered by `test_handshake_payload_peer_lookup_is_compatible_both_ways` in `test_nixl_peer_lookup_listener.py`.

`PeerLookupClient` runs the probe on its background thread, so the scheduler never waits for it:

1. The first lookup to a peer sends the probe and holds. Lookups that arrive for the same peer meanwhile wait for that probe instead of sending another.
2. If the payload advertises `peer_lookup` and the engine id in its agent metadata is the one the router named (`remote_engine_id`), the lookup goes out as before. A different id (a peer restarted or downgraded at the same address) fails the lookup with `peer_engine_mismatch`. A payload that does not advertise it, or does not decode (logged once per peer), gives `peer_unsupported`. In each failing case no `lookup_pin` frame is sent and B computes the whole prompt.
3. The verdict is cached per `(host, port)` and the peer's `engine_id`, so a restarted engine at the same address is probed again. A yes lasts 60 s, a no 30 s (so a peer that upgrades is found), and a failed probe or an engine mismatch 5 s.

The probe has its own timeout, `min(peer_lookup_timeout, 2.0)` s, and the lookup that follows gets `peer_lookup_timeout`. The scheduler's deadline for the whole lookup covers both.

## Consumer to producer: the lookup

B's lookup thread (`PeerLookupClient`, `peer_lookup_client.py`) opens one ZMQ `REQ` socket per lookup and sends one frame:

```text
msgpack( (b"lookup_pin", msgpack(LookupPinRequest)) )
```

A's listener receives it on the `ROUTER` socket that also serves NIXL handshakes (`GET_META_MSG`), as `[identity, b"", frame]`.

```python
@dataclass
class PeerKVIdentity:
    compatibility_hash: str     # compute_nixl_compatibility_hash
    block_size: int
    hash_algo: str              # CacheConfig.prefix_caching_hash_algo
    cache_salt: str | None = None

@dataclass
class LookupPinRequest:
    block_hashes: list[bytes]   # prefix-cache hashes, prefix order
    identity: PeerKVIdentity
    lease_duration: float | None = None   # seconds; None = producer default
    lookup_id: str | None = None          # echoed in the reply
    reply_budget_s: float | None = None   # how long B waits for the reply
```

| Field | Type | Set by B from |
|---|---|---|
| `block_hashes` | `list[bytes]` | `request.block_hashes[: num_prompt_tokens // block_size]` |
| `identity.compatibility_hash` | `str` | B's NIXL compatibility hash |
| `identity.block_size` | `int` | B's block size |
| `identity.hash_algo` | `str` | B's `prefix_caching_hash_algo` |
| `identity.cache_salt` | `str \| None` | `request.cache_salt` |
| `lease_duration` | `float \| None` | B's `kv_lease_duration` |
| `lookup_id` | `str \| None` | A fresh random id per lookup |
| `reply_budget_s` | `float \| None` | B's `peer_lookup_timeout`. Its presence also tells A that B decodes `stage_timeout` |

One socket per lookup is deliberate: A answers misses at once but hits only after its fence, so replies can arrive out of order. A socket per lookup correlates by construction. The reply now echoes `lookup_id` and the client checks it, so a reply for another lookup fails the lookup (`lookup_id_mismatch`, logged) rather than being used. That also makes it possible for a later client to share one `DEALER` socket per peer and route replies by id. The scheduler thread never blocks: `get_num_new_matched_tokens` returns `(None, False)` while the lookup is out, so the scheduler skips the request for that step.

## Producer to consumer: the reply

A's listener sends `[identity, b"", msgpack(LookupPinReply)]`.

```python
@dataclass
class LookupPinReply:
    hit_tokens: int
    remote_block_ids: list[list[int]]   # per KV cache group; empty on a miss
    remote_request_id: str              # pin id; empty on a miss
    miss_reason: PeerMissReason
    remote_blocks_expiry_time: float | None = None
    remote_lease_extension: int | None = None
    lookup_id: str | None = None        # the request's lookup_id, echoed
```

| Field | Type | Meaning |
|---|---|---|
| `hit_tokens` | `int` | Tokens pinned, a multiple of `block_size`; 0 on a miss |
| `remote_block_ids` | `list[list[int]]` | A's block ids per group, in prefix order. A list, not `BlockIds`, because msgspec cannot decode its `tuple \| list` union |
| `remote_request_id` | `str` | `peer-pin-<32 hex>`, used for heartbeats and release |
| `miss_reason` | `PeerMissReason` | See [Response labels](#response-labels). Can be set on a partial hit |
| `remote_blocks_expiry_time` | `float \| None` | Lease deadline, in A's scheduler `perf_counter` |
| `remote_lease_extension` | `int \| None` | Seconds each heartbeat renews the lease by |
| `lookup_id` | `str \| None` | The request's `lookup_id`; every reply path, misses and refusals included, echoes it |

The last two have the same meaning as the `kv_transfer_params` fields of the same name in a P/D handoff, so the stale-read check applies to pins unchanged.

## Response labels

### Sent by the producer (`PeerMissReason`)

| Label | When |
|---|---|
| `none` | Every requested block was pinned |
| `not_cached` | The run stops at a block A never held (or held too long ago to remember), or a pending pin's block failed to load |
| `evicted` | The run stops at a block A evicted recently. The router's index is stale |
| `pin_refused` | A holds it but cannot pin it now: pin budget reached, free-block floor, the fence did not pass in `peer_lookup_serve_timeout`, or, defensively, A serves lookups but has no KV cache manager bound (the scheduler binds before the listener starts, so this is not expected in production). On a partial hit, the budget cut the run |
| `stage_timeout` | A held more blocks than it replied with, because copying them was too slow, so the hit was cut short. Sent only if the request carried `reply_budget_s`; otherwise A sends `pin_refused`, which an older consumer decodes. B treats it like `pin_refused`: a partial hit loads what was pinned, and a miss computes the whole prompt |
| `identity_mismatch` | Compatibility hash, block size or hash algorithm differ, A's hashes are not reproducible across processes, A does not serve lookups (a permanent setting, unlike the transient `pin_refused` before binding), or A's KV layout cannot be pinned |

`evicted` comes from a bounded record of recently evicted hashes in `BlockPool` (`enable_evicted_hash_tracking`, `was_evicted`). It holds up to as many hashes as the pool has blocks, is cleared on a prefix-cache reset, and ignores blocks dropped because their load failed.

### Set by the consumer (`peer_miss_reason` and `PeerLookupStats.misses`)

| Label | When |
|---|---|
| `local_precondition` | B cannot look up this request: `do_remote_prefill` not set, compatibility hash unknown, `hash_block_size != block_size`, more than one KV cache group, peer address missing, the request skips external KV, no full prompt block, or B's hashes are not reproducible |
| `timeout` | No reply within `peer_lookup_timeout` |
| `send_failed` | The connect or send failed |
| `bad_reply` | The reply did not decode, or a hit was not whole blocks of one group within the prompt |
| `closed` | The lookup client shut down |
| `peer_unsupported` | The capability probe says the peer does not serve lookups (an older engine, or one started without `peer_lookup`). No `lookup_pin` frame was sent |
| `lookup_id_mismatch` | The reply's `lookup_id` was not the one sent |
| `peer_engine_mismatch` | The probe found another engine than `remote_engine_id` at the peer's address. No lookup was sent |
| `probe_timeout`, `probe_send_failed`, `probe_bad_reply` | The capability probe failed. No lookup was sent |

Every label above makes B compute the whole prompt. A lookup never fails the request.

`PeerLookupStats` also counts `lookups`, `full_hits`, `partial_hits`, `cancelled`, `notify_only_releases`, `orphans_released` and `orphans_unreleased`. These counters are not exported to `/metrics`.

## Producer: matching and pinning

The listener thread only queues the lookup (`PeerLookupChannel.inbox`) and calls the engine wake-up callback (`set_engine_wakeup`), so an idle engine runs a step. All block-pool work runs on the scheduler thread, in `build_connector_meta`, through `PeerPinServer.serve` (`peer_pins.py`):

1. **Identity.** Compatibility hash, block size and hash algorithm must match, and A's hashes must be reproducible (`sha256`, or `xxhash` with `PYTHONHASHSEED` set).
2. **Budget.** `budget = int(peer_pin_max_fraction * num_gpu_blocks) - num_pinned_blocks`. Zero or less is `pin_refused`.
3. **`KVCacheManager.lookup_and_pin(hashes, max_blocks=budget, min_free_blocks)`** (`vllm/v1/core/kv_cache_manager.py`):
    - walks the hashes from block 0 with `FullAttentionManager.find_longest_cache_hit` and stops at the first miss (the hashes are chained);
    - does not cap the hit below the last token and keeps the EAGLE block, since the reader recomputes what it needs;
    - refuses (pins nothing) if pinning would leave fewer than `ceil(peer_pin_min_free_fraction * num_gpu_blocks)` free blocks;
    - takes a reference on each block (`block_pool.touch`), so none can be evicted or reused.
4. **Pending pin.** A hit gets the id `peer-pin-<uuid hex>` and a fence, and waits.

The result is a `PrefixPin`:

```python
@dataclass(eq=False)
class PrefixPin:
    blocks: tuple[list[KVCacheBlock], ...]   # per group, prefix order
    num_tokens: int
    miss: PrefixPinMiss   # NONE, NOT_CACHED, EVICTED, REFUSED, UNSUPPORTED
    released: bool        # set by release_pin, which is idempotent
    tail: list[KVCacheBlock]    # blocks after the run: pinned in place or staged
    staged: list[KVCacheBlock]  # the unhashed blocks in tail, filled by a copy
```

`KVCacheManager.extend_pin` appends to `tail`, and `release_pin` returns staged blocks whose copy is not marked written, for the caller to free once it is done.

A lookup is never a request on A. It does not enter `waiting`, does not take a `max_num_seqs` slot and runs no forward pass.

## Producer: the fence

A block's hash is registered in the prefix cache when its step is scheduled, before the GPU writes its KV. A remote RDMA read is not ordered against that write. So A reveals a pin only after every step scheduled before the lookup has been processed.

`PeerPinServer` counts steps on the scheduler thread:

| Counter | Incremented in |
|---|---|
| `_steps_scheduled` | `build_connector_meta`, right after the lookups are served |
| `_steps_processed` | `NixlConnector.take_events`, called once per `update_from_output` |

```text
lookup served in build_connector_meta of step S+1   (its blocks are already allocated)
fence = S + 1
ship when _steps_processed >= fence                 (normally in build_connector_meta of S+2)
```

On ship, `take_new_sends` stamps the expiry, adds `{pin_id: expiry}` to `reqs_to_send` and `reqs_in_batch`, and queues the reply. The reply is handed to the listener after that, so the worker learns the pin id in the same step the reply leaves. This costs up to one extra step of latency on A, about 20 to 90 ms when A has no queue.

A pin still pending after `peer_lookup_serve_timeout` is released and answered `pin_refused`.

## CPU staging

With `peer_stage` on, a lookup whose GPU run stops short can still hit blocks that A holds only in its CPU offload cache. A copies them into fresh GPU blocks before it replies, so B reads them over NIXL as usual. It needs a `MultiConnector` of the NIXL and the offloading connector: `MultiConnector` hands the offloading connector's `PeerStageSource` (`kv_connector/v1/peer_stage.py`) to the NIXL connector. List NIXL before the offloading connector: the other order delays a copy by one step (a warning says so). Without both, with `peer_stage` off, or with an offloading layout that cannot stage (not one full-attention group, a tier that cannot read, DCP), nothing changes and `cpu_stage` in the discovery record is `false`.

**What is copied.** Chunks after the GPU run, one load job per pin, which fills one contiguous run of blocks. A block A already has on GPU is never copied, with one exception: inside a chunk that must be loaded whole, a GPU-cached block after the first missing one is copied again. GPU-cached blocks before the run and after it are pinned in place. A second run of CPU chunks behind a chunk that is all on GPU is not staged. The staged blocks are fresh and unhashed, so A's own requests never match a block still being written, and A's store path never writes it back. They are not queued for zeroing, and the copy stream waits for the compute stream, so earlier zeroing of a reused block finishes first.

**When the reply ships.** The pin is ready when the step fence has passed and every TP worker has reported the copy done. The lease starts then, so staging costs B none of it.

| Key | Default | Meaning |
|---|---|---|
| `peer_stage` | `false` | Stage CPU blocks on a lookup |
| `peer_stage_max_fraction` | `0.10` | Most of the GPU pool that staged blocks (in pins and draining) may hold |
| `peer_stage_deadline` | `1.5` s | Longest to wait for a copy, counted from when the listener received the lookup. With `reply_budget_s` the deadline is `min(peer_stage_deadline, reply_budget_s - 0.2 s)`; below the 0.2 s margin nothing is staged |
| `peer_stage_recompute_tokens_per_s` | `10000` | B's assumed prefill rate for the skip rule; `0` turns that half off |

**Skip rule.** A copy waits for the forward pass in flight and its report trails by a step, so on a busy A a small tail is faster to recompute on B. A estimates `2 * step_interval + bytes / copy_bandwidth` (an average of the gaps between its steps, reset when the engine idles for more than 2 s; 20 GB/s per worker). It skips staging, and replies with what is already pinned, if that is more than the deadline, or more than the staged tokens divided by `peer_stage_recompute_tokens_per_s`. Skips are counted as `stage_trimmed{skipped}`. A request opts out on B with `"peer_stage": false` in its `kv_transfer_params`: B then sends `reply_budget_s = 0`, below the margin, so A skips staging (reason `reply_budget`) and replies with the GPU part as usual.

**Fallback.** If the copy misses its deadline, A cuts the pin back to the positions before the first staged block and replies with those, answering `stage_timeout` (or `pin_refused` to a consumer that sent no `reply_budget_s`, which cannot decode it). A failed copy does the same at once. If nothing is kept, the reply is a plain miss. A trimmed block that a copy may still be writing is never freed: it waits in a draining set until the job reports, whether late or failed, and a late success sends nothing. Draining blocks count against the pin budget and the stage cap, and keep the engine stepping while an idle A waits for the report. The 5 s serve backstop and a revoked pin drain the same way.

**Prefix cache reset.** Pinned and draining blocks hold a reference, so the reset fails until they are released, as for any pin. A copy that a reset flushes is reported failed once every worker is done with it, and a copy not yet sent is dropped, so the pin is trimmed and the draining blocks are freed. The synthetic request of each copy is finished in the offload manager before the reset.

Counters on A (`PeerLookupStats`): `staged_blocks`, `stage_seconds`, `stage_trimmed{deadline,failed,alloc,budget,skipped}` and `stage_draining_blocks`. The debug lines `Peer stage submitted`, `done`, `trimmed` and `skipped` give the same per pin.

## Lease and heartbeats

Once shipped, a pin is tracked in the worker's `_reqs_to_send` like a finished prefill waiting for its decoder, so the [lease mechanism](nixl_kv_cache_lease.md) applies unchanged.

```text
lease      = min(B's requested lease, A's kv_lease_duration)
expiry     = A perf_counter at ship + lease
extension  = int(lease) * 2 // 3            # exported in the reply
heartbeat  = B sends every B's kv_lease_duration // 6 s
on A       = expiry = max(expiry, now + A's kv_lease_duration * 2 // 3)
stale read = B declines the read if the rebased expiry is within 5 s
```

With the default `kv_lease_duration` of 30 on both sides: 30 s lease, 20 s extension, a heartbeat every 5 s.

A peer-lookup request has no `remote_request_id` when it arrives, so heartbeats cannot start in `on_new_request`. On a hit, B calls `_register_heartbeat(request_id, params)` with the pin id, and the pin is batched into B's existing `HB:` notification to A.

## Consumer: using the reply

On a hit, B checks the reply is consistent (one group, whole blocks, no more than it asked for), then sets the `remote_*` params, `_peer_hit = True`, and registers heartbeats. From there it is an ordinary remote prefill:

```python
load_end = min(remote_num_tokens, remote prefill token count)
count = load_end - num_computed_tokens          # B's own local hit is not reloaded
if count <= 0 or count < kv_recompute_threshold:
    return 0, False                             # notify-only release of the pin
return count, True
```

After allocation, `_align_peer_blocks` cuts `remote_block_ids` to end where the load ends, because the worker pairs B's unhashed local blocks with the tail of that list. B then reads the blocks and computes the rest of the prompt.

## Releasing a pin

| Case | Path |
|---|---|
| B read the blocks | Read-done notif, `finished_sending`, `PeerPinServer.on_finished_sending`, `release_pin` |
| B loads nothing | Stock notify-only recv frees the pin |
| B's request ends before it is scheduled | `request_finished` sends a notify-only recv |
| B's request ends while the lookup is out | The lookup is cancelled. A hit that arrives is an orphan and is freed by a notify-only recv in `_release_orphaned_pins` |
| B never learns the pin id | The pin expires with its lease |
| B stops heartbeating | The lease expires (`vllm:nixl_num_kv_expired_reqs`) |
| Pending past `peer_lookup_serve_timeout` | Released, reply `pin_refused` |
| A pending pin's block failed to load | Released, reply `not_cached` |

Pin ids are kept out of the scheduler's request loop, and repeated reports of a released pin are dropped.

## Configuration

All settings go in `kv_connector_extra_config` in `--kv-transfer-config`. There are no new command-line flags.

| Key | Default | Side | Meaning |
|---|---|---|---|
| `peer_lookup` | `false` | producer | Serve lookups and report the `peer_lookup` record |
| `peer_pin_max_fraction` | `0.25` | producer | Most of the GPU block pool peer pins may hold |
| `peer_pin_min_free_fraction` | `0.05` | producer | Refuse a pin that would leave fewer free blocks than this fraction |
| `peer_lookup_serve_timeout` | `5.0` s | producer | Release and refuse a pin not shipped by then |
| `peer_lookup_timeout` | `2.0` s | consumer | Give up on a lookup after this long |
| `kv_lease_duration` | `30` s | both | Existing lease setting; caps the pin lease |
| `peer_stage`, `peer_stage_max_fraction`, `peer_stage_deadline`, `peer_stage_recompute_tokens_per_s` | see [CPU staging](#cpu-staging) | producer | Copy blocks held only in the CPU offload cache |

A consumer sends a lookup whenever a request carries `peer_lookup: true`; it does not need the setting.

```bash
PYTHONHASHSEED=0 vllm serve <MODEL> \
  --kv-transfer-config '{
    "kv_connector": "NixlConnector",
    "kv_role": "kv_both",
    "kv_connector_extra_config": {"peer_lookup": true}
  }'
```

`PYTHONHASHSEED` must be the same on every engine when the prefix-cache hash algorithm is seeded per process (`xxhash`, `xxhash_cbor`). Otherwise use `sha256`.

## Supported layouts and limitations

- **One KV cache group of full attention or MLA, without DCP or PCP.** Sliding-window, chunked local, Mamba and hybrid layouts are refused (`identity_mismatch`).
- **GPU blocks, and CPU blocks with [staging](#cpu-staging).** Without it blocks in a CPU offload tier are not looked up. Staging needs one full-attention group and a `MultiConnector` with the offloading connector.
- **Pull mode only.** The push connector does not serve lookups.
- **No lookup metrics.** Pins only appear inside the existing NIXL transfer and lease metrics.
- **One TCP connect per lookup** on the consumer, and one more per peer whenever its cached probe verdict expires.
- **`NIXL_CONNECTOR_VERSION` is not bumped**, so mixed-version P/D pairs keep working. The price is that an older engine cannot say it does not understand a lookup: it dies instead. That is why a lookup is only sent after the [capability probe](#consumer-to-producer-the-capability-probe) finds `peer_lookup` set.
- **Live peer pins make cache resets fail**, and pause, sleep and checkpoint prepare raise. See [below](#prefix-cache-reset-and-live-pins).

## Prefix cache reset and live pins

Pinned blocks are held through `block_pool.touch`, so each has `ref_cnt >= 1` and is not on the free queue. `BlockPool.reset_prefix_cache` only proceeds when every block but the null block is free, so while any peer pin is live it logs `Failed to reset prefix cache because some blocks (%d) are not freed yet` and returns `False`. What the caller sees depends on the path:

| Path | With a live pin |
|---|---|
| `POST /reset_prefix_cache` (dev mode) and `LLM.reset_prefix_cache()` with `reset_running_requests=False` (the default) | Returns `False` / `success: false`. A retry works once the pin is gone |
| Any path through `EngineCore._reset_caches` (it passes `reset_running_requests=True`): `pause_scheduler(clear_cache=True)`, which is the default and what a weight update uses, `sleep()` at level 1 or more, `release_kv_cache_memory()`, and `LLM.reset_prefix_cache(reset_running_requests=True)` | `Scheduler.reset_prefix_cache` preempts the running requests, still cannot free the pinned blocks, and raises `RuntimeError("Failed to reset KV cache even when all the running requests are preempted ...")`. The message names live peer pins when there are any |
| Checkpoint prepare (`_finish_pause` calls `_reset_caches`) | The `RuntimeError` goes to `_fail_checkpoint`, which leaves the engine in the FAILED checkpoint state |

Pins end on their own. The peer's read-done notification releases a pin, and a pin whose peer never reads or heartbeats expires with its lease. A peer that keeps heartbeating a pin it has not read can hold it past `kv_lease_duration`, so the lease does not bound the stall. Operators who need a pause or sleep to succeed should stop routing lookups to the engine, let in-flight peer reads finish, and retry.

`KVCacheManager.release_all_pins` exists but nothing calls it, on purpose. Releasing a pin returns its blocks to the free queue, where the next request can overwrite them. A peer that holds the pin may be in the middle of a NIXL read of those blocks, and it cannot be recalled, so it would load a mixture of old and new KV and carry on as if it were valid. A failed or retried reset is the safer outcome, so there is no revocation path. `release_all_pins` is only safe when no peer can still be reading, for example during a full engine shutdown, and it asserts that no staged copy is in flight, since nothing would drain those blocks.
