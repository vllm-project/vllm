# Aux Outputs for RL

An RL trainer recomputes the logprobs of the tokens an inference engine sampled. Some values the engine computed on the way cannot be recomputed by the trainer, such as the experts each MoE layer routed a position to (routed experts, R3). They have to travel with the rollout. Returned inline, they force the client to hold every row it received and hand it to each request or trainer worker that needs the same prefix; for long multi-turn rollouts that is most of the data.

This page specifies the second path: an engine started with `object_key_prefix` writes auxiliary rows to a shared object store, and the response lists object keys instead of rows. Any process that can reach the store reads them. The delivery path is chosen per engine; each request can select its rows or opt out with [a collection window](#per-request-collection-windows). Without `object_key_prefix`, only routed experts support inline delivery; hidden states and raw top-k outputs require the object store. On an object-store engine a request's `cache_salt` is its **scope**: the requests that share KV and objects, and the objects removed together. The user guide is [Routed Experts Return](routed_experts.md#delivering-routed-experts-through-a-shared-object-store).

**Single-tenant deployments only.** A cache salt appears, percent-encoded, in the keys of the objects it scopes, and those keys are listed to the client and readable by every process that reaches the store. Use this mode for RL rollouts whose clients all belong to one job, with the session or trajectory id as the salt, never with salts used as secrets that separate tenants.

## Terms

- **Position.** Position `p` processes token `p` and produces the logits for token `p + 1`. A sequence of `L` tokens has rows for positions `[0, L - 1)`.
- **Scope.** The requests with one `cache_salt`, or all requests without one. Requests share KV only within a scope, so a position can reference only rows another request of its scope stored; a scope is also the unit of release.
- **Directory.** The key segment of a scope: the salt percent-encoded with `urllib.parse.quote(salt, safe="")`, so it holds no `/` (salt `a/b` gives `a%2Fb`, and `a` is no prefix of it), `@empty` for `""`, or `@none` for requests without a salt, neither of which the encoding ever produces (it escapes `@`). `aux_salt_dir` and `aux_salt_prefix` in `vllm.distributed.aux_output_connector.object_store` compute it; it is also the second segment of every key the scope's requests list.
- **Span.** The positions one object holds, `B` of them: one hash block when prefix-cache hits can end inside a KV block (partial hash hits, below), else one KV block of the full-attention group (of group 0 if there is none).
- **Object.** An immutable entry in the store holding the rows of one span, or of the positions after a request's last full span (a tail).
- **Listing.** The `aux_objects` of a response: `[key, start, end]` entries, each saying that the rows of positions `[start, end)` are the first `end - start` rows of object `key`.

## Rows follow the KV

This section describes the default full-collection range. Non-default windows
use a separate KV namespace and request-private objects as described under
[collection windows](#per-request-collection-windows).

A request that reuses KV computed its later tokens against that KV, so the rows it needs for those positions are those of the computation that produced the KV. The design makes the name of a span identify that computation:

1. The engine core replaces every request's cache salt by `@` followed by the JSON of `[object_key_prefix, cache_salt]` (`aux_object_cache_salt`), requests without a salt included, whichever frontend sent it, and hashes its prompt itself, since prompt block hashes a frontend computed carry the client's salt. A request therefore reuses only KV that requests of its scope computed for the same tokens under the same key prefix, never KV of requests that write no objects or write under another prefix, and every KV connector keyed by block hashes follows with no connector code. No KV hit crosses scopes.
2. A full span is stored as `<object_key_prefix>/<directory>/<hash of its last hash block, hex>`. Block hashes chain, so the name identifies the whole token prefix within the scope.
3. Every run writes every full span it computes, and the store keeps the first copy of a name. A request that hits KV lists the name under which the computation that produced the KV stored its rows.

The weight version is in neither the salt nor the name: a request that hits KV computed at an earlier version lists that computation's rows, which is what its tokens attended to. The objects carry no version: `weight_versions` in the response gives the version that sampled each token, not the version of the listed rows.

### Group and trajectory scopes

Both are the same code; the client chooses how far requests share by the salt it sends.

| Granularity | `cache_salt` | Use for | Shares | Released |
| --- | --- | --- | --- | --- |
| Group | the GRPO group id, `g1` | samples of one prompt (GRPO, RLOO, best-of-n, asynchronous or partial rollouts) | KV and objects across every request of the group: its samples, their later turns, retries | by one prefix removal once all its samples are settled, or sample by sample with a count of the samples listing each key (see [Release](#release)) |
| Trajectory | a trajectory id, `t1`, or group and sample, `g1/s0` | one sample per prompt | KV and objects across the requests of one sample | by one prefix removal once the sample is settled; all samples of a group at once by the encoded prefix of `g1/` |

Requests without a salt share one scope across the engine, directory `@none`. Requests of different scopes share nothing, also when one salt is a prefix of the other: `g1/s0` shares nothing with `g1`, and removing `g1`'s directory leaves `g1/s0`'s objects. Under group granularity the prompt is computed and stored once when one sample goes first; samples sent at once to different replicas or data-parallel ranks each compute it, and the store keeps one copy (see [Limits](#limits)). A salt per sample, `g1/s0`, also releases the samples of a group one by one, but every sample computes and stores its own prompt: in GRPO rollouts it lowered generated tokens per second by about 9% with 4 samples per group on DeepSeek-V4.1-Flash, and by 57% with 8 samples per group and 30k-60k-token prompts on Qwen3.5-397B-A17B, while group granularity cost 0.3% and 2%. The user guide [chooses a cache salt](routed_experts.md#choosing-a-cache-salt) per kind of rollout.

## Request and response

| Request field | Meaning |
| --- | --- |
| `cache_salt` | The scope (an existing request field, top-level on every route). Without it the request is in the scope of all requests without a salt. |
| `routed_experts_prompt_start` | How many leading positions the client already holds rows for, `0 <= S <= prompt length` (default 0). It also sets where inline rows start. |
| `aux_output_range` | `SamplingParams` absolute collection interval `[start, end)` shared by all enabled object fields; `(0, None)` preserves full collection, `None` or an empty interval opts out. See [collection windows](#per-request-collection-windows). |

`routed_experts_prompt_start` is a `SamplingParams` field, accepted on `POST /inference/v1/generate` (inside `sampling_params`), top-level on the OpenAI routes, and by the offline `LLM` API. The listing is returned there and offline, and on the Python OpenAI routes as described below. With `object_key_prefix` configured, every request is rejected with a validation error (`VLLMValidationError`) with `n > 1` (send each sample as its own request), with `stop` strings (the frontend would end the request before the engine returns its listing; use `stop_token_ids`), and as a streaming-input request. The input processor rejects `n > 1`, since the engine core receives each sample as its own request; the engine core rejects the other two and returns the error to the client.

The final output of a request that stops or is aborted (the last chunk when streaming) carries `aux_objects`, in order of `start`. With the default collection range, the entries cover `[S, num_tokens - 1)` for a stopped request without a gap or an overlap, one key per span. They include the spans the request took from the prefix cache, so the first entry is the object that holds position `S` and can start before it. A non-default window instead lists only its intersection with the computed positions, using private objects; opt-out requests list no objects. A key is listed whether its write has landed, is pending, or was dropped. A stopped request with nothing to list gets an empty listing.

- **Aborted.** An aborted request lists the positions its returned tokens cover from `S`: full objects for the spans they complete, then a tail for the rest, or nothing (`aux_objects` is null) if they cover no position at or after `S`. One whose rows were dropped before it ran again (a prefix-cache reset while it was preempted, or a `recompute` of a failed load below its written spans) lists only its written spans, with no tail, so its listing can end before its returned tokens; continue the trajectory from the listing's end. When a client aborts its own request, `AsyncLLM.abort` delivers a final output with `finish_reason` `abort` and no listing (`aux_objects` is null), while offline `LLMEngine.abort_request` produces no final output at all; either way, the engine still writes the request's spans and an unlisted tail, removed with the scope.
- **Preempted.** A preempted request writes the full spans it computed. It resumes from its prefix-cache hit, a span boundary, and computes the positions after it again; as for inline rows, its listing holds that recomputation.
- **Error.** A request that ends with an error lists nothing.
- **Request ids.** As for every request, a client does not reuse a request id while the request that had it is still finishing.

## Objects and writes

| Object | Key | Holds |
| --- | --- | --- |
| Full | `<object_key_prefix>/<directory>/<hash of the span's last hash block, hex>` | the rows of one span |
| Tail | `<object_key_prefix>/<directory>/tail-<UUID4 hex>` | the rows of the positions after the last full object a request lists |

An object is a safetensors file containing the enabled fields and their bound `token_ids`. When enabled, `routed_experts` uses the inline rows' layout: `[positions, layer visits, experts per token]`, `uint8` up to 256 experts, else `uint16`. Hidden-state fields carry dtype metadata so the tensor readers can restore BF16 from stored integer bit patterns. A tail's name is drawn at random when the engine lists it and carried by the listing; a name derived from the request id could repeat across retries or replicas.

**Partial hash hits.** When a Mamba or linear-attention group with prefix caching has a block larger than the hash block, vLLM lets prefix-cache hits end inside a KV block. Objects then span one hash block (`--prefix-match-unit` when set, else the gcd of the prefix-cacheable groups' block sizes), so every hit ends on an object boundary. Otherwise an object spans one block of the anchor group (the full-attention group, else group 0), whatever the block sizes of the other groups.

**Write rule.** A run writes every full span it computes, once the span is hashed, whatever any KV cache group keeps (the full-attention prefix cache, a sliding-window or Mamba group, a KV tier, a host tier that publishes blocks late). Every span another request can hit was therefore computed by a run that wrote it. The object is written from the run's rows once the step that computed the span's last position has delivered them: a running request writes the spans its settled steps completed; a request that finishes or is preempted also writes the spans its steps in flight complete. A tail is written only when the request stops or is aborted. A listing names full objects only up to the last span the request's runs wrote or hit; the positions after it are its tail. Writing a key that exists keeps the first copy.

**Errors and KV that fails to load.** A request that ends with an error still writes the spans it computed, so that a request that hit them, in the same step or later, finds them. Under the default `fail` policy (`kv_load_failure_policy`), the scheduler reports the requests whose KV failed to load before ending them with an error; their steps in flight computed over the failed KV and write nothing more.

**No write barrier.** Writes run in the background; a response can arrive before its objects land, and a pause does not wait for them to land. Handing them to the writer waits, as a step does, while the writer's queue is full: up to one deadline (see Writer). The writes due reach the worker with the next step. An engine core process steps while its scheduler holds finished requests whose end the worker has not seen, so the step after the last request ends carries them. An in-process engine (offline `LLM` without multiprocessing) hands them over at its next step. A pause hands them over at once, since no step runs until it resumes.

**Writer.** The first TP rank writes from a background thread. The worker queues the writes due at the start of a step and those of a step's output as one batch each. Every batch has a deadline of 80% of `VLLM_EXECUTE_MODEL_TIMEOUT_SECONDS` from being queued; for a store that offloads to slow SSD, raise that timeout. A put the store refuses is retried until the batch's deadline; a put that fails otherwise is dropped at once. Once a batch the store refuses has waited 10 s, the writer warns that the store is full and how long the batch has waited, and again at most every 10 s. A batch still queued or being retried when its deadline passes is dropped and logged, while an in-flight store call that runs past its deadline is not dropped or reported and is settled by its own return (if it lands late, it succeeds without a marker). Dropped keys stay listed and read as missing, and later objects of the same scopes and all other objects are written as before. This engine's scheduler learns of each drop with the next step's output and stops local prefix-cache and external hits on those spans — keeping that record across prefix-cache resets whenever a KV connector is configured, since a connector tier may keep a span after a reset — so the next request that reaches a dropped span on this engine computes and writes it again; requests scheduled before the report, or routed to another DP rank or replica sharing an external KV tier, still list the missing key. The log line and a marker `<key>.dropped`, written for every drop, name the cause: the store was full until the deadline (raise `VLLM_EXECUTE_MODEL_TIMEOUT_SECONDS`), the batch was still queued behind another write at its deadline, or the store failed the write (with its error); a full queue drops a batch with a reason of its own. The marker is flushed before waiting or closing, and retried after the next landing put if refused. When the writer takes a batch that writes a previously dropped key again, it removes that key's marker before putting the data; remaining markers, including those another engine wrote, are removed with the scope. The queue holds 256 batches; a step that finds it full waits until a batch lands or misses its deadline. Once a batch has missed its deadline, and until a put lands again, steps never wait: each batch is queued with its own deadline, and one that finds the queue full is dropped. A store that keeps refusing makes steps wait at most once per failing cycle, and batches queued during a shorter outage are written once it ends.

## Hits, replicas and weight updates

A request may hit up to the last span boundary below its last token, from the GPU prefix cache or any KV connector keyed by vLLM's block hashes (offloading, simple CPU, HiSparse, Mooncake store, and the multi connector over them). An external hit is used only if it ends on a span boundary within the hashed blocks. A connector that loads the whole prompt asynchronously is the exception to the first rule: the request computes its last prompt position again, and its run starts after the hit, so the hit's objects are listed and that position's rows are not written again.

**Replicas.** Routing all requests of a scope to one replica is recommended, not required: names, listings and release stay correct across replicas when every write lands. One replica keeps the prefix hits, avoids two replicas computing the same shared span, and keeps drop recovery on the engine that saw the drop — drop reports are per engine and are not shared across DP ranks or replicas, so another rank that hits a dropped span in a shared external KV tier keeps listing the missing key until that rank computes the span itself. Replicas that share a KV tier or the object store hash identically: the same hash algorithm (with `PYTHONHASHSEED` set to one value everywhere or unset everywhere; unset, only a cryptographic algorithm such as `sha256` gives every process the same seed), hash block size and object span.

**Weight updates.** Names do not change at an update. An update that keeps the CPU or external KV tiers lets later requests hit KV computed at the earlier version; they list that version's rows, which is consistent. Clearing KV at an update makes later requests compute again, under names that already hold a copy (see [Limits](#limits)).

KV connectors must store the blocks decoding completes, or every turn computes its last block again (`MooncakeStoreConnector`: `save_decode_cache: true`). For models with sliding-window groups, set `prefix_cache_retention_interval` to `null` or the block size so that a later turn hits the previous turn's output.

## Turns and splicing

A trajectory holds rows for positions `[0, h)`: 0 before its first request, then whatever its listings covered. Each request sends

```text
routed_experts_prompt_start = min(h, longest common token prefix of the new prompt and the held tokens, prompt length - 1)
```

On a turn whose prompt extends the held tokens this is `h`. After a retokenization or a rewritten history it is the first changed token. The last term makes every request list the prompt's last position, which the engine always computes again and samples from. With multimodal inputs the common prefix also ends where a placeholder is filled by another media item, since block hashes cover the media.

The trainer appends each listing with one rule: **the earlier copy wins.** With `e` the end of what the trajectory holds, cut back to `min(routed_experts_prompt_start, R)` where `R = max(L - 1, 0)` for a trajectory of `L` tokens; then each entry `[key, start, end]` is used for positions `[max(start, e), end)` at offset `max(start, e) - start`, skipped when `end <= e`, and `e = end`. A gap, or a trajectory that ends short of `R` when trained on, masks the sample.

Example, span 16. Turn 1, `routed_experts_prompt_start` 0: a 40-token prompt and 20 generated tokens, positions `[0, 59)`. It lists `h0 [0, 16)`, `h1 [16, 32)`, `h2 [32, 48)` and its tail `xA [48, 59)`. Turn 2 sends the 60 tokens plus a 25-token tool result, `routed_experts_prompt_start` 59, and generates 15 tokens. It hits spans 0 to 2, computes positions 48 to 98, and lists `h3 [48, 64)`, `h4 [64, 80)`, `h5 [80, 96)` and its tail `xB [96, 99)`. Splicing with `e = 59` takes `[59, 64)` of `h3` at offset 11 and appends the rest: positions 48 to 58 stay on turn 1's tail, the computation its tokens were sampled from.

**Several samples from one trajectory.** A sample may start or end at any position, also inside a span: read the keys that cover its positions and keep the rows of those positions, at offset `position - start` in each object. A span read by two samples is shared, so release the scope only after both settle (see [Release](#release)). Each sample's tokens must be a sequence the engine computed: a prefix of one request's prompt and output, spliced by the rule above. A sample assembled from pieces that no request saw together, such as a response followed by a rewritten history, has no rows that match it.

## Per-request collection windows

With auxiliary object-store delivery enabled, set
`SamplingParams(aux_output_range=(start, end))` to collect only absolute token
positions `[start, end)`. Position `p` processes token `p` and predicts token
`p + 1`; one window can include both prompt and generated positions.

```python
# Keep the existing full-collection behavior.
full = SamplingParams(max_tokens=32)

# Collect absolute prediction positions 1000 through 1031 if reached.
window = SamplingParams(max_tokens=1056, aux_output_range=(1000, 1032))

# Collect from position 128 until the request ends.
suffix = SamplingParams(max_tokens=32, aux_output_range=(128, None))

# Generate without exporting auxiliary rows.
off = SamplingParams(max_tokens=32, aux_output_range=None)
```

The default `(0, None)` preserves shared-object delivery and
`routed_experts_prompt_start`. Other ranges override that legacy prompt offset.
`None` or an empty range such as `(0, 0)` or `(10, 10)` opts out. A request that
ends before its window returns an empty `aux_objects` listing. Windows apply to all enabled
fields together, including hidden states, routed experts and top-k logprobs.
Non-default ranges, including `None`, require enabled object-store delivery;
they are rejected when auxiliary outputs are disabled or routed experts use
inline delivery.
Use the existing `read_aux_fields(_batch)` APIs to read the listed objects;
no hidden-state tensors are attached to generation responses.

The bounds are not offsets from the start of generated output. If the prompt
has `P` tokens, output token `j` (zero-based) is predicted by row `P - 1 + j`.
To collect prediction rows for output tokens `[a, b)`, request
`aux_output_range=(P - 1 + a, P - 1 + b)`. The last generated token is not
fed through the model unless generation continues, so its own input row is
not part of the returned rows.

For an OPD teacher scoring context `x` followed by student response `y`, submit
the token IDs of `x + y`, enable final hidden states, and use
`SamplingParams(max_tokens=1, aux_output_range=(len(x) - 1, len(x) + len(y) - 1))`
for nonempty `x` and `y`. These rows predict exactly the tokens of `y`; the extra
sampled teacher token is outside the selected range. Reconstruct full-vocabulary
logits with the matching checkpoint's output head and logits processing, or use
the enabled raw top-k fields when only a sparse teacher distribution is needed.

Windowed requests write private objects containing only the selected rows.
Their KV cache namespace is separate from default full-collection requests,
including across replicas and external KV tiers. Windowed requests can reuse
KV before their window, but recompute positions inside it; opt-out requests
can reuse their whole cached prefix. This prevents a cache hit from requiring
auxiliary objects that another request never wrote.

The worker clips D2H transfers and storage to the window without disabling
asynchronous scheduling. While speculative steps are in flight, CPU positions
are optimistic: D2H conservatively includes the possible window intersection
until rejection counts settle. Stored rows are clipped to the accepted window.
A completed finite window releases its run's row buffers after publication.
Windowing does not skip model computation or field-binder GPU work.

## OpenAI-compatible HTTP routes

The Python server accepts `aux_output_range` as a top-level extension on
`POST /v1/completions` and `POST /v1/chat/completions`. Enable the desired fields
and object store through the server's `--aux-output-config`. For example, with
that configuration enabled:

```bash
curl http://localhost:8000/v1/completions \
  -H 'Content-Type: application/json' \
  -d '{"model":"Qwen/Qwen3-0.6B","prompt":[100,200,300,400],
       "max_tokens":4,"aux_output_range":[1,3]}'
```

With the OpenAI Python client, pass the extension through
`extra_body={"aux_output_range": [1, 3]}`. Omitting it preserves full collection;
JSON `null` or an empty range opts out. Non-default ranges require enabled
object-store delivery and are rejected with beam search.

Each final choice carries `aux_objects` as `[key, start, end]` entries. In an SSE
stream, only the choice's terminal chunk carries the listing. An empty list
means no objects were collected; `null` means no listing is available. Read
the tensors through the configured object store using the readers below; the
HTTP response does not embed hidden-state or raw top-k tensors. Ordinary OpenAI
`logprobs` are separate from the auxiliary raw top-k fields. Store writes can
still be pending when the response arrives.

This extension is not implemented on the Rust OpenAI frontend. The dedicated
`/inference/v1/generate` route accepts the range inside `sampling_params`.

## Release

The engine only writes. The trainer removes a scope with one prefix removal of `<object_key_prefix>/<directory>/`, `aux_salt_prefix(object_key_prefix, cache_salt)` (or the key of any listed object up to its last `/`), once every sample it expects is settled (consumed, masked, failed, or dropped without being sent again) and no request of the scope runs or will be sent. The prefix takes nothing of another scope: directories hold no `/`, so `g1`'s takes nothing of `g1/s0` (`g1%2Fs0`) or `g10`. To remove every scope whose salt starts with one string in one removal, such as the samples `g1/s0`, `g1/s1`, ... of a group, remove `<object_key_prefix>/` followed by that string encoded the same way, with no `/` after it: `store.remove_prefix(f"{object_key_prefix}/{urllib.parse.quote('g1/', safe='')}")` takes `g1/s0` and `g1/s1`, and nothing of `g1` or `g10/s0`. Requests without a salt form one scope, `<object_key_prefix>/@none/`: remove it only once none of them runs or will be sent.

Releasing exactly the sharing scope needs no bookkeeping. Releasing one settled sample of a group that shares a salt needs a count of the samples that list each key: `AuxSampleReleaser(store, object_key_prefix, cache_salt, num_samples, num_shared_tokens)` keeps it from the listings the trainer registers. The objects of the longest prefix requests of different samples can share stay until the last release, since any sample still running can list them again, also in a retry after an abort that listed part of the prompt. A release removes the sample's other objects that no unreleased sample has registered, and the last release removes the scope's prefix, which takes the objects no response listed.

Never send a released scope again: the engine would still let it hit KV whose objects were removed. A write that lands after the removal (a store call past its deadline, a span an aborted request's step in flight completed) leaves an object behind until the run's key prefix is removed.

**Key prefix.** Objects are immutable, so a prefix is never reused: choose a new `object_key_prefix` whenever engines start, including a restart of the same job, and a different one per deployment sharing the store. Replicas started together share one.

## The store

The engine and the trainer reach the store through `AuxObjectStore` (`vllm.distributed.aux_output_connector.object_store`). The writer, the key layout and the serialization (safetensors, one dict of arrays per object) sit above it; `read_aux_rows` reads a list of keys and concatenates one field, `aux_salt_prefix` and `aux_prefix` give the prefixes to remove, and `AuxSampleReleaser` releases the samples of one scope one by one. `object_store` names the implementation: `"mooncake"` (`MooncakeAuxObjectStore`), or the qualified name of a class outside vLLM. `create_aux_object_store(name, extra_config)` connects it with the classmethod `create(**extra_config)`, on the engine's output worker and in the trainer alike. The class implements:

- `put_batch(keys, values)`. It raises `BlockObjectStoreError` (`vllm.distributed.aux_output_connector.store`) for a refusal that may succeed later, such as a full store, and the writer retries it every 0.2 s until the batch's deadline. Any other exception drops the batch at once. The engine calls `put_batch`, `remove_prefix` (to clear a dropped key's marker before rewriting it) and `close` from one writer thread.
- `get(key)`, returning `None` for a key that does not exist (yet): readers poll on it, since an object may still be in flight.
- `remove_prefix(prefix)`, `remove(keys)`, skipping keys that do not exist, and `close()`.

Keys are opaque strings of `/`-separated segments that may include `.` and `..`; a store that maps keys to file paths must encode them. The store, with its deployment, must provide:

1. **Atomic publication.** A reader sees no object or the whole object.
2. **First write wins.** Writing a key that exists succeeds and keeps the first object; of concurrent writes one is kept, never a mix.
3. **Visibility at return.** Once a put has returned, every reader's get returns the object.
4. **No silent eviction.** An object stays readable until it is removed, also after the processes that wrote it exit; a write that does not fit fails and evicts nothing.
5. **Removal by prefix and by key**, durable: a removed object is never readable again unless written again.
6. **Room for the data in flight.** The store holds every object of the scopes not yet removed: the samples in flight and those waiting to be trained, at `get_routed_experts_bytes_per_token` per position for routed experts. There is no admission control. A full store refuses puts, the writer retries, its queue fills, steps wait, and a batch past its deadline is dropped and its samples masked; until the store takes a put again, steps no longer wait and a batch that finds the queue full is dropped.

On Mooncake: `"mode": "standalone-store"` and `"global_segment_size": 0` in the configuration file, with a master and pool of its own, never shared with a Mooncake KV store. Either keep objects on SSD (`--enable_offload=true --offload_on_evict=true --enable_disk_eviction=false`, objects not pinned) or pin them in memory (`"hard_pin": true`). Run the master with a short `client_ttl` (30 s): until then it places puts on a dead holder's segments. `MooncakeAuxObjectStore` retries a put only when Mooncake has no room for it (`-200`, `NO_AVAILABLE_HANDLE`); any other error code drops the batch at once, and a prefix removal that returns an error code raises. A removal by key ignores error codes: the prefix removal of the last release takes what it left. On SSD, removal must free the files: up to Mooncake 0.3.14 a removal drops only the master's metadata, and with disk eviction off the SSD fills. Use a Mooncake build with SSD reclaim ([kvcache-ai/Mooncake#5711](https://github.com/kvcache-ai/Mooncake/pull/5711)), where each holder deletes the files whose objects were all removed. It checks every `MOONCAKE_OFFLOAD_RECLAIM_INTERVAL_SECONDS` (default 10) and covers its whole index every `MOONCAKE_OFFLOAD_RECLAIM_CYCLE_SECONDS` (default 120). It stays off for a holder that starts with files on disk, so give every job an empty offload directory. A removal that overlaps a holder's offload of the object to SSD can leave the key registered again; remove the prefix again after the next pause.

**Reading.** Keep the read deadline no shorter than the write deadline (80% of `VLLM_EXECUTE_MODEL_TIMEOUT_SECONDS`), and let one deadline cover a training batch, not each key. A key still missing at the deadline is lost, and every sample that needs it is masked. Once a key's drop marker is written, `read_aux_rows` raises at once while the key is missing, and an object that is already present wins over any marker. The marker goes away only when the writer takes the rewrite, so a read while the rewrite is still queued, while its marker removal fails, or of a key whose marker another engine wrote raises and masks the sample even though the key is being written again. Read each key once per batch; under group granularity the prompt objects are shared. Create the store client in a process that does not start an engine afterwards.

## Configuration

### Windowed hidden states for draft training

Models implementing `SupportsEagle3` can export selected intermediate hidden
states through the same object-store channel as final hidden states and raw
top-k logprobs. For example, on Qwen3 with at least three decoder layers:

```python
from vllm import LLM, SamplingParams
from vllm.config import AuxOutputConfig

llm = LLM(
    model="Qwen/Qwen3-4B",
    enable_prefix_caching=True,
    async_scheduling=True,
    aux_output_config=AuxOutputConfig(
        object_key_prefix="draft-training",
        aux_hidden_state_layer_ids=[1, 2, 3],
        enable_return_hidden_states=True,
        return_topk_logprobs=128,
    ),
)
params = SamplingParams(max_tokens=1056, aux_output_range=(1000, 1032))
```

Configure a reachable Mooncake store (the default), or supply a custom
`AuxObjectStore`, before running this example. Choose a fresh key prefix for
each engine deployment. The example selects absolute sequence positions,
not generated-token offsets.

Layer IDs follow the model's EAGLE capture convention. For Qwen3, `0` is
the embedding boundary and `i + 1` is the residual output after decoder layer
`i`, before the final output norm. IDs must be nonnegative, unique and ascending;
the last boundary is `num_hidden_layers`. These tensors retain the model's
auxiliary-tap semantics, which can differ across architectures. They are stored
as `aux_hidden_states` with shape `[rows, layers, hidden_size]`; object metadata
`aux_hidden_state_layer_ids` records the ordered IDs as a JSON list.

The separate `hidden_states` field is the LM-head input, which for Qwen3 is
already output-normalized. Do not apply the output norm to it again. Training
consumers can flatten the auxiliary layer axis and use the final hidden states
to compute teacher distributions, or consume `topk_logprobs` and
`topk_token_ids` directly. The top-k probabilities come from raw logits, before
sampling temperature and truncation. Hidden state at absolute sequence position
`p` predicts token `p + 1`; consumers must preserve this alignment.

All enabled fields share `aux_output_range`, using absolute positions in the
prompt-plus-output sequence and a half-open interval. Read `aux_hidden_states`
using `read_aux_tensors` or `read_aux_tensors_batch`, as for other fields.
Auxiliary-layer export requires PP=1. With an auxiliary-state drafter, the
exported layer IDs must exactly match its configured taps; export reuses those
tensors without changing the drafter's layout. No extra capture runs when the
export option is unset. Export alone does not require an EAGLE3 drafter:
`SupportsEagle3` is the target model's layer-tap interface. A drafter that does
not consume auxiliary hidden states receives `None` for that argument; export
retains the auxiliary tensors independently. With export enabled, windowing
reduces CPU copies and stored rows, but does not skip model tap collection, GPU snapshots or extra
top-k computation outside the window.

| `AuxOutputConfig` field | Meaning |
| --- | --- |
| `enable_return_routed_experts` | Capture routed experts. |
| `enable_return_hidden_states` | Store final LM-head inputs as `hidden_states`; requires `object_key_prefix`. |
| `aux_hidden_state_layer_ids` | Store ordered auxiliary layer taps as `aux_hidden_states`; requires `object_key_prefix`. Changes the model computation graph. |
| `return_topk_logprobs` | Store raw top-k logprobs and token IDs; requires `object_key_prefix`. |
| `object_key_prefix` | Delivers every request's rows as objects instead of inline, scoped by `cache_salt`. Non-empty, without `/`; the first segment of every key. |
| `object_store` | `"mooncake"` (default), or the qualified name of a class implementing `AuxObjectStore`, `create` included ([the store](#the-store)). |
| `object_store_extra_config` | Keyword arguments of the store's `create`. Mooncake: `"config_path"`, its configuration file (default `MOONCAKE_CONFIG_PATH`); `"hard_pin"`, pin objects in memory (default `false`). |

With object-store delivery enabled for any auxiliary field, the engine refuses to start without prefix caching, and when a KV cache group uses prefix replay (DeepSeek-V4.1 sliding-window bounded replay recomputes the window instead of hitting it; pass `--no-swa-bounded-replay`). Every other KV cache layout is accepted: sliding window, Mamba and linear attention, sink and R-SWA full attention, HiSparse, partial hash hits and hash look-ahead. The checks of routed experts themselves apply as before.

## Supported models

MoE models whose routers the capture binds run with the default configuration; DeepSeek-V4 models need `--no-swa-bounded-replay`, and routed experts are refused with adaptive speculative verification. Verified end to end (multi-turn rollouts under group and trajectory scopes, every position compared with its first computation) on Qwen/Qwen3.5-397B-A17B-FP8, openai/gpt-oss-120b, ibm-granite/granite-4.0-tiny-preview (Mamba2 hybrid with partial hash hits) and deepseek-ai/DeepSeek-V4-Pro-DSpark.

## Limits

| Limit | When | Effect | Mitigation |
| --- | --- | --- | --- |
| A position computed again keeps the first copy | A span computed again under a name that holds a copy: after its KV was cleared (weight update, reset, eviction from every tier), at a turn boundary over the previous turn's tail, when a resumed request recomputes its last partial span, under the `recompute` failure policy, or when a retry's prompt ends on a span boundary | The listing names the first copy while the request's later tokens attended to its own computation. They agree under batch invariance at the same weights. | Make recomputation rare: give the KV cache as much memory as the model leaves, keep CPU or external KV tiers across weight updates, and store decode blocks (`save_decode_cache`). Replaying the stored routing on a recompute closes it (a later change). |
| Concurrent computations of one span | Two computations run before either stored it, such as samples of a group sent at once to different replicas | The name holds whichever landed first; the other sample lists it. | Send one sample of a group first and the rest after its prefill, or route the scope to one replica. |
| A lost object | Its batch was dropped | Requests that hit the span before this engine's scheduler learned of the drop, or on another DP rank or replica sharing an external KV tier (drop recovery is per engine), list the missing key and are masked while it stays missing. Later requests on the same engine compute and write the span again; if a request that had already listed the dropped key reads it only after that rewrite lands (possibly at a newer weight version), it receives the rewritten rows with no error instead of being masked. | Size the store for the data in flight (store requirement 6) and route each scope to one replica. Replaying the stored routing on a recompute (a later change) closes the rewritten-object mismatch as it does other recomputations. |
| Identical spans past `num_shared_tokens` | Samples released one by one (`AuxSampleReleaser`) whose tokens agree from the start through a whole span past `num_shared_tokens` | They share one object. A release that drops its last registration while another sample has not registered a response listing it yet removes it, and that sample's listing names a missing key and is masked. | Register the responses of every sample of a group before releasing any of them, or release the group with one prefix removal. |
| A preempted step's rows never reach the worker | A request preempted with a step in flight whose rows are never delivered | The spans that step completes are not written; a request that hit them lists missing keys and is masked. | Avoid preemption: size `max_num_seqs` and the KV cache so that running requests fit. |
| A span cached but never computed | A request preempted in the same schedule that allocated and cached blocks for it (base vLLM keeps them cached with no KV) | A later request that hits them lists keys nobody wrote and is masked. | Avoid preemption, as above. |
| Rows computed over KV that failed to load | Under `recompute`, or under `fail` for a request preempted or aborted with a step in flight before the failure was reported (asynchronous scheduling) | Objects of those positions can be written and listed, or a listing can name a key nobody writes (masked). | Keep the default `fail` policy. |

Not supported: prefix replay and pipeline parallelism (refused at startup); prefill/decode disaggregation, LMCache, LMCache-MP and HF3FS (not checked at startup); and OpenAI window parameters and listings on the Rust frontend (which also does not reject `n > 1`).
