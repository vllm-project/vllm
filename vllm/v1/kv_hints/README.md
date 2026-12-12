# KV hint actions

A `KvHintsEnvelope` attaches to an inference request through the existing `kv_hints` field. Each action in it carries one primitive. At request admission, `dispatch.py` decodes the registered `vllm.*` actions and runs each one at its hook. The dispatcher skips actions that a backend owns and leaves the original envelope and opaque payloads intact.

## Building blocks

`fields.py` defines the parts that every native payload uses:

- `ApplyAt`: the time at which a hint applies. `admission` is the entry of the carrying request into the scheduler. `completion` is the successful end of the carrying request.
- `Location`: the medium, one of `GPU`, `CPU`, or `STORAGE`. A valid medium that has no executor in this engine is `unsupported`, not `rejected`.
- `Blocks`: how a hint names blocks, as a tagged object:
    - `block_hashes`: cached blocks, named by the unsigned 64-bit block hashes of KV events. vLLM must run with `VLLM_KV_EVENTS_USE_INT_BLOCK_HASHES=1` for integer hashes. These blocks must already be in the cache.
    - `token_range`: tokens `[start, end)` of the carrying request. If `end` is null, the range runs to the end of the sequence, generated tokens included.
    - `output_tokens`: the full blocks of tokens that the carrying request generates.

## Hooks

| Hook | Where | Abort |
| --- | --- | --- |
| `admission` | `Scheduler.add_request`, before the request is queued | The hint is already applied, and stays. |
| `completion` | `Scheduler._free_request`, before blocks are freed, for `FINISHED_STOPPED` and `FINISHED_LENGTH_CAPPED` only | The hint is dropped. |

A payload type with an `apply_at` field picks its hook for each hint. Any other payload type registers one fixed hook. At each hook, hints run in envelope order. The dispatcher calls an executor once for each run of consecutive hints of its type. The executor returns one `KvHintResult` for each hint. Results stay inside the engine. No new response channel is added.

## SET_PRIORITY

`vllm.set_priority` sets an eviction priority on cached copies. This envelope protects a block of another session at admission. It also gives the system prompt of this request a higher priority than the rest of the session, at completion:

```json
{
  "protocol_version": "0.1",
  "message_id": "router/message-1",
  "actions": [
    {
      "action_id": "keep-other-session-prefix",
      "action_type": "vllm.set_priority",
      "action_version": "1.0",
      "payload": {
        "apply_at": "admission",
        "blocks": {"type": "block_hashes", "block_hashes": [1234567890123456789]},
        "location": "GPU", "priority": 30, "ttl_unit": "sec", "ttl_value": 600
      }
    },
    {
      "action_id": "keep-system-prompt",
      "action_type": "vllm.set_priority",
      "action_version": "1.0",
      "payload": {
        "apply_at": "completion",
        "blocks": {"type": "token_range", "start": 0, "end": 1200},
        "location": "GPU", "priority": 80, "ttl_unit": "sec", "ttl_value": 600
      }
    },
    {
      "action_id": "keep-rest-of-session",
      "action_type": "vllm.set_priority",
      "action_version": "1.0",
      "payload": {
        "apply_at": "completion",
        "blocks": {"type": "token_range", "start": 1200, "end": null},
        "location": "GPU", "priority": 40, "ttl_unit": "sec", "ttl_value": 600
      }
    }
  ]
}
```

Eviction order:

1. Copies without a priority are evicted first, in the normal order of the eviction policy.
2. Copies with a priority are evicted after them, lowest priority first.
3. Among copies with equal priority, the normal order of the policy decides.

Payload fields:

- `apply_at`: `token_range` and `output_tokens` need `completion`, because the carrying request creates those blocks.
- `priority` is from 1 to 100. It is optional, and the default is 1, the lowest priority. Multiple hints can share the same priority.
- `ttl_unit` (`sec`, `ms`, or `us`) and `ttl_value` (1 or more) set how long the priority lasts. The TTL starts at the moment that the executor applies the hint. A priority ends when its TTL ends or when `vllm.clear_priority` clears it. When it ends, the copy returns to the normal eviction policy.
- `extra_args` is optional. It carries options for the executor, such as a hard pin, and the executor decides what they mean.

## CLEAR_PRIORITY

`vllm.clear_priority` clears an eviction priority on cached copies before its TTL ends. The executor decides which earlier priorities a hint can clear, for example by session ID. Once no priority remains on a copy, it returns to the normal eviction policy while staying in the cache.

Payload fields:

- `apply_at`, `blocks`, and `location` follow the same rules as `vllm.set_priority` (`token_range` and `output_tokens` need `completion`).
- `extra_args` is optional. It carries options for the executor, and the executor decides what they mean.

G1 executors implement `KvHintExecutor[SetPriority]` and `KvHintExecutor[ClearPriority]` in `dispatch.py` for the `GPU` location. Until they are registered, the scheduler registers an `UnsupportedExecutor` for both, which reports each valid hint as `unsupported` at its hook.

## INVALIDATE

`vllm.invalidate` removes blocks from the prefix cache. Later requests do not get cache hits on these blocks. A running request that holds a block keeps using it. When the blocks are freed, vLLM reuses them first.

Codex compaction is an example. A compaction request replaces the old history of a session with a summary. The old history, the summary prompt, and the summary output are then not used again. In this example, the stable system prompt and tools end at token 6000. The compaction request carries this action:

```json
{
  "action_id": "drop-compacted-history",
  "action_type": "vllm.invalidate",
  "action_version": "1.0",
  "payload": {
    "apply_at": "completion",
    "blocks": {"type": "token_range", "start": 6000, "end": null},
    "location": "GPU"
  }
}
```

The range starts at token 6000 and has no end. Thus it covers the old history, the summary prompt, and the summary output. The system prompt and tools stay in the cache.

Payload fields:

- `apply_at`: `token_range` and `output_tokens` need `completion`, because the carrying request creates those blocks.
- `blocks`: the executor removes every block that holds a token of the range. `block_hashes` is `unsupported` for now. It needs a lookup by 64-bit hash.
- `location`: only `GPU` has an executor. KVCR removes copies in the CPU tier with its own `kv.invalidate` action.
