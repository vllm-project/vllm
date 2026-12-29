# Interruptible request groups

Use a request group with Python `AsyncLLM` when several independent prompts
describe the same changing scene. A group limits how many generations can
remain live and rejects late arrivals from earlier epochs. Requests are
ungrouped by default. Each prompt has its own generation history.

## Interrupt a generation

Given an `AsyncLLM` instance named `engine`, start an observation at epoch 0.
Advance to epoch 1 when the user interrupts, even if the next prompt is
unavailable.

```python
from vllm import SamplingParams
from vllm.sampling_params import RequestOutputKind


async def interrupt(engine):
    params = SamplingParams(max_tokens=256, output_kind=RequestOutputKind.DELTA)
    group = await engine.advance_epoch(0, max_inflight=2)
    try:
        stream = engine.generate(
            "Describe a sunrise.", params, "scene-a", request_group=group
        )
        async for result in stream:
            if result.finished:
                return result.outputs[0]
            await engine.advance_epoch(1, group_id=group.id)
    finally:
        await engine.advance_epoch(1, group_id=group.id, close=True)
```

## Submit overlapping observations

Pass the same `request_group` to concurrent calls to `generate` or `add_request`.
The default limit is one. Set `max_inflight` from 1 to 16 at creation. Once
the limit is reached, admitting another request retires the oldest live
request in engine admission order. The normal queue limits still apply.

To replace all older work when a new prompt is admitted, pass
`RequestGroup(group.id, group.epoch + 1)` from `vllm.v1.request_groups`.
If validation or admission fails, older work continues. Errors after
admission do not roll back the epoch. Explicitly advancing to the current
or a lower epoch returns the current group without cancelling requests.

Superseded streams end with `finish_reason="abort"`, an empty completion,
`stop_reason="superseded"` (or `"group_closed"`) and `superseded_by_epoch`.
The terminal output replaces unread deltas. Already delivered output cannot
be recalled. An explicit advance also clears local pending output for the
requests it interrupts before returning. A request that has already finished
keeps its normal result.

Keep group IDs private and use the same engine throughout. An engine holds
up to 4096 groups. Idle groups expire after 60 seconds. Closed, unknown
and expired IDs and stale generations raise `VLLMValidationError`.

## Scope

Use a single DP rank, randomized request IDs and one prompt per request
with `n=1`. Streaming output is supported. Streaming input, shared-memory
multimodal processor caching, fault tolerance, KV or encoder-cache transfer
and auxiliary output connectors are unsupported. This API is specific to
Python `AsyncLLM`.
