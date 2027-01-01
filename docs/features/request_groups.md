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

## Check results at the point of use

Keep the immutable group handle used for each submission alongside its output.
A request can finish before an interrupt and still be waiting in an application
queue afterwards. Its normal finish reason alone cannot establish freshness.

For example, a consumer that requires a complete, naturally stopped response
can check a final output from `RequestOutputKind.FINAL_ONLY` as follows.

```python
def is_current_completion(submitted, current, result):
    return (
        current is not None
        and submitted == current
        and result.finished
        and result.outputs[0].finish_reason == "stop"
    )
```

Set the application's current handle to `None` before awaiting an explicit
interrupt or close. On a successful advance, use the returned handle for the
new epoch. Recheck at dispatch if the result crosses another queue or await.
Keep observations in the same epoch while earlier answers are still useful.
Within that epoch the application must also check that the target is still valid.

## Scope

Use a single DP rank, randomized request IDs and one prompt per request
with `n=1`. Streaming output is supported. Streaming input, shared-memory
multimodal processor caching, fault tolerance, KV or encoder-cache transfer
and auxiliary output connectors are unsupported. This API is specific to
Python `AsyncLLM`.
