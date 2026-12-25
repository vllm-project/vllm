# Async Scheduling

During autoregressive decoding, the token sampled in one step becomes the input to the next. How can the CPU schedule the next step while the GPU is still sampling that token?

**The CPU can reserve an input position before it knows which token will fill it.** For ordinary decode, the scheduler knows that each continuing request needs one position. The GPU needs the token ID only when it prepares the model input.

## Where the overlap comes from

Consider a single GPU and a request with four uncached prompt tokens and `max_tokens=2`. Step A processes the prompt and samples token 42. Step B takes 42 as input and samples token 17.

```text
Time ------------------------------------------------------------>

Synchronous scheduling
CPU    [plan A]                     [read A][plan B]
GPU            [forward A][sample A]                [forward B]...
                                    <--- idle ----->

Async scheduling
CPU    [plan A][plan B]             [read A]
GPU            [forward A][sample A][forward B][sample B]...
```

In the synchronous case, the GPU sits idle while the CPU reads token 42, updates the request and schedules B. With async scheduling, the CPU can plan B while the GPU runs A. Both forward passes still run in order.

## How the scheduler counts a token it hasn't seen

Immediately after the CPU schedules A, it knows the four prompt IDs. It also knows that A will produce one output. That pending output is B's input.

For ordinary decode, the scheduler uses three per-request counts.

- `num_tokens` counts the token IDs the scheduler already knows, including the prompt.
- `num_output_placeholders` counts pending output positions. A **placeholder** reserves a position without guessing a token ID.
- `num_computed_tokens` counts input positions the scheduler has already assigned, including work still in flight.

```text
Position               0     1     2     3     4
After scheduling A    [p0]  [p1]  [p2]  [p3]  [ ? ]
                       |_________________|      |
                          inputs for A       input for B

Inputs available = known tokens + pending outputs - scheduled inputs
                 =      4       +        1        -        4
                 = 1
```

This calculation gives the work available before scheduling limits apply. The scheduler can reserve KV cache space for position 4 and tell the worker to process one token for this request.

| Event | Known IDs | Known count | Placeholders | Scheduled inputs |
| --- | --- | ---: | ---: | ---: |
| Request arrives | Prompt | 4 | 0 | 0 |
| Schedule A | Prompt | 4 | 1 | 4 |
| Schedule B before A returns | Prompt | 4 | 2 | 5 |
| Receive A's result | Prompt, 42 | 5 | 1 | 5 |
| Receive B's result | Prompt, 42, 17 | 6 | 0 | 5 |

Scheduling B reserves a second output position. When A returns, the scheduler replaces one placeholder with token 42. The sum of known and pending tokens stays at six (`4 + 2 = 5 + 1`), so receiving 42 creates no new work.

The last row has six known tokens but only five scheduled inputs. Step B consumed 42 and produced 17. The request has reached its output limit, so the model never needs to process 17 or write its KV cache.

With [chunked prefill](../configuration/optimization.md#chunked-prefill), an intermediate chunk advances `num_computed_tokens` without adding an output placeholder. The next input already comes from the prompt. Only the final chunk produces the first output token.

## How token 42 reaches the next forward pass

The sampled token has two consumers. The GPU needs it as input to B. The CPU needs it to update the request, check stopping conditions and return output to the client. [Model Runner V2](model_runner_v2.md) lets these consumers proceed independently. Suppose the request occupies slot 2 in the worker's persistent GPU state.

```text
                         GPU samples 42 in step A
                                    |
                   +----------------+----------------+
                   |                                 |
             Compute stream                     Copy stream
                   |                                 |
       last_sampled_tokens[2] = 42           Copy result to CPU
                   |                                 |
       Look up B's request slot              Record copy event
                   |                                 |
       Fill B's input with 42                Host collects result
                   |                                 |
             Forward B                       Resolve placeholder
```

**On the compute stream**, the worker stores 42 in slot 2. Even if the request moves to a different batch row in B, the worker can find slot 2 through B's row-to-slot mapping. The input preparation kernel reads 42 from that slot. Stream ordering guarantees that the write precedes the read.

**On the copy stream**, [`AsyncOutput`][vllm.v1.worker.gpu.async_utils.AsyncOutput] queues a copy of the sampled IDs to host memory. The copy stream waits for sampling to finish on the compute stream. The host waits for the copy event when it collects A's result. B's forward pass can start before that copy finishes.

## How far can the CPU run ahead?

[`EngineCore`][vllm.v1.engine.core.EngineCore] keeps a bounded queue of in-flight batches. Each entry pairs the scheduling decisions for a step with a future for its result. As long as the queue has room, [`step_with_batch_queue()`][vllm.v1.engine.core.EngineCore.step_with_batch_queue] can submit another batch. When the queue fills or there is no more work to submit, the engine collects the oldest result and updates the scheduler.

With the default depth of two on a single pipeline stage, the engine can submit B before collecting A. Once it collects A, it has room for another batch, C.

```text
Action                In flight, oldest first
Submit A              [ A ]
Submit B              [ A ][ B ]
Collect A             [ B ]
Submit C              [ B ][ C ]
Collect B             [ C ]
```

**Queue depth limits batches in flight.** The scheduler applies `max_tokens` separately to each request. In this example, A and B together account for both requested tokens. C can serve other requests while B is in flight.

The scheduler can anticipate the length limit, but it only learns about an end-of-sequence token when it receives the result. If A ends the sequence early, B may already be in flight. The scheduler ignores B's result for the finished request.

vLLM enables [`async_scheduling`][vllm.config.scheduler.SchedulerConfig.async_scheduling] by default for supported generation configurations. Increasing [`async_scheduling_depth`][vllm.config.scheduler.SchedulerConfig.async_scheduling_depth] can help when the host round trip takes longer than a GPU step. A deeper queue can also waste more work when requests stop early. With pipeline parallelism, the queue can hold `pipeline_parallel_size + async_scheduling_depth - 1` batches.

## When the result changes the plan

### Structured outputs

Suppose a grammar allows only `on` or `up`, with one token per letter. If A produces `o`, B must produce `n`. If A produces `u`, B must produce `p`. The GPU can run B's forward pass as soon as it has the first letter. The CPU needs that same letter to build B's grammar mask.

```text
GPU    sample A -----> forward B -------------------> sample B
           |                                             ^
CPU        +--> read A --> advance grammar --> mask B ---+
```

For [structured outputs](../features/structured_outputs.md), the engine can submit the forward pass immediately and defer `sample_tokens()` until the grammar mask is ready. Sampling is the first operation that needs both the logits and the mask.

### Speculative decoding

With [speculative decoding](../features/speculative_decoding/README.md), a verification step can return a variable number of tokens. Suppose it consumes one previously sampled token and verifies two draft tokens. The scheduler advances the computed count by three and reserves three output positions.

If the first draft is accepted and the second is rejected, the step returns the accepted draft and a replacement. The scheduler rolls back one computed position and cancels one placeholder for the rejected draft. The two returned IDs resolve the other two placeholders.

What if the CPU has already scheduled the next step? The worker maintains its own count of computed tokens on the GPU. It advances that count by two (`3 - 1`) and uses it to compute the next input positions without waiting for the scheduler's correction.

### Preemption

Under KV cache pressure, the scheduler can [preempt a request](arch_overview.md#preemption) while a step is in flight. It resets the request's scheduling counters and tracks the outstanding work separately. When an old step returns, vLLM normally keeps the generated tokens without applying the step's corrections to the reset counters. If a prefix cache reset causes the same positions to be rescheduled immediately, vLLM discards the stale output.

A step can still write to KV blocks after its request has been preempted. For example, a KV connector could start loading another request's data into a reused block while the GPU is still writing to it. To prevent this race, the scheduler can delay returning the block to the free pool until the in-flight step completes.
