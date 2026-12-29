# Custom Logits Processors

A logits processor changes the scores of candidate tokens before vLLM samples the next token. For generation models, you can load a processor when the engine starts and configure it separately for each request.

Suppose request A asks to keep only token 67 and request B opts out. The sampler passes both requests to the same processor. A might occupy the first row of the logits tensor now, the second row on the next step, or several rows during speculative decoding.

[Model Runner V2 (MRV2)](../design/model_runner_v2.md) gives each active request a **slot** in a persistent table. Store the request's settings in that slot. Each time the sampler calls `apply()`, it provides a mapping from the current logits rows to their slots.

## From logits rows to request slots

Each row of `logits` holds one score per vocabulary token. Suppose the runner assigns slot 2 to A and slot 5 to B. When the batch order changes, the runner updates the mapping and the processor keeps its settings in place.

```text
                 Step 1                       Step 2
             row   slot   target          row   slot   target
          A    0 --> 2 --> 67          B    0 --> 5 --> off
          B    1 --> 5 --> off         A    1 --> 2 --> 67

row to slot      [2, 5]                       [5, 2]
```

On step 2, row 0 maps to slot 5, so the processor leaves it alone. Row 1 maps to slot 2, so the processor keeps token 67.

### When one request has several rows

With [speculative decoding](speculative_decoding/README.md), suppose A has two draft tokens and B has none. The target model produces two rows to verify A's draft tokens and one more to predict the next token if both are accepted.

The sampler passes two mappings in the [`LogitsContext`][vllm.v1.worker.gpu.sample.logits_processor.interface.LogitsContext] argument to `apply(logits, ctx)`. `ctx.idx_mapping` has one entry per request. **`ctx.expanded_idx_mapping` has one entry per logits row.**

```text
Request                    B       A
ctx.idx_mapping            5       2
                           |       +-------+-------+
                           |       |       |       |
Logits row                 0       1       2       3
ctx.expanded_idx_mapping   5       2       2       2
ctx.expanded_local_pos     0       0       1       2
Target                    off     67      67      67
```

With `-1` for requests that opt out, `targets[ctx.expanded_idx_mapping]` gives `[-1, 67, 67, 67]`. All three rows for A use the same setting. If a rule depends on the position within a request, `ctx.expanded_local_pos` distinguishes those rows.

## Implement the processor

Subclass [`LogitsProcessor`][vllm.v1.worker.gpu.sample.logits_processor.interface.LogitsProcessor] from `vllm.v1.worker.gpu.sample.logits_processor`. The `v1` package contains the MRV2 interface. The loader rejects processors written for Model Runner V1.

Only `apply()` is abstract. A processor that applies the same rule to every row can implement just that method. For a per-request rule, the hooks separate request setup from the work repeated at each sampling step.

| Hook | What it does |
| --- | --- |
| `__init__(vllm_config, req_states)` | Allocate storage for `req_states.max_num_reqs` slots. Treat the runner's [request state][vllm.v1.worker.gpu.sample.logits_processor.interface.LogitsProcRequestState] as read-only. |
| `validate_params(sampling_params)` | Check arguments at request admission. Implement this as a class method and raise `ValueError` for invalid values. |
| `add_request(req_idx, sampling_params)` | Initialize slot `req_idx` and return whether the request uses this processor. |
| `apply_staged_writes()` | Flush pending updates together before the forward pass on steps that admit requests. |
| `apply(logits, ctx)` | Return the updated `float32` tensor of shape `[num_logits_rows, vocab_size]`. You can modify it in place. |

**Returning `False` from `add_request()` does not filter out rows.** The sampler can skip the processing pipeline if no request needs it. When A and B are processed together, `apply()` receives both requests and must leave B's rows unchanged.

**Always initialize the slot, even when a request opts out.** The runner releases a slot when a request finishes or is preempted. There is no removal hook. If C takes over slot 2 and omits the setting, `add_request()` must clear A's target or C will inherit token 67.

If your processor uses token history, keep a reference to `req_states` in `__init__()`. The runner updates `req_states.all_token_ids` in place with committed tokens up to each slot's `total_len`. The current draft tokens are in `ctx.input_ids`.

### Stage updates before the forward pass

The CPU can prepare the next batch while the GPU is still sampling the current one. In the example below, `add_request()` updates a CPU table. After both requests have joined, `apply_staged_writes()` queues one copy of the table for the GPU.

```text
CPU   add_request(A)   add_request(B)    apply_staged_writes()
      set slot 2       reset slot 5      queue a snapshot
                                                |
GPU   finish the previous step  ----------------+--> copy --> forward --> apply()
                                                                         ^
                                                      current row map ---+
```

### Where the processor runs

The sampler calls custom processors after it applies token restrictions and before it scales logits by temperature.

```text
Model logits
     |
Grammar mask
     |
Logit bias, penalties, bad words
     |
Custom processors  <--- apply(logits, ctx)
     |
Thinking budget
     |
Temperature, min_p, top_k / top_p
     |
Sampling
```

If the grammar has already masked token 67 with `-inf`, forcing it would either violate the grammar or leave no valid token. The example leaves that row unchanged. A later stage can still force the end marker when the request exhausts its thinking budget.

## Example processor for a single allowed token

Save this example as `target_token.py`. The processor rejects negative IDs and non-integer values. If `target_token` is missing or greater than or equal to the vocabulary size, the processor leaves the request's logits unchanged.

```python
import torch

from vllm.v1.worker.gpu.sample.logits_processor import LogitsProcessor


class TargetTokenLogitsProcessor(LogitsProcessor):
    def __init__(self, vllm_config, req_states):
        self.host = torch.full((req_states.max_num_reqs,), -1, device="cpu")
        self.targets = torch.empty_like(self.host, device=req_states.device)
        self.token_ids = torch.arange(req_states.vocab_size, device=req_states.device)

    @classmethod
    def validate_params(cls, sampling_params):
        args = sampling_params.extra_args or {}
        if "target_token" in args:
            target = args["target_token"]
            if type(target) is not int or target < 0:
                raise ValueError("target_token must be a non-negative integer")

    def add_request(self, req_idx, sampling_params):
        target = (sampling_params.extra_args or {}).get("target_token", -1)
        enabled = 0 <= target < self.token_ids.numel()
        self.host[req_idx] = target if enabled else -1
        return enabled

    def apply_staged_writes(self):
        self.targets.copy_(self.host.pin_memory(), non_blocking=True)

    def apply(self, logits, ctx):
        targets = self.targets[ctx.expanded_idx_mapping].unsqueeze(1)
        selected = self.token_ids == targets
        allowed = (selected & logits.isfinite()).any(dim=1, keepdim=True)
        return logits.masked_fill_(allowed & ~selected, -torch.inf)
```

- **Copy a snapshot.** `self.host.pin_memory()` makes a separate pinned copy. The CPU can update `self.host` for the next step while the GPU is still reading the snapshot.
- **Keep the decision on the GPU.** `allowed` has shape `[num_logits_rows, 1]` and is true only where the selected token has a finite score. For B, `-1` matches no token. Using `torch.nonzero()` on a CUDA mask to collect enabled rows would make the CPU wait for the GPU to determine the result size.

This example builds a mask the size of the logits tensor for clarity. For a large vocabulary, account for that temporary memory when designing your processor.

## Load the processor and configure requests

The set of processors stays fixed for the lifetime of the engine. Each request can supply [custom arguments](custom_arguments.md) to the loaded processors.

### Offline inference

Pass the class or its import path (`module:ClassName`) to `LLM`. Here A and B use the same prompt. Only A supplies `target_token` in `SamplingParams.extra_args`.

```python
from vllm import LLM, SamplingParams

from target_token import TargetTokenLogitsProcessor

if __name__ == "__main__":
    llm = LLM(
        model="facebook/opt-125m",
        logits_processors=[TargetTokenLogitsProcessor],
    )
    outputs = llm.generate(
        ["Hello", "Hello"],
        [
            SamplingParams(max_tokens=1, extra_args={"target_token": 67}),
            SamplingParams(max_tokens=1),
        ],
    )
    for output in outputs:
        print(output.outputs[0].token_ids)
```

The first line should print `[67]`. The second request samples normally and can also produce 67 by chance.

For `AsyncLLM`, pass the same `logits_processors` list to `AsyncEngineArgs` and the per-request `SamplingParams` to `generate()`.

### Online serving

Make the module importable by the server and its workers. If you saved `target_token.py` in the current directory, run the following command.

```bash
PYTHONPATH="$PWD${PYTHONPATH:+:$PYTHONPATH}" vllm serve facebook/opt-125m \
    --logits-processors target_token:TargetTokenLogitsProcessor
```

Send `vllm_xargs` in the request body. The processor receives these values in `sampling_params.extra_args`.

```bash
curl http://localhost:8000/v1/completions \
    -H "Content-Type: application/json" \
    -d '{
        "model": "facebook/opt-125m",
        "prompt": "Hello",
        "max_tokens": 1,
        "vllm_xargs": {"target_token": 67}
    }'
```

With the OpenAI Python SDK, pass `extra_body={"vllm_xargs": {"target_token": 67}}` to `client.completions.create()`.

### Automatic loading with Python entry points

To load the processor automatically, register it in your package's `pyproject.toml` and install the package in the vLLM environment.

```toml
[project.entry-points."vllm.logits_processors"]
target_token = "target_token:TargetTokenLogitsProcessor"
```

For generation models, vLLM loads processors in this entry point group before those listed explicitly. Choose one registration method per processor to avoid applying it twice.
