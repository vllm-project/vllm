# Custom Logits Processors

A logits processor changes the scores of candidate tokens before vLLM samples
the next token. You can load your own processor when the engine starts and
configure it separately for each request.

Suppose request A asks to keep only token 67, while request B uses the model's
usual distribution. The sampler passes both requests to your processor in one
tensor. If B comes first on the next step, how does the processor know which
row to change?

## How does a logits row find its request?

[Model Runner V2 (MRV2)](../design/model_runner_v2.md) gives each active
request a **slot** in a persistent table. The slot stays fixed until
the request leaves the batch. On each step, the runner builds a mapping from the
current batch to those slots. This lets the runner reorder the batch without
moving every processor's state.

In this example, A occupies slot 2 and B occupies slot 5. Each row of
`logits` holds one score per vocabulary token. Follow the arrows to find
the setting for each row.

```text
                  Step 1                        Step 2
              row   slot   target           row   slot   target
                0 --> 2 --> 67  (A)           0 --> 5 --> off (B)
                1 --> 5 --> off (B)           1 --> 2 --> 67  (A)

row to slot       [2, 5]                        [5, 2]
```

With [speculative decoding](speculative_decoding/README.md), a request can
occupy several rows in one step. Suppose A has two draft tokens and B has
none. A needs two rows to verify the draft tokens and one more to predict
the next token if both are accepted.

```text
Batch position       0       1
Request              B       A
idx_mapping          5       2
                     |       +-------+-------+
                     |       |       |       |
Logits row           0       1       2       3
expanded_idx_mapping 5       2       2       2
Target              off     67      67      67
```

The sampler passes the mapping to `apply(logits, ctx)` in
[`LogitsContext`][vllm.v1.worker.gpu.sample.logits_processor.interface.LogitsContext].
`ctx.idx_mapping` has one entry per request.
**`ctx.expanded_idx_mapping` has one entry per logits row.** A single lookup,
`targets[ctx.expanded_idx_mapping]`, works for both layouts.

## Let the CPU prepare the next step

The CPU can prepare the next batch while the GPU is still sampling the
current one. MRV2 separates the work that happens when a request joins
the batch from the work that happens on every sampling step.

```text
CPU   add_request(A)   add_request(B)    apply_staged_writes()
      set slot 2       reset slot 5      queue a snapshot
                                                |
GPU   finish the previous step  ----------------+--> copy --> forward --> apply()
                                                                         ^
                                                      current row map ---+
```

Subclass [`LogitsProcessor`][vllm.v1.worker.gpu.sample.logits_processor.interface.LogitsProcessor].
Use the MRV2 interface shown below even though the Python import path
contains `v1`. The loader rejects processors written for Model Runner V1.

Only `apply()` is abstract. A processor that applies the same rule to every
row can implement just that method. Add the other hooks as needed.

| Hook | When to use it |
| --- | --- |
| `__init__(vllm_config, req_states)` | Allocate space for `req_states.max_num_reqs` slots. Keep a reference to the read-only request state if you need token history. |
| `validate_params(sampling_params)` | Check request arguments in this class method and raise `ValueError` for invalid values. |
| `add_request(req_idx, sampling_params)` | Initialize the slot and return whether the request uses this processor. |
| `apply_staged_writes()` | Flush the accumulated updates once before the forward pass on steps that admit new requests. |
| `apply(logits, ctx)` | Transform the batch of shape `[num_logits_rows, vocab_size]` and return the logits. You can modify them in place. |

Two consequences matter for A and B.

- **A disabled request still has rows.** Returning `False` for B helps the
  sampler skip processing when the whole batch can bypass it. Since A needs
  the processor, `apply()` receives both requests and must leave B's rows alone.
- **A slot can change owners.** When A finishes, a new request C can reuse
  slot 2. There is no removal hook. If C omits the setting, `add_request()`
  must clear slot 2 or C will inherit A's token 67.

## Where the processor runs

The order matters because a previous stage may have already ruled out a
token, and a later stage may override your choice.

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

Your processor sees unscaled scores. Preserve any `-inf` masks from earlier
stages. If a request exhausts its thinking budget, the sampler can still
force the end marker after your processor runs.

## Example processor for a single allowed token

Save this example as `target_token.py`. A request opts in by supplying a
`target_token` ID. The processor rejects negative IDs. If the ID exceeds the
vocabulary range or an earlier stage has masked the token, it leaves the
row unchanged.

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

The example keeps the CPU free to prepare the next step in two ways.

- **Copy a snapshot.** The CPU can update `self.host` for the next step
  while the GPU reads the separate pinned copy. Reusing a single mutable
  pinned buffer could overwrite the values before the GPU finishes reading them.
- **Keep the decision on the GPU.** The `allowed` tensor has shape
  `[num_logits_rows, 1]`. For B, the sentinel `-1` matches no token, so the
  mask leaves the entire row alone. Using `torch.nonzero()` to collect just
  the enabled rows would make the CPU wait for the GPU to determine how
  many rows matched.

This example builds a mask the size of the logits tensor for clarity.
For a large vocabulary, account for that temporary memory when designing
your processor.

## Load the processor and configure requests

Load the class once at engine startup. Each request can pass
[custom arguments](custom_arguments.md) to the loaded processor. The set of
available processors stays fixed for the lifetime of the engine.

### Offline inference

Pass the class or its import path (`module:ClassName`) to `LLM`. Here A
requests token 67 and B omits the setting.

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

For `AsyncLLM`, pass the same `logits_processors` list to `AsyncEngineArgs`
and the per-request `SamplingParams` to `generate()`.

### Online serving

Make the module importable by the server and its workers. If you saved
`target_token.py` in the current directory, run the following command.

```bash
PYTHONPATH="$PWD${PYTHONPATH:+:$PYTHONPATH}" vllm serve facebook/opt-125m \
    --logits-processors target_token:TargetTokenLogitsProcessor
```

Send `vllm_xargs` in the request body. The processor receives these values
in `sampling_params.extra_args`.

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

With the OpenAI Python SDK, pass
`extra_body={"vllm_xargs": {"target_token": 67}}` to `client.completions.create()`.

### Automatic loading with Python entry points

To load the processor automatically, register it in your package's
`pyproject.toml` and install the package in the vLLM environment.

```toml
[project.entry-points."vllm.logits_processors"]
target_token = "target_token:TargetTokenLogitsProcessor"
```

For generation models, vLLM loads all processors in this entry point group
before those listed explicitly. Choose one registration method per
processor to avoid applying it twice.
