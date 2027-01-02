# Persistent-State Support

This page is for a model that keeps per-request state its tokens cannot rebuild, such as the caches of a streaming encoder. It lists the facts such a model declares, what core does with each, and what a model in the input-driven stream mode must provide. [Input-Driven Streams](../../features/input_driven_streams.md) describes that mode from the caller's side.

## Declare the state

The model keeps its state in a KV cache group whose `ManagerConfig.recomputable` is false, one page per request. The state layer returns a `MambaSpec` whose `mamba_type` is `MambaAttentionBackendEnum.PERSISTENT_STATE` and registers it with `MambaManager.layer_config(spec, recomputable=False)`. `MambaSpec.initial_values` gives each state tensor's value before the page's first read; `None` means zeros.

The model class implements [SupportsPersistentState][vllm.model_executor.models.interfaces.SupportsPersistentState]. Core requires the interface and the group together and fails at startup if a model has one without the other.

Core cannot rebuild the state, so it never preempts a request that holds a page, and at startup it requires the KV cache to hold every request that can be active (`max_num_active_seqs`, or `max_num_seqs` when that is unset) at its largest footprint: its page, plus the blocks of `max_model_len` tokens in each recomputable group, such as an attention group. For such a model core also refuses prefix caching, KV and encoder connectors, speculative decoding, pipeline, data and tensor parallelism above 1, M-RoPE, and `request_failure_policy="recompute"`, each with the message `<option> is not supported for this model`.

Core frees a request's page when the request finishes, also while rows of the request are still in flight, and may allocate the page to another request at once. The model runner writes the new owner's initial values on its own CUDA stream, in the step that first schedules the new owner, so stream order places them after every earlier row's work. A model that writes state on another CUDA stream must therefore make the model runner's stream wait for that work within the same step.

`SupportsPersistentState` carries these class attributes, which `ModelConfig` exposes as properties of the same names:

| Attribute | Default | What core does with it |
| --------- | ------- | ---------------------- |
| `persistent_state_stream_mode` | `"turn"` | Sets the mode of every request that holds state: `"turn"` or `"input_driven"` ([Streams](#streams)). |
| `persistent_state_max_row_output_tokens` | `None` | The row bound of an input-driven model: the most tokens one row returns. The input-driven mode requires a value of at least 1. |
| `persistent_state_reads_positions` | `True` | The forward reads `positions`, so core offsets them by the tokens it drops from a request's history. With `False`, core adds no offset. |
| `persistent_state_accepts_synthetic_warmup` | `True` | Startup may run batches of synthetic requests through the model. With `False`, startup skips the kernel warmup steps (`warmup_kernels`) and the extensible KV cache's sizing steps (`run_kv_cache_sizing_warmup`), and core refuses `enable_fault_tolerance` and `enable_elastic_ep`, which rerun them. The model must still accept the dummy forward passes that remain: the memory profiling run, the compile warmup runs, CUDA graph capture and the sampler warmup. |
| `persistent_state_resumable_stops` | `frozenset({"eos"})` | In the turn mode, the stops (`"eos"`, `"max_tokens"`) at which a stream takes its next input instead of ending. Core does not read it in the input-driven mode. |
| `persistent_state_chunked_prefill` | `False` | The forward gives the same output and page for any split of an input into prefill chunks. Without it, core turns chunked prefill off and refuses `enable_chunked_prefill`. |

## Streams

A request that holds state becomes a stream when its caller passes an async generator of `StreamingInput` to `AsyncLLM.generate`. Both modes keep the request's page from one input to the next.

- In `"turn"`, a stream ends each input with a resumable stop (`persistent_state_resumable_stops`), and core appends the next input to the request.
- In `"input_driven"`, a stream stays resident on the worker and takes each input in place, and the tokens it emits never become input. Each input runs whole in one row, one request's part of one step, and core reports each input's completion. Under async scheduling, core schedules a stream's next input while earlier rows of the stream are still in flight.

Before `AsyncLLM` reads the first input, it asks the engine core to admit the stream (`EngineCore.admit_stream`). Core refuses the stream while the engine is paused (`engine_paused`) or shutting down (`engine_shutting_down`), or while its active requests reach `max_num_active_seqs` (`active_limit`), and `generate` raises `StreamAdmissionError`. Admission counts every request that holds a row or waits in a queue; under priority scheduling it counts every row holder but, of the waiting requests without streaming input, only those whose priority value is at most the stream's. An admitted stream counts against `max_num_active_seqs` until it ends, also while it waits for input. `AsyncLLM` sends at most `max_pending_stream_inputs` (default 8) inputs ahead of the outputs the caller has received, and closes the stream once, when the input generator ends. Core publishes the stream's one terminal output after it frees the stream's page. Request ids are unique among held requests: a new stream or request that reuses the id of a held request also ends the held request.

### Turn streams

Core appends each input of a turn stream to the request and runs it until a stop. At a resumable stop the stream parks until its next input, or takes an input already queued; any other stop ends the stream, and so does an input that would take its positions past `max_model_len`, with `finish_reason` `"length"`. If every KV cache group of the model holds state, core drops the history before the computed tokens when it appends an input, so the host keeps a bounded history, and with `persistent_state_reads_positions` it offsets the positions by the dropped tokens, so that they stay absolute; a model that also has a recomputable group keeps its full history.

A stream keeps the structured outputs of its first input: core compiles one grammar for the whole stream and refuses an input whose `structured_outputs` differ. `AsyncLLM` refuses for a stream `n` above 1, an `output_kind` other than `DELTA`, `stop`, `presence_penalty`, `frequency_penalty`, `repetition_penalty`, `bad_words`, `prompt_logprobs` and `thinking_token_budget`, whose effects would outlive a turn, and custom logits processors loaded in the server, each with the message `<parameter> is not supported for this model`. An input that core cannot apply, such as one without tokens, ends its stream with an error, and so does an input whose multimodal items core's multimodal processor cache no longer holds.

## Input-driven models

Core refuses at startup an input-driven model that has a recomputable KV cache group, declares `persistent_state_chunked_prefill`, or leaves `persistent_state_max_row_output_tokens` unset or below 1.

The model runner calls `ModelState.add_request` once per stream, with the stream's first input, and `ModelState.remove_request` once, when the stream ends; a later input reaches the model runner without either call. Core tests each token a row returns, in order, against the EOS token, unless `ignore_eos` is set, and against `stop_token_ids`; the first match ends the stream. A model that never ends a stream on its own emits neither. An input that would take the stream's positions past `max_model_len` ends the stream with `finish_reason` `"length"`. With `persistent_state_reads_positions`, a stream's positions continue from one input to the next; without it, they restart with each input.

Core cannot check the following duties, so the model must meet them:

| Duty | What the model does |
| ---- | ------------------- |
| Input independence | A row's state update and tokens depend only on the request's page and the row's input. |
| Row output | The model state installs its own sampler through `ModelState.custom_sampler`. The sampler returns a `SamplerOutput` whose `sampled_token_ids` has one row per request, as wide as the row bound, and whose `num_sampled` gives each row's count, from 0 to the row bound. A row returns every token the model emits for its input. |
| Row bound | A row that would need more tokens than the row bound sets its failure flag and returns a count above the bound. Core ends its request with the `RequestError` code `row_bound_exceeded`. Core also ends a request with that code when a count falls outside 0 to the row bound without the flag. |
| Failure flag | `SamplerOutput.failed`, one boolean per row, marks a row whose state the model could not advance, and core ends its request with the code `model_failure`. `ModelState.take_failed_requests()` still reports failures the model knows on the host when it issues the step. The model writes a row's flag only in the work of the step that runs the row: its forward pass, its sampler or `ModelState.postprocess_state`. The flag must not change until core processes that step's output. At most `max_concurrent_batches` steps are in flight, so a model whose flags need fixed device addresses, for a captured graph, keeps that many flag buffers and takes them in launch order. |
| No change after a failure | After the model reports a row failed, no later row of that request commits state or emits tokens, including rows launched before core has collected the failure. The model keeps the failure where those rows read it on the device, for example in the request's page. |
| Realtime | A model that implements [SupportsRealtime][vllm.model_executor.models.interfaces.SupportsRealtime] sets `realtime_feeds_output_tokens = False`, so `/v1/realtime` does not queue its output token ids for `buffer_realtime_audio`. |

[Model-State Graphs and Lifecycle Hooks](../../design/model_runner_v2.md#model-state-graphs-and-lifecycle-hooks) describes the `ModelState` hooks for a model's own working memory and CUDA graphs.

## Example in-tree

`StubInputDrivenPersistentStateForCausalLM` in [tests/plugins/vllm_add_dummy_model/vllm_add_dummy_model/my_persistent_state.py](../../../tests/plugins/vllm_add_dummy_model/vllm_add_dummy_model/my_persistent_state.py) is a minimal input-driven model. Its sampler returns each row's tokens, count and failure flag from the state layer, and keeps the flags in `max_concurrent_batches` buffers.
