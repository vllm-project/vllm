# Persistent-State Support

This page is for a model that keeps per-request state its tokens cannot rebuild, such as the caches of a streaming encoder. It lists the facts such a model declares, what core does with each, and how core serves its streams.

## Declare the state

The model keeps its state in a KV cache group whose `ManagerConfig.recomputable` is false, one page per request. The state layer returns a `MambaSpec` whose `mamba_type` is `MambaAttentionBackendEnum.PERSISTENT_STATE` and registers it with `MambaManager.layer_config(spec, recomputable=False)`. `MambaSpec.initial_values` gives each state tensor's value before the page's first read; `None` means zeros.

The model class implements [SupportsPersistentState][vllm.model_executor.models.interfaces.SupportsPersistentState]. Core requires the interface and the group together and fails at startup if a model has one without the other.

Core cannot rebuild the state, so it never preempts a request that holds a page, and at startup it requires the KV cache to hold every request that can be active (`max_num_active_seqs`, or `max_num_seqs` when that is unset) at its largest footprint: its page, plus the blocks of `max_model_len` tokens in each recomputable group, such as an attention group. For such a model core also refuses prefix caching, KV and encoder connectors, speculative decoding, pipeline, data and tensor parallelism above 1, M-RoPE, and `request_failure_policy="recompute"`, each with the message `<option> is not supported for this model`.

Core frees a request's page when the request finishes, also while rows of the request are still in flight, and may allocate the page to another request at once. The model runner writes the new owner's initial values on its own CUDA stream, in the step that first schedules the new owner, so stream order places them after every earlier row's work. A model that writes state on another CUDA stream must therefore make the model runner's stream wait for that work within the same step.

`SupportsPersistentState` carries these class attributes, which `ModelConfig` exposes as properties of the same names:

| Attribute | Default | What core does with it |
| --------- | ------- | ---------------------- |
| `persistent_state_reads_positions` | `True` | The forward reads `positions`, so core offsets them by the tokens it drops from a request's history. With `False`, core adds no offset. |
| `persistent_state_accepts_synthetic_warmup` | `True` | Startup may run batches of synthetic requests through the model. With `False`, startup skips the kernel warmup steps (`warmup_kernels`) and the extensible KV cache's sizing steps (`run_kv_cache_sizing_warmup`), and core refuses `enable_fault_tolerance` and `enable_elastic_ep`, which rerun them. The model must still accept the dummy forward passes that remain: the memory profiling run, the compile warmup runs, CUDA graph capture and the sampler warmup. |
| `persistent_state_resumable_stops` | `frozenset({"eos"})` | The stops (`"eos"`, `"max_tokens"`) at which a stream takes its next input instead of ending. |
| `persistent_state_chunked_prefill` | `False` | The forward gives the same output and page for any split of an input into prefill chunks. Without it, core turns chunked prefill off and refuses `enable_chunked_prefill`. |

## Streams

A request that holds state becomes a stream when its caller passes an async generator of `StreamingInput` to `AsyncLLM.generate`. The stream keeps the request's page from one input to the next.

Before `AsyncLLM` reads the first input, it asks the engine core to admit the stream (`EngineCore.admit_stream`). Core refuses the stream while the engine is paused (`engine_paused`) or while its active requests reach `max_num_active_seqs` (`active_limit`), and `generate` raises `StreamAdmissionError`. Admission counts every request that holds a row. An admitted stream counts against `max_num_active_seqs` until it ends, also while it waits for input. `AsyncLLM` sends at most `max_pending_stream_inputs` (default 8) inputs ahead of the outputs the caller has received, and closes the stream once, when the input generator ends. Core publishes the stream's one terminal output after it frees the stream's page. Request ids are unique among held requests: a new stream or request that reuses the id of a held request also ends the held request.

Core appends each input of a stream to the request and runs it until a stop. At a resumable stop the stream parks until its next input, or takes an input already queued; any other stop ends the stream, and so does an input that would take its positions past `max_model_len`, with `finish_reason` `"length"`. If every KV cache group of the model holds state, core drops the history before the computed tokens when it appends an input, so the host keeps a bounded history, and with `persistent_state_reads_positions` it offsets the positions by the dropped tokens, so that they stay absolute; a model that also has a recomputable group keeps its full history.

A stream keeps the structured outputs of its first input: core compiles one grammar for the whole stream and refuses an input whose `structured_outputs` differ. `AsyncLLM` refuses for a stream `n` above 1, an `output_kind` other than `DELTA`, `stop`, `presence_penalty`, `frequency_penalty`, `repetition_penalty`, `bad_words`, `prompt_logprobs` and `thinking_token_budget`, whose effects would outlive a turn, and custom logits processors loaded in the server, each with the message `<parameter> is not supported for this model`. An input that core cannot apply, such as one without tokens, ends its stream with an error, and so does an input whose multimodal items core's multimodal processor cache no longer holds.

[Model-State Graphs and Lifecycle Hooks](../../design/model_runner_v2.md#model-state-graphs-and-lifecycle-hooks) describes the `ModelState` hooks for a model's own working memory and CUDA graphs.
