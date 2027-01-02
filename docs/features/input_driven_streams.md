# Input-Driven Streams

An input-driven stream is a streaming-input request to a model that keeps per-request state and declares `persistent_state_stream_mode = "input_driven"`. The caller sends inputs as they arrive, such as the chunks of an audio stream. The model applies each input to the request's state, and core returns the tokens that input produced in one output, the input's completion report. Core never feeds those tokens back as input. The model declares the mode; no serving option enables or disables it. [Persistent-State Support](../contributing/model/persistent_state.md) describes what such a model declares.

## Open a stream

Pass an async generator of `StreamingInput` to `AsyncLLM.generate`:

```python
from vllm.engine.protocol import StreamingInput
from vllm.sampling_params import RequestOutputKind, SamplingParams
from vllm.v1.engine.async_llm import AsyncLLM


async def inputs(prompts):
    for prompt in prompts:
        yield StreamingInput(prompt=prompt)


async def run_stream(engine: AsyncLLM, prompts) -> str:
    params = SamplingParams(temperature=0.0, output_kind=RequestOutputKind.DELTA)
    text = ""
    async for output in engine.generate(inputs(prompts), params, "stream-0"):
        # An output with `finished` False is one input's completion report.
        text += output.outputs[0].text
    return text
```

`generate` is an async generator. When the caller first reads it, `AsyncLLM` asks the engine to admit the stream, before it reads the first input. It then reads and sends inputs, at most `max_pending_stream_inputs` (default 8) ahead of the completion reports the caller has received, and closes the stream when the input generator ends. An open stream holds its state and counts against `max_num_active_seqs` (default `max_num_seqs`) while it waits for input, so end the input generator to free it.

Core runs each input whole in one row, the stream's part of one step, so every input must fit one otherwise empty step: its tokens within `max_num_batched_tokens`, and within `max_num_scheduled_tokens` when that is set, and its multimodal items within the encoder compute budget and the encoder cache. Under async scheduling, core schedules a stream's next input while the rows of earlier inputs are still in flight.

## Outputs

A stream yields one completion report per applied input and then one final output, in input order. At a stop, the final output takes the place of the stopping input's completion report.

| Output | `finished` | `finish_reason` | Tokens |
| ------ | ---------- | --------------- | ------ |
| Completion report, one per applied input | `False` | `"stop"` | The tokens that input produced, possibly none |
| Final output after the input generator ends | `True` | `"stop"` | None |
| Final output at a stop: a row returns the EOS token or a token in `stop_token_ids` | `True` | `"stop"` | That input's tokens through the stop token |
| Final output when an input would take the stream's positions past `max_model_len` | `True` | `"length"` | None |

A completion report means that the model applied the input without a failure. At a stop, core drops the stream's later inputs. `AsyncLLM` decodes across inputs, so the texts of the outputs, joined with no separator, are one decode of the stream's tokens.

A client that drives the engine core without `AsyncLLM` sees each completion report as an `EngineCoreOutput` whose `finish_reason` is `FinishReason.INPUT_COMPLETE`, the integer 5 on the engine-core protocol, and whose `terminal` is false. The output whose `terminal` is true ends the stream. `CompletionOutput.finish_reason` and the API responses show `FinishReason.INPUT_COMPLETE` as `"stop"`.

For an input-driven model, vLLM's latency metrics take one sample per row. The first input's row records the time to first token, measured from the first input's arrival, and each later row records the interval since the previous row as an inter-token latency sample, with or without tokens. Those intervals include the wait for the next input.

## Request parameters

| Class | Parameters | Rule |
| ----- | ---------- | ---- |
| Refused for every request | `structured_outputs`, `min_tokens` above 0, `repetition_detection`, `trace_decode_token_ids`, `logprobs`, `logprob_token_ids`, `prompt_logprobs`, `prompt_logprob_token_ids`, `lora_request` | Refused |
| Refused for a stream | `n` above 1, an `output_kind` other than `DELTA`, `stop`, `presence_penalty`, `frequency_penalty`, `repetition_penalty`, `bad_words`, `thinking_token_budget`, and custom logits processors loaded in the server | Refused |
| Ignored | `max_tokens`, `flat_logprobs`, `prompt_logprob_start`, `skip_clone` | The model's `persistent_state_max_row_output_tokens` limits each input's output, and no count limits the stream's. |
| Fixed | Every other field, such as `temperature`, `seed` and `stop_token_ids` | Takes the value passed to `generate`. An input whose `StreamingInput.sampling_params` changes it is refused. |

A refusal raises `VLLMValidationError` with the message `<field> is not supported for this model`, or `<field> must keep the value the stream was admitted with` for a changed fixed field, and with `parameter` set to the field.

## Errors

A parameter refused in the arguments of `generate` raises before core admits the stream. If the engine is paused, is shutting down or already holds `max_num_active_seqs` active requests, `generate` raises `StreamAdmissionError`.

After admission, four errors end the stream after the inputs sent before them: an input that `AsyncLLM` refuses; an input that core cannot apply, such as one too large for one step; an input whose multimodal items core's multimodal processor cache no longer holds, an error the client may retry; and an exception that the input generator raises. Core applies the earlier inputs, `generate` yields their completion reports and then raises the error, unless core ends the stream first at a stop, a failed row, an abort or an earlier input that ends the stream. A failed row ends the stream after the completion reports of the inputs before it, and its input and every later input get none. A failed KV cache allocation, which core logs as an error, ends the stream at once: the inputs whose rows are still in flight get no completion report. An input that core fails to preprocess ends the stream with a final output whose `finish_reason` is `"error"`.

| Cause | Code | `generate` raises |
| ----- | ---- | ----------------- |
| A refused or changed parameter, or an input that does not fit one step | `validation_error` | `VLLMValidationError` |
| Engine paused or shutting down, or the active-request limit reached | `engine_paused`, `engine_shutting_down`, `active_limit` | `StreamAdmissionError` |
| An input's multimodal items are missing from core's multimodal processor cache | `multimodal_cache_miss` | `RetryableRequestError` |
| The model reports a row failed | `model_failure` | `GenerationError` |
| A row returns more than `persistent_state_max_row_output_tokens` tokens | `row_bound_exceeded` | `GenerationError` |
| The KV cache cannot allocate the slots of an input that fits one step | `kv_allocation_failed` | `GenerationError` |

`engine_paused`, `engine_shutting_down` and `active_limit` are the reasons that `StreamAdmissionError.reason` carries; the other codes are `RequestError.code` values on the engine-core output. A `GenerationError`, `RetryableRequestError` included, carries the message only. For `row_bound_exceeded` the message names `persistent_state_max_row_output_tokens` and its value, and core logs a warning that names the request. A cancelled consumer aborts the stream at once, and completion reports that it has not received are lost.

## Requests without streaming input

A request of an input-driven model without streaming input, such as a prompt passed to `LLM.generate` or a completion request, is one input in one row. It returns one output with every token of the row and `finish_reason` `"stop"`. Its prompt must fit one step, or the request fails with `VLLMValidationError`. It is refused the parameters refused for every request, ignores `max_tokens`, and keeps every other parameter, stop strings and `RequestOutputKind.FINAL_ONLY` included.

## Speech-to-text routes

`/v1/audio/transcriptions` and `/v1/audio/translations` do not currently serve an input-driven model: they answer status 400 with the message `The Transcriptions API is not supported for this model`, or `The Translations API` for translations. Those routes send each audio chunk of a file as a separate request, which would lose the state that a stream carries from one chunk to the next.

As for any model, `/v1/realtime` serves an input-driven model only if it implements `SupportsRealtime`. The route puts each output's token ids on the queue that the model's `buffer_realtime_audio` reads only when the model's `realtime_feeds_output_tokens` is true; an input-driven model sets it false. For every model, the route sends no `transcription.delta` for an output that carries no token and does not finish the request. When `generate` raises, the route sends one `error` event with code `processing_error` and no `transcription.done`. The route still passes the model's `realtime_max_tokens` as `max_tokens`, which core ignores in this mode.
