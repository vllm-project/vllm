# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

import asyncio
import itertools
import json
import time
from collections.abc import AsyncGenerator, AsyncIterator, Iterable
from collections.abc import Sequence as GenericSequence
from typing import NamedTuple, Self, cast

from fastapi import Request

from vllm.engine.protocol import EngineClient
from vllm.entrypoints.generate.base.protocol import (
    PerRequestMetrics,
    RequestResponseMetadata,
)
from vllm.entrypoints.generate.base.serving import (
    GenerateBaseServing,
    build_per_request_timing_metrics,
    build_spec_decoding_metrics,
    clamp_prompt_logprobs,
    clamp_prompt_logprobs_async,
    completion_top_logprobs_limit,
    format_token_id_placeholder,
)
from vllm.entrypoints.openai.completion.protocol import (
    CompletionLogProbs,
    CompletionRequest,
    CompletionResponse,
    CompletionResponseChoice,
    CompletionResponseStreamChoice,
    CompletionStreamResponse,
)
from vllm.entrypoints.openai.models.serving import OpenAIServingModels
from vllm.entrypoints.serve.engine.protocol import (
    ErrorResponse,
    PromptTokenUsageInfo,
    UsageInfo,
)
from vllm.entrypoints.serve.utils.api_utils import get_max_tokens, should_include_usage
from vllm.entrypoints.serve.utils.request_logger import RequestLogger
from vllm.exceptions import GenerationError, VLLMValidationError
from vllm.inputs import EngineInput
from vllm.logger import init_logger
from vllm.logprobs import Logprob, PromptLogprobs
from vllm.outputs import RequestOutput
from vllm.renderers import BaseRenderer
from vllm.renderers.online_renderer import OnlineRenderer
from vllm.sampling_params import (
    STOP_STRINGS_REQUIRE_TOKENIZER_ERROR,
    BeamSearchParams,
    SamplingParams,
)
from vllm.tokenizers import TokenizerLike
from vllm.tokenizers.detokenizer_utils import decode_token_ids_with_offsets
from vllm.tokenizers.hf import (
    batch_decode_singleton_tokens,
    encode_with_special_tokens_mask,
    get_encoding_added_token_mask,
    get_encoding_offsets,
    get_tokenizer_component_config,
    hf_singleton_text_mismatch,
)
from vllm.utils.async_utils import make_async, merge_async_iterators
from vllm.utils.collection_utils import as_list
from vllm.utils.serial_utils import numpy2base64

logger = init_logger(__name__)


def _padded_prompt_logprobs(
    prompt_logprobs: PromptLogprobs | None, num_prompt_tokens: int
) -> PromptLogprobs:
    """One entry per prompt token; a request aborted mid-prefill has logprobs
    only for the prompt tokens it processed, or none."""
    if prompt_logprobs is not None and len(prompt_logprobs) == num_prompt_tokens:
        return prompt_logprobs
    logprobs = list(prompt_logprobs or [])
    return logprobs + [None] * (num_prompt_tokens - len(logprobs))


def _get_echoed_prompt_logprobs(
    prompt_token_ids: list[int],
    prompt_logprobs: PromptLogprobs | None,
    echo_mask: list[bool] | None,
) -> tuple[list[int], PromptLogprobs]:
    """Select visible prompt IDs and logprobs without changing engine inputs."""
    logprobs = _padded_prompt_logprobs(prompt_logprobs, len(prompt_token_ids))
    if echo_mask is None:
        return prompt_token_ids, logprobs

    visible_ids: list[int] = []
    visible_logprobs: PromptLogprobs = []
    for i, (token_id, logprob) in enumerate(zip(prompt_token_ids, logprobs)):
        if i < len(echo_mask) and not echo_mask[i]:
            continue
        visible_ids.append(token_id)
        visible_logprobs.append(logprob)
    return visible_ids, visible_logprobs


def _get_source_text_offsets(
    text: str,
    offsets: GenericSequence[tuple[int, int]],
    special_tokens_mask: GenericSequence[int] | None = None,
) -> list[int] | None:
    if special_tokens_mask is None:
        special_tokens_mask = [int(start == end == 0) for start, end in offsets]
    if len(offsets) != len(special_tokens_mask) or any(
        not 0 <= start <= end <= len(text) for start, end in offsets
    ):
        return None
    first_source = next(
        (i for i, special in enumerate(special_tokens_mask) if not special), None
    )
    if first_source is None:
        return None
    starts = [start for start, _ in offsets]
    next_start = len(text)
    for i in range(len(starts) - 1, -1, -1):
        if special_tokens_mask[i]:
            starts[i] = 0 if i < first_source else next_start
        elif starts[i] > next_start:
            # A postprocessor can emit the same source sequence more than once.
            return None
        else:
            next_start = starts[i]
    return [*starts, len(text)]


def _has_untrimmed_source_offsets(tokenizer: TokenizerLike) -> bool:
    backend = getattr(tokenizer, "backend_tokenizer", None)
    if backend is None:
        return False
    try:
        processor = backend.post_processor
    except (AttributeError, TypeError, ValueError):
        return False
    if processor is None:
        return True
    config = get_tokenizer_component_config(processor)
    if config is None:
        return False
    processors = [config]
    while processors:
        config = processors.pop()
        if config.get("trim_offsets", False):
            return False
        processors.extend(config.get("processors", []))
    return True


class _EchoFallback(NamedTuple):
    special_tokens_mask: list[int]
    last_source: int

    @classmethod
    def from_mask(cls, mask: list[int] | None) -> Self | None:
        if mask is None or not any(mask) or 0 not in mask:
            return None
        return cls(mask, len(mask) - 1 - mask[::-1].index(0))


_PromptOffsets = list[int] | _EchoFallback | None


def _reported_token_pieces(
    tokenizer: TokenizerLike,
    token_ids: list[int],
    rows: PromptLogprobs,
    added: list[int] | None = None,
) -> Iterable[str | None]:
    for i, (tid, row) in enumerate(zip(token_ids, rows)):
        if added is not None and added[i]:
            yield ""
        elif row is None and i == 0:
            yield tokenizer.decode(tid)  # The first token has no prompt logprob.
        else:
            lp = row.get(tid) if row is not None else None
            yield lp.decoded_token if lp is not None else None


def _match_token_pieces(text: str, pieces: Iterable[str | None]) -> list[int] | None:
    starts = [0]
    for piece in pieces:
        if piece is None or not text.startswith(piece, starts[-1]):
            return None
        starts.append(starts[-1] + len(piece))
    return starts if starts[-1] == len(text) else None


def _get_prompt_text_offsets(
    tokenizer: TokenizerLike | None,
    token_ids: list[int],
    text: str,
    *,
    prompt_logprobs: PromptLogprobs | None = None,
    prompt_input: EngineInput | None = None,
    source_text: str | None = None,
) -> _PromptOffsets:
    """Return prompt starts and the continuation boundary in echoed text."""
    if tokenizer is None or not token_ids:
        return None
    source_offsets = None
    added = None
    if prompt_logprobs is not None and (
        not text.isascii() or len(prompt_logprobs) != len(token_ids)
    ):
        prompt_logprobs = None
    if prompt_input is not None and prompt_input["type"] == "token":
        if source_text == text and prompt_input["prompt_token_ids"] == token_ids:
            added = prompt_input.get("prompt_added_token_mask")
            if added is not None and len(added) != len(token_ids):
                added = None
            source_offsets = prompt_input.get("prompt_token_offsets")
            if source_offsets is not None and len(source_offsets) != len(token_ids):
                source_offsets = None
        if (echo_mask := prompt_input.get("prompt_echo_mask")) is not None:
            visible = [
                i for i in range(len(token_ids)) if i >= len(echo_mask) or echo_mask[i]
            ]
            token_ids = [token_ids[i] for i in visible]
            if added is not None:
                added = [added[i] for i in visible]
            if prompt_logprobs is not None:
                prompt_logprobs = [prompt_logprobs[i] for i in visible]
            if source_offsets is not None:
                source_offsets = [source_offsets[i] for i in visible]
    if not token_ids:
        return None
    if prompt_logprobs is not None and (
        matched := _match_token_pieces(
            text, _reported_token_pieces(tokenizer, token_ids, prompt_logprobs, added)
        )
    ):
        return matched

    def literal_slots(
        spans: list[tuple[int, int]], tokenizer: TokenizerLike
    ) -> list[int]:
        # An unmarked empty special-token span is only a candidate: the
        # remaining literal pieces must still reproduce the entire echo.
        return [
            start == end and (start == 0 or tid in tokenizer.all_special_ids)
            for (start, end), tid in zip(spans, token_ids)
        ]

    slots = source_mask = None
    needs_source_mask = False
    untrimmed_source = None
    if source_offsets is not None:
        if added is None:
            slots = literal_slots(source_offsets, tokenizer)
            # Template-inserted tokens need not be registered as special IDs.
            needs_source_mask = any(start == end != 0 for start, end in source_offsets)
        else:
            slots = source_mask = [
                bit or span == (0, 0) for bit, span in zip(added, source_offsets)
            ]
        untrimmed_source = _has_untrimmed_source_offsets(tokenizer)
        if (
            untrimmed_source
            and not needs_source_mask
            and hf_singleton_text_mismatch(tokenizer, token_ids, text, slots)
        ):
            starts = _get_source_text_offsets(text, source_offsets, source_mask)
            if starts is not None:
                return starts

    def match_decoded(mask: list[int] | None = None) -> list[int] | None:
        decoded = decode_token_ids_with_offsets(
            tokenizer, token_ids, special_tokens_mask=mask
        )
        if (
            decoded is not None
            and decoded[0] == text
            and len(decoded[1]) == len(token_ids)
        ):
            return [*decoded[1], len(text)]
        return None

    # A position mask preserves a literal copy of an added BOS/EOS token.
    if added is not None and any(added) and (matched := match_decoded(added)):
        return matched
    if matched := match_decoded():
        return matched
    special_ids = set(tokenizer.all_special_ids)
    special_mask = (
        None
        if special_ids.isdisjoint(token_ids)
        else [int(tid in special_ids) for tid in token_ids]
    )
    if (
        special_mask is not None
        and special_mask != added
        and (matched := match_decoded(special_mask))
    ):
        return matched
    # Some policies echo literal vocabulary pieces rather than decoded bytes.
    pieces = batch_decode_singleton_tokens(tokenizer, token_ids)

    def match_literals(mask: Iterable[int]) -> list[int] | None:
        def piece(i: int) -> str:
            return pieces[i] if pieces is not None else tokenizer.decode([token_ids[i]])

        return _match_token_pieces(
            text, ("" if hide else piece(i) for i, hide in enumerate(mask))
        )

    if matched := match_literals(itertools.repeat(0, len(token_ids))):
        return matched
    if (
        slots is not None
        and any(slots)
        and (pieces is not None or untrimmed_source)
        and (matched := match_literals(slots))
    ):
        return matched
    # Trimmed spans cannot establish decoded token starts. Tokenizer-added
    # tokens can still be matched as zero-width slots.
    if untrimmed_source is None:
        untrimmed_source = _has_untrimmed_source_offsets(tokenizer)
    mask_fallback = _EchoFallback.from_mask(added)
    if not untrimmed_source and pieces is None:
        if mask_fallback is not None:
            return mask_fallback
        # Without a mask or spans, token IDs cannot rule out template tokens.
        if special_mask is None and (
            added is not None
            or (
                source_offsets is not None
                and all(start != end for start, end in source_offsets)
            )
        ):
            return None
    cached_starts = None
    if untrimmed_source and source_offsets is not None:
        cached_starts = _get_source_text_offsets(text, source_offsets, source_mask)
        if cached_starts is not None and not needs_source_mask:
            return cached_starts
    # Normalization can change text without changing its token IDs. Encoding
    # offsets retain positions in the original echo rather than its decode.
    if (
        getattr(tokenizer, "is_fast", False)
        and getattr(tokenizer, "backend_tokenizer", None) is not None
    ):
        for add_special_tokens in (False, True):
            try:
                encoding = encode_with_special_tokens_mask(
                    tokenizer,
                    text,
                    add_special_tokens=add_special_tokens,
                    allow_value_error=untrimmed_source,
                )
            except (NotImplementedError, TypeError, ValueError):
                continue
            if encoding["input_ids"] != token_ids:
                continue
            mask = get_encoding_added_token_mask(encoding)
            if mask is not None and any(mask):
                if (
                    added is None
                    and mask != special_mask
                    and (matched := match_decoded(mask))
                ):
                    return matched
                if (pieces is not None or untrimmed_source) and (
                    matched := match_literals(mask)
                ):
                    return matched
            if cached_starts is not None and source_offsets is not None:
                if mask is None:
                    continue
                return (
                    _get_source_text_offsets(text, source_offsets, mask)
                    or cached_starts
                )
            if (
                untrimmed_source
                and (spans := get_encoding_offsets(encoding, tokenizer, text))
                is not None
            ):
                # Rebased pair spans may also contain a synthetic prefix space
                # at (0, 0). Use the same zero-width slots as the cached path.
                if getattr(encoding, "n_sequences", None) == 2:
                    mask = None
                if (
                    mask is None
                    and any(slots := literal_slots(spans, tokenizer))
                    and (matched := match_literals(slots))
                ):
                    return matched
                if (starts := _get_source_text_offsets(text, spans, mask)) is not None:
                    return starts
            if mask_fallback is None:
                mask_fallback = _EchoFallback.from_mask(mask)
    return cached_starts or mask_fallback


async def _get_prompt_text_offsets_async(
    renderer: BaseRenderer,
    token_ids: list[int],
    text: str,
    *,
    prompt_logprobs: PromptLogprobs | None = None,
    prompt_input: EngineInput,
    source_text: str | None,
) -> _PromptOffsets:
    return await make_async(_get_prompt_text_offsets, executor=renderer._executor)(
        renderer.tokenizer,
        token_ids,
        text,
        prompt_logprobs=prompt_logprobs,
        prompt_input=prompt_input,
        source_text=source_text,
    )


_PROBE_TEXT = "zZ_vllm_sse_probe_Zz"
_PROBE_INDEX = 987654321
_encode_delta_text = json.JSONEncoder(ensure_ascii=False).encode


def _delta_frame_template(
    request_id: str, created_time: int, model_name: str
) -> tuple[str, str, str] | None:
    """Split a probe chunk into the parts of a plain-delta SSE frame that are
    constant for a stream, so only index and text are rendered per chunk.

    Taking them from the serializer keeps frames byte-identical to
    `model_dump_json(exclude_unset=True)` if the models gain fields.

    Returns:
        `(prefix, infix, suffix)`, or None if the sentinels are ambiguous.

    """
    probe = CompletionStreamResponse(
        id=request_id,
        object="text_completion",
        created=created_time,
        model=model_name,
        choices=[
            CompletionResponseStreamChoice(
                index=_PROBE_INDEX,
                text=_PROBE_TEXT,
                logprobs=None,
                finish_reason=None,
                stop_reason=None,
                prompt_token_ids=None,
                token_ids=None,
                weight_versions=None,
            )
        ],
        kv_transfer_params=None,
    )
    frame = f"data: {probe.model_dump_json(exclude_unset=True)}\n\n"
    index, text = str(_PROBE_INDEX), json.dumps(_PROBE_TEXT)
    if frame.count(index) != 1 or frame.count(text) != 1:
        return None
    prefix, rest = frame.split(index, 1)
    infix, suffix = rest.split(text, 1)
    return prefix, infix, suffix


class OpenAIServingCompletion(GenerateBaseServing):
    def __init__(
        self,
        engine_client: EngineClient,
        models: OpenAIServingModels,
        *,
        online_renderer: "OnlineRenderer",
        request_logger: RequestLogger | None,
        return_tokens_as_token_ids: bool = False,
        enable_prompt_tokens_details: bool = False,
        enable_force_include_usage: bool = False,
        enable_log_outputs: bool = False,
        enable_log_deltas: bool = True,
        enable_per_request_metrics: bool = False,
    ):
        super().__init__(
            engine_client=engine_client,
            models=models,
            request_logger=request_logger,
            return_tokens_as_token_ids=return_tokens_as_token_ids,
        )

        self.online_renderer = online_renderer
        self.enable_prompt_tokens_details = enable_prompt_tokens_details
        self.enable_force_include_usage = enable_force_include_usage
        self.enable_log_outputs = enable_log_outputs
        self.enable_log_deltas = enable_log_deltas
        self.enable_per_request_metrics = enable_per_request_metrics

        self.default_sampling_params = self.model_config.get_diff_sampling_param()
        mc = self.model_config
        self.override_max_tokens = (
            self.default_sampling_params.get("max_tokens")
            if mc.generation_config not in ("auto", "vllm")
            else getattr(mc, "override_generation_config", {}).get("max_new_tokens")
        )

    def _needs_echo_offsets(self, request: CompletionRequest) -> bool:
        as_token_ids = request.return_tokens_as_token_ids
        return bool(
            request.echo
            and request.logprobs is not None
            and not request.return_token_ids
            and not (
                self.return_tokens_as_token_ids
                if as_token_ids is None
                else as_token_ids
            )
        )

    async def render_completion_request(
        self,
        request: CompletionRequest,
    ) -> list[EngineInput] | ErrorResponse:
        """Validate the model and preprocess a completion request.

        Delegates preprocessing logic to OnlineRenderer, adding the
        engine-aware checks (LoRA model validation, engine health).

        Returns:
            A list of engine_inputs on success, or an ErrorResponse on failure.

        """
        error_check_ret = await self._check_model(request)
        if error_check_ret is not None:
            return error_check_ret

        self._preflight(request.n or 1)

        if request.stop and self.renderer.tokenizer is None:
            # Reject before a streaming response can send its HTTP status.
            return self.create_error_response(
                STOP_STRINGS_REQUIRE_TOKENIZER_ERROR,
                param="stop",
            )

        retain_offsets = self._needs_echo_offsets(request)
        if retain_offsets or request.return_token_offsets:
            # Raw tokenizer spans are a render-endpoint field. Generation retains
            # only spans relative to the echoed prompt.
            request = request.model_copy(update={"return_token_offsets": False})
            request._retain_echo_offsets = retain_offsets
        return await self.online_renderer.render_completion(request)

    async def create_completion(
        self,
        request: CompletionRequest,
        raw_request: Request | None = None,
    ) -> AsyncGenerator[str, None] | CompletionResponse | ErrorResponse:
        """Completion API similar to OpenAI's API.

        See https://platform.openai.com/docs/api-reference/completions/create
        for the API specification. This API mimics the OpenAI Completion API.

        NOTE: suffix is only supported by models that implement FIM rendering.
        """
        return await self._with_kv_transfer_rejection_cleanup(
            self._create_completion(request, raw_request), request, raw_request
        )

    async def _create_completion(
        self,
        request: CompletionRequest,
        raw_request: Request | None = None,
    ) -> AsyncGenerator[str, None] | CompletionResponse | ErrorResponse:
        if request.stream and request.use_beam_search:
            return self.create_error_response(
                "Streaming is not currently supported with beam search"
            )

        result = await self.render_completion_request(request)
        if isinstance(result, ErrorResponse):
            return result

        engine_inputs = result

        request_id = f"cmpl-{self._base_request_id(raw_request, request.request_id)}"
        created_time = int(time.time())

        request_metadata = RequestResponseMetadata(request_id=request_id)
        if raw_request:
            raw_request.state.request_metadata = request_metadata

        lora_request = self._maybe_get_adapters(request)

        # Extract data_parallel_rank from header (router can inject it)
        data_parallel_rank = self._get_data_parallel_rank(raw_request)

        # Schedule the request and get the result generator.
        max_model_len = self.model_config.max_model_len
        generators: list[AsyncGenerator[RequestOutput, None]] = []
        for i, engine_input in enumerate(engine_inputs):
            max_tokens = get_max_tokens(
                max_model_len,
                request.max_tokens,
                self._extract_prompt_len(engine_input),
                self.default_sampling_params,
                self.override_max_tokens,
                truncate_prompt_tokens=request.truncate_prompt_tokens,
            )

            sampling_params: SamplingParams | BeamSearchParams
            if request.use_beam_search:
                sampling_params = request.to_beam_search_params(
                    max_tokens, self.default_sampling_params
                )
            else:
                sampling_params = request.to_sampling_params(
                    max_tokens,
                    self.default_sampling_params,
                )
                if len(engine_inputs) > 1:
                    self._set_prompt_transfer_id(sampling_params, i)

            request_id_item = f"{request_id}-{i}"

            self._log_inputs(
                request_id_item,
                engine_input,
                params=sampling_params,
                lora_request=lora_request,
            )

            trace_headers = (
                None
                if raw_request is None
                else await self._get_trace_headers(raw_request.headers)
            )
            session_id = self._get_session_id(request, raw_request)

            if isinstance(sampling_params, BeamSearchParams):
                generator = self.beam_search(
                    prompt=engine_input,
                    request_id=request_id,
                    params=sampling_params,
                    lora_request=lora_request,
                    trace_headers=trace_headers,
                    session_id=session_id,
                    priority=self._get_priority(request, raw_request),
                    data_parallel_rank=data_parallel_rank,
                )
            else:
                generator = self.engine_client.generate(
                    engine_input,
                    sampling_params,
                    request_id_item,
                    lora_request=lora_request,
                    trace_headers=trace_headers,
                    priority=self._get_priority(request, raw_request),
                    data_parallel_rank=data_parallel_rank,
                    session_id=session_id,
                )

            generators.append(generator)

        result_generator = merge_async_iterators(*generators)

        model_name = self.models.model_name(lora_request)
        num_prompts = len(engine_inputs)

        # Streaming response
        tokenizer = self.renderer.tokenizer

        if request.stream:
            return self.completion_stream_generator(
                request,
                engine_inputs,
                result_generator,
                request_id,
                created_time,
                model_name,
                num_prompts=num_prompts,
                tokenizer=tokenizer,
                request_metadata=request_metadata,
            )

        # Non-streaming response
        final_res_batch: list[RequestOutput | None] = [None] * num_prompts
        try:
            async for i, res in result_generator:
                final_res_batch[i] = res

            prompt_text_offsets: list[_PromptOffsets] = []
            for i, final_res in enumerate(final_res_batch):
                assert final_res is not None

                # The output should contain the input text
                # We did not pass it into vLLM engine to avoid being redundant
                # with the inputs token IDs
                if final_res.prompt is None:
                    final_res.prompt = self._extract_prompt_text(engine_inputs[i])
                if final_res.prompt_logprobs is not None:
                    await clamp_prompt_logprobs_async(final_res.prompt_logprobs)

                echo_offsets = None
                if (
                    self._needs_echo_offsets(request)
                    and tokenizer is not None
                    and final_res.prompt is not None
                ):
                    assert final_res.prompt_token_ids is not None
                    source = (
                        (request.prompt[i] if i < len(request.prompt) else None)
                        if isinstance(request.prompt, list)
                        else request.prompt
                    )
                    echo_offsets = await _get_prompt_text_offsets_async(
                        self.renderer,
                        final_res.prompt_token_ids,
                        final_res.prompt,
                        prompt_logprobs=final_res.prompt_logprobs,
                        prompt_input=engine_inputs[i],
                        source_text=source if isinstance(source, str) else None,
                    )
                prompt_text_offsets.append(echo_offsets)

            final_res_batch_checked = cast(list[RequestOutput], final_res_batch)

            response = self.request_output_to_completion_response(
                final_res_batch_checked,
                request,
                request_id,
                created_time,
                model_name,
                tokenizer,
                request_metadata,
                prompt_text_offsets=prompt_text_offsets,
                prompt_echo_masks=(
                    [
                        p.get("prompt_echo_mask") if p["type"] == "token" else None
                        for p in engine_inputs
                    ]
                    if request.echo and request.logprobs is not None
                    else None
                ),
                should_clamp_prompt_logprobs=False,
            )

            if self.enable_log_outputs and self.request_logger:
                for final_res in final_res_batch_checked:
                    for output in final_res.outputs:
                        self.request_logger.log_outputs(
                            request_id=request_id,
                            outputs=output.text,
                            output_token_ids=output.token_ids,
                            finish_reason=output.finish_reason,
                            is_streaming=False,
                            delta=False,
                        )
        except asyncio.CancelledError:
            return self.create_error_response("Client disconnected")

        return response

    @staticmethod
    def _set_prompt_transfer_id(sampling_params: SamplingParams, index: int) -> None:
        """Give each prompt of a batch its own transfer_id for P/D pairing."""
        extra_args = sampling_params.extra_args or {}
        kv_params = extra_args.get("kv_transfer_params")
        if not kv_params or not kv_params.get("transfer_id"):
            return
        sampling_params.extra_args = {
            **extra_args,
            "kv_transfer_params": {
                **kv_params,
                "transfer_id": f"{kv_params['transfer_id']}-{index}",
            },
        }

    async def completion_stream_generator(
        self,
        request: CompletionRequest,
        engine_inputs: list[EngineInput],
        result_generator: AsyncIterator[tuple[int, RequestOutput]],
        request_id: str,
        created_time: int,
        model_name: str,
        num_prompts: int,
        tokenizer: TokenizerLike | None,
        request_metadata: RequestResponseMetadata,
    ) -> AsyncGenerator[str, None]:
        num_choices = 1 if request.n is None else request.n
        # Echo-only requests still sample one token internally; the response
        # drops it, so usage and token_ids must drop it too.
        echo_only = bool(request.echo and request.max_tokens == 0)
        next_text_offsets = [0] * num_choices * num_prompts
        previous_num_tokens = [0] * num_choices * num_prompts
        previous_texts = [""] * num_choices * num_prompts
        has_echoed = [False] * num_choices * num_prompts
        num_prompt_tokens = [0] * num_prompts
        num_cached_tokens = None
        first_iteration = True

        stream_options = request.stream_options
        include_usage, include_continuous_usage = should_include_usage(
            stream_options, self.enable_force_include_usage
        )

        prompt_text_offsets: dict[int, _PromptOffsets] = {}
        last_res: RequestOutput | None = None
        first_content_token_ts: float | None = None
        try:
            # Requests that can only emit plain delta chunks render them from a
            # per-stream template; everything else uses the model path below.
            delta_template = None
            if (
                not request.echo
                and request.logprobs is None
                and not request.return_token_ids
                and not request.return_weight_versions
                and not include_continuous_usage
            ):
                delta_template = _delta_frame_template(
                    request_id, created_time, model_name
                )

            async for prompt_idx, res in result_generator:
                last_res = res
                prompt_token_ids = res.prompt_token_ids
                prompt_logprobs = res.prompt_logprobs

                if first_iteration:
                    num_cached_tokens = res.num_cached_tokens
                    first_iteration = False

                # Prompt details are excluded from later streamed outputs
                if prompt_token_ids is not None:
                    num_prompt_tokens[prompt_idx] = len(prompt_token_ids)

                delta_token_ids: GenericSequence[int]
                out_logprobs: GenericSequence[dict[int, Logprob] | None] | None

                for output in res.outputs:
                    i = output.index + prompt_idx * num_choices
                    finish_reason = output.finish_reason
                    self._raise_if_error(finish_reason, request_id)

                    if (
                        self.enable_per_request_metrics
                        and num_prompts == 1
                        and num_choices == 1
                        and first_content_token_ts is None
                        and request.max_tokens != 0
                        and output.text
                        and res.metrics is not None
                        and res.metrics.last_token_ts > 0
                    ):
                        first_content_token_ts = res.metrics.last_token_ts

                    # Useful when request.return_token_ids is True
                    # Returning prompt token IDs shares the same logic
                    # with the echo implementation.
                    prompt_token_ids_to_return: list[int] | None = None

                    assert request.max_tokens is not None
                    echo_offsets = None
                    echo_boundary = None
                    if request.echo and not has_echoed[i]:
                        assert prompt_token_ids is not None
                        echo_token_ids = prompt_token_ids
                        echo_logprobs = None
                        if request.return_token_ids:
                            # The prompt goes back as `prompt_token_ids`, not
                            # `text`, so the logprobs cover the generated
                            # tokens only.
                            echo_token_ids = []
                            echo_logprobs = []
                        elif request.logprobs is not None:
                            engine_input = engine_inputs[prompt_idx]
                            echo_mask = (
                                engine_input.get("prompt_echo_mask")
                                if engine_input["type"] == "token"
                                else None
                            )
                            echo_token_ids, echo_logprobs = _get_echoed_prompt_logprobs(
                                prompt_token_ids, prompt_logprobs, echo_mask
                            )
                        prompt_text = "" if request.return_token_ids else res.prompt
                        if prompt_text is None:
                            prompt_text = self._extract_prompt_text(
                                engine_inputs[prompt_idx]
                            )
                        if request.max_tokens == 0:
                            # only return the prompt
                            delta_text = prompt_text
                            delta_token_ids = echo_token_ids
                            out_logprobs = echo_logprobs
                        else:
                            # echo the prompt and first token
                            delta_text = prompt_text + output.text
                            delta_token_ids = [
                                *echo_token_ids,
                                *output.token_ids,
                            ]
                            out_logprobs = (
                                [
                                    *(echo_logprobs or []),
                                    *(output.logprobs or []),
                                ]
                                if request.logprobs is not None
                                else None
                            )
                        if self._needs_echo_offsets(request):
                            echo_boundary = len(echo_token_ids), len(prompt_text)
                            if (
                                prompt_idx not in prompt_text_offsets
                                and tokenizer is not None
                            ):
                                source = (
                                    (
                                        request.prompt[prompt_idx]
                                        if prompt_idx < len(request.prompt)
                                        else None
                                    )
                                    if isinstance(request.prompt, list)
                                    else request.prompt
                                )
                                prompt_text_offsets[
                                    prompt_idx
                                ] = await _get_prompt_text_offsets_async(
                                    self.renderer,
                                    as_list(prompt_token_ids),
                                    prompt_text,
                                    prompt_logprobs=prompt_logprobs,
                                    prompt_input=engine_inputs[prompt_idx],
                                    source_text=(
                                        source if isinstance(source, str) else None
                                    ),
                                )
                            echo_offsets = prompt_text_offsets.get(prompt_idx)
                        prompt_token_ids_to_return = prompt_token_ids
                        has_echoed[i] = True
                    else:
                        # return just the delta
                        delta_text = output.text
                        delta_token_ids = output.token_ids
                        out_logprobs = output.logprobs

                        # has_echoed[i] is reused here to indicate whether
                        # we have already returned the prompt token IDs.
                        if not has_echoed[i] and request.return_token_ids:
                            prompt_token_ids_to_return = prompt_token_ids
                            has_echoed[i] = True

                        if (
                            not delta_text
                            and not delta_token_ids
                            and not previous_num_tokens[i]
                            and finish_reason is None
                        ):
                            # Chunked prefill case, don't return empty chunks
                            continue

                    if request.logprobs is not None:
                        assert out_logprobs is not None, "Did not output logprobs"
                        logprobs = self._create_completion_logprobs(
                            token_ids=delta_token_ids,
                            top_logprobs=out_logprobs,
                            num_output_top_logprobs=request.logprobs,
                            tokenizer=tokenizer,
                            logprob_token_ids=request.logprob_token_ids,
                            initial_text_offset=next_text_offsets[i],
                            return_as_token_id=request.return_tokens_as_token_ids,
                            prompt_text_offsets=echo_offsets,
                            prompt_text_boundary=echo_boundary,
                        )
                        # Advance by the tokens just reported, not by delta_text:
                        # text held back for stop strings lags the tokens.
                        if logprobs.tokens:
                            next_text_offsets[i] = logprobs.text_offset[-1] + len(
                                logprobs.tokens[-1]
                            )
                            if (
                                echo_boundary is not None
                                and len(delta_token_ids) == echo_boundary[0]
                            ):
                                next_text_offsets[i] = echo_boundary[1]
                    else:
                        logprobs = None

                    if not echo_only:
                        previous_num_tokens[i] += len(output.token_ids)
                    stop_reason = output.stop_reason

                    if self.enable_log_outputs and self.request_logger:
                        delta_content = output.text
                        previous_texts[i] += delta_content
                        if delta_content and self.enable_log_deltas:
                            self.request_logger.log_outputs(
                                request_id=request_id,
                                outputs=delta_content,
                                output_token_ids=as_list(output.token_ids),
                                finish_reason=finish_reason,
                                is_streaming=True,
                                delta=True,
                            )

                    if delta_template is not None and finish_reason is None:
                        prefix, infix, suffix = delta_template
                        yield (
                            f"{prefix}{i}{infix}"
                            f"{_encode_delta_text(delta_text)}"
                            f"{suffix}"
                        )
                        continue

                    chunk = CompletionStreamResponse(
                        id=request_id,
                        object="text_completion",
                        created=created_time,
                        model=model_name,
                        choices=[
                            CompletionResponseStreamChoice(
                                index=i,
                                text=delta_text,
                                logprobs=logprobs,
                                finish_reason=finish_reason,
                                stop_reason=stop_reason,
                                prompt_token_ids=prompt_token_ids_to_return,
                                token_ids=(
                                    ([] if echo_only else as_list(output.token_ids))
                                    if request.return_token_ids
                                    else None
                                ),
                                weight_versions=(
                                    output.weight_versions
                                    if request.return_weight_versions
                                    else None
                                ),
                            )
                        ],
                        kv_transfer_params=(
                            res.kv_transfer_params
                            if finish_reason is not None
                            else None
                        ),
                    )
                    # Stamp on terminal chunk only when no trailing usage chunk
                    # will follow (that one is the true final message).
                    if (
                        not include_usage
                        and self.system_fingerprint is not None
                        and finish_reason is not None
                    ):
                        chunk.system_fingerprint = self.system_fingerprint
                    if include_continuous_usage:
                        prompt_tokens = num_prompt_tokens[prompt_idx]
                        completion_tokens = previous_num_tokens[i]
                        chunk.usage = UsageInfo(
                            prompt_tokens=prompt_tokens,
                            completion_tokens=completion_tokens,
                            total_tokens=prompt_tokens + completion_tokens,
                        )

                    response_json = chunk.model_dump_json(exclude_unset=True)
                    yield f"data: {response_json}\n\n"

            if self.enable_log_outputs and self.request_logger:
                for full_text in previous_texts:
                    self.request_logger.log_outputs(
                        request_id=request_id,
                        outputs=full_text,
                        output_token_ids=None,
                        finish_reason="streaming_complete",
                        is_streaming=True,
                        delta=False,
                    )

            total_prompt_tokens = sum(num_prompt_tokens)
            total_completion_tokens = sum(previous_num_tokens)
            final_usage_info = UsageInfo(
                prompt_tokens=total_prompt_tokens,
                completion_tokens=total_completion_tokens,
                total_tokens=total_prompt_tokens + total_completion_tokens,
            )

            if self.enable_prompt_tokens_details and num_cached_tokens is not None:
                final_usage_info.prompt_tokens_details = PromptTokenUsageInfo(
                    cached_tokens=num_cached_tokens
                )

            if include_usage:
                # In streaming, metrics ride on this final usage chunk, which is
                # only emitted when usage reporting is enabled (i.e.
                # ``stream_options.include_usage=true`` or
                # ``--enable-force-include-usage``).
                stream_per_request_metrics: PerRequestMetrics | None = None
                # See note in request_output_to_completion_response: suppress when
                # not attributable to one stream (multi-prompt or n>1).
                if num_prompts == 1 and (request.n or 1) == 1:
                    if self.enable_per_request_metrics:
                        last_metrics = (
                            last_res.metrics if last_res is not None else None
                        )
                        stream_per_request_metrics = build_per_request_timing_metrics(
                            last_metrics,
                            total_completion_tokens,
                            first_content_token_ts=first_content_token_ts,
                        )
                    spec_stats = build_spec_decoding_metrics(last_res)
                    if spec_stats is not None:
                        if stream_per_request_metrics is None:
                            stream_per_request_metrics = PerRequestMetrics()
                        stream_per_request_metrics.speculative_decoding = spec_stats

                final_usage_chunk = CompletionStreamResponse(
                    id=request_id,
                    created=created_time,
                    model=model_name,
                    choices=[],
                    usage=final_usage_info,
                    system_fingerprint=self.system_fingerprint,
                    metrics=stream_per_request_metrics,
                )
                final_usage_data = final_usage_chunk.model_dump_json(
                    exclude_unset=False, exclude_none=True
                )
                yield f"data: {final_usage_data}\n\n"

            # report to FastAPI middleware aggregate usage across all choices
            request_metadata.final_usage_info = final_usage_info

        except GenerationError as e:
            yield f"data: {self._convert_generation_error_to_streaming_response(e)}\n\n"
        except Exception as e:
            logger.exception("Error in completion stream generator.")
            data = self.create_streaming_error_response(e)
            yield f"data: {data}\n\n"
        yield "data: [DONE]\n\n"

    def request_output_to_completion_response(
        self,
        final_res_batch: list[RequestOutput],
        request: CompletionRequest,
        request_id: str,
        created_time: int,
        model_name: str,
        tokenizer: TokenizerLike | None,
        request_metadata: RequestResponseMetadata,
        *,
        prompt_echo_masks: list[list[bool] | None] | None = None,
        prompt_text_offsets: list[_PromptOffsets] | None = None,
        should_clamp_prompt_logprobs: bool = True,
    ) -> CompletionResponse:
        choices: list[CompletionResponseChoice] = []
        # Echo-only requests still sample one token internally; it is not part
        # of the response, so it must not be reported either.
        echo_only = bool(request.echo and request.max_tokens == 0)
        num_prompt_tokens = 0
        num_generated_tokens = 0
        kv_transfer_params = None
        ec_transfer_params = None
        last_final_res = None
        for prompt_idx, final_res in enumerate(final_res_batch):
            last_final_res = final_res
            prompt_token_ids = final_res.prompt_token_ids
            assert prompt_token_ids is not None
            prompt_logprobs = (
                clamp_prompt_logprobs(final_res.prompt_logprobs)
                if should_clamp_prompt_logprobs
                else final_res.prompt_logprobs
            )
            validated_prompt_logprobs: list[dict[int, Logprob] | None] | None = (
                prompt_logprobs if isinstance(prompt_logprobs, list) else None
            )
            prompt_text = final_res.prompt
            echo_offsets = (
                prompt_text_offsets[prompt_idx] if prompt_text_offsets else None
            )

            token_ids: GenericSequence[int]
            out_logprobs: GenericSequence[dict[int, Logprob] | None] | None

            for output_idx, output in enumerate(final_res.outputs):
                self._raise_if_error(output.finish_reason, request_id)

                assert request.max_tokens is not None
                if request.echo:
                    echo_token_ids = prompt_token_ids
                    echo_logprobs = None
                    if request.return_token_ids:
                        # The prompt goes back as `prompt_token_ids`, not
                        # `text`, so the logprobs cover the generated tokens
                        # only.
                        echo_token_ids = []
                        echo_logprobs = []
                    elif request.logprobs is not None:
                        echo_mask = (
                            prompt_echo_masks[prompt_idx]
                            if prompt_echo_masks is not None
                            else None
                        )
                        echo_token_ids, echo_logprobs = _get_echoed_prompt_logprobs(
                            prompt_token_ids, prompt_logprobs, echo_mask
                        )
                    if request.return_token_ids:
                        prompt_text = ""
                    assert prompt_text is not None
                    if request.max_tokens == 0:
                        token_ids = echo_token_ids
                        out_logprobs = echo_logprobs
                        output_text = prompt_text
                    else:
                        token_ids = [*echo_token_ids, *output.token_ids]

                        if request.logprobs is None:
                            out_logprobs = None
                        else:
                            assert output.logprobs is not None
                            out_logprobs = [
                                *(echo_logprobs or []),
                                *output.logprobs,
                            ]

                        output_text = prompt_text + output.text
                else:
                    token_ids = output.token_ids
                    out_logprobs = output.logprobs
                    output_text = output.text

                if request.logprobs is not None:
                    assert out_logprobs is not None, "Did not output logprobs"
                    logprobs = self._create_completion_logprobs(
                        token_ids=token_ids,
                        top_logprobs=out_logprobs,
                        tokenizer=tokenizer,
                        num_output_top_logprobs=request.logprobs,
                        logprob_token_ids=request.logprob_token_ids,
                        return_as_token_id=request.return_tokens_as_token_ids,
                        prompt_text_offsets=echo_offsets,
                        prompt_text_boundary=(
                            (len(echo_token_ids), len(prompt_text))
                            if request.echo
                            and not request.return_token_ids
                            and prompt_text is not None
                            else None
                        ),
                    )
                else:
                    logprobs = None

                routed_experts_b64 = (
                    numpy2base64(output.routed_experts)
                    if output.routed_experts is not None
                    else None
                )

                choice_data = CompletionResponseChoice(
                    index=len(choices),
                    text=output_text,
                    logprobs=logprobs,
                    finish_reason=output.finish_reason,
                    stop_reason=output.stop_reason,
                    prompt_logprobs=(
                        None
                        if validated_prompt_logprobs is not None or output_idx > 0
                        else prompt_logprobs
                    ),
                    prompt_token_ids=(
                        prompt_token_ids if request.return_token_ids else None
                    ),
                    token_ids=(
                        ([] if echo_only else as_list(output.token_ids))
                        if request.return_token_ids
                        else None
                    ),
                    routed_experts=routed_experts_b64,
                    weight_versions=(
                        output.weight_versions
                        if request.return_weight_versions
                        else None
                    ),
                )
                if validated_prompt_logprobs is not None:
                    choice_data.prompt_logprobs = validated_prompt_logprobs
                elif output_idx == 0:
                    validated_prompt_logprobs = choice_data.prompt_logprobs
                choices.append(choice_data)

                if not echo_only:
                    num_generated_tokens += len(output.token_ids)

            num_prompt_tokens += len(prompt_token_ids)

        usage = UsageInfo(
            prompt_tokens=num_prompt_tokens,
            completion_tokens=num_generated_tokens,
            total_tokens=num_prompt_tokens + num_generated_tokens,
        )

        if (
            self.enable_prompt_tokens_details
            and last_final_res
            and last_final_res.num_cached_tokens is not None
        ):
            usage.prompt_tokens_details = PromptTokenUsageInfo(
                cached_tokens=last_final_res.num_cached_tokens
            )

        request_metadata.final_usage_info = usage

        per_request_metrics: PerRequestMetrics | None = None
        # Per-request metrics (timing + spec-decode acceptance) describe a single
        # generation stream, so suppress them when they cannot be attributed to
        # one: multiple prompts (timestamps span prompts) or n>1 (stats belong to
        # one of the n sequences).
        if len(final_res_batch) == 1 and (request.n or 1) == 1:
            if self.enable_per_request_metrics:
                last_metrics = (
                    last_final_res.metrics if last_final_res is not None else None
                )
                per_request_metrics = build_per_request_timing_metrics(
                    last_metrics, num_generated_tokens
                )
            spec_stats = build_spec_decoding_metrics(last_final_res)
            if spec_stats is not None:
                if per_request_metrics is None:
                    per_request_metrics = PerRequestMetrics()
                per_request_metrics.speculative_decoding = spec_stats

        if final_res_batch:
            kv_transfer_params = final_res_batch[0].kv_transfer_params
            ec_transfer_params = final_res_batch[0].ec_transfer_params

        return CompletionResponse(
            id=request_id,
            created=created_time,
            model=model_name,
            choices=choices,
            usage=usage,
            system_fingerprint=self.system_fingerprint,
            kv_transfer_params=kv_transfer_params,
            ec_transfer_params=ec_transfer_params,
            metrics=per_request_metrics,
        )

    def _create_completion_logprobs(
        self,
        token_ids: GenericSequence[int],
        top_logprobs: GenericSequence[dict[int, Logprob] | None],
        num_output_top_logprobs: int,
        tokenizer: TokenizerLike | None,
        logprob_token_ids: list[int] | None = None,
        initial_text_offset: int = 0,
        return_as_token_id: bool | None = None,
        prompt_text_offsets: _PromptOffsets = None,
        prompt_text_boundary: tuple[int, int] | None = None,
    ) -> CompletionLogProbs:
        """Create logprobs for OpenAI Completion API."""
        out_text_offset: list[int] = []
        out_token_logprobs: list[float | None] = []
        out_tokens: list[str] = []
        out_top_logprobs: list[dict[str, float] | None] = []

        last_token_len = 0

        should_return_as_token_id = (
            return_as_token_id
            if return_as_token_id is not None
            else self.return_tokens_as_token_ids
        )
        fallback = None
        if isinstance(prompt_text_offsets, _EchoFallback):
            fallback = prompt_text_offsets
            prompt_text_offsets = None
        for i, token_id in enumerate(token_ids):
            step_top_logprobs = top_logprobs[i]
            if step_top_logprobs is None:
                if should_return_as_token_id:
                    token = format_token_id_placeholder(token_id)
                else:
                    if tokenizer is None:
                        raise VLLMValidationError(
                            "Unable to get tokenizer because "
                            "`skip_tokenizer_init=True`",
                            parameter="skip_tokenizer_init",
                            value=True,
                        )

                    token = tokenizer.decode(token_id)

                out_tokens.append(token)
                out_token_logprobs.append(None)
                out_top_logprobs.append(None)
            else:
                step_token = step_top_logprobs[token_id]

                token = self._get_decoded_token(
                    step_token,
                    token_id,
                    tokenizer,
                    return_as_token_id=should_return_as_token_id,
                )
                token_logprob = max(step_token.logprob, -9999.0)

                out_tokens.append(token)
                out_token_logprobs.append(token_logprob)

                # makes sure to add the top num_output_top_logprobs + 1
                # logprobs, as defined in the openai API
                # (cf. https://github.com/openai/openai-openapi/blob/
                # 893ba52242dbd5387a97b96444ee1c742cfce9bd/openapi.yaml#L7153)
                step_out_top_logprobs: dict[str, float] = {}
                for top_token_id, top_lp in itertools.islice(
                    step_top_logprobs.items(),
                    completion_top_logprobs_limit(
                        num_output_top_logprobs, bool(logprob_token_ids)
                    ),
                ):
                    top_token = self._get_decoded_token(
                        top_lp,
                        top_token_id,
                        tokenizer,
                        return_as_token_id=should_return_as_token_id,
                    )
                    # Convert float("-inf") to the
                    # JSON-serializable float that OpenAI uses
                    top_logprob = max(top_lp.logprob, -9999.0)
                    # Byte fragments all decode to "", so keep the highest
                    # logprob per string. On a tie the earlier candidate
                    # stays, and the token at this position is always first.
                    if (
                        top_token not in step_out_top_logprobs
                        or top_logprob > step_out_top_logprobs[top_token]
                    ):
                        step_out_top_logprobs[top_token] = top_logprob
                out_top_logprobs.append(step_out_top_logprobs)

            if (
                prompt_text_boundary is not None
                and not should_return_as_token_id
                and i == prompt_text_boundary[0]
            ):
                out_text_offset.append(initial_text_offset + prompt_text_boundary[1])
            elif prompt_text_offsets is not None and i < len(prompt_text_offsets):
                out_text_offset.append(initial_text_offset + prompt_text_offsets[i])
            elif len(out_text_offset) == 0:
                out_text_offset.append(initial_text_offset)
            else:
                start = out_text_offset[-1] + last_token_len
                if (
                    prompt_text_boundary is not None
                    and not should_return_as_token_id
                    and i < prompt_text_boundary[0]
                ):
                    end = initial_text_offset + prompt_text_boundary[1]
                    start = (
                        end
                        if fallback and i > fallback.last_source
                        else min(start, end)
                    )
                out_text_offset.append(start)
            last_token_len = (
                0
                if fallback
                and i < len(fallback.special_tokens_mask)
                and fallback.special_tokens_mask[i]
                else len(token)
            )

        return CompletionLogProbs(
            text_offset=out_text_offset,
            token_logprobs=out_token_logprobs,
            tokens=out_tokens,
            top_logprobs=out_top_logprobs,
        )
