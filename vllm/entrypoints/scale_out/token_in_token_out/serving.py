# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project


import asyncio
import itertools
import math
import time
from collections.abc import AsyncGenerator, AsyncIterator, Callable
from collections.abc import Sequence as GenericSequence
from concurrent.futures import ThreadPoolExecutor
from dataclasses import replace
from functools import partial
from http import HTTPStatus
from typing import Any, cast

import msgspec
from fastapi import Request

from vllm.config.mm_tensor_refs import MMTensorRefsConfig
from vllm.engine.protocol import EngineClient
from vllm.entrypoints.generate.base.protocol import (
    DeltaMessage,
    PerRequestMetrics,
    RequestResponseMetadata,
)
from vllm.entrypoints.generate.base.serving import (
    GenerateBaseServing,
    build_spec_decoding_metrics,
    chat_top_logprobs_limit,
    clamp_prompt_logprobs,
    format_token_id_placeholder,
)
from vllm.entrypoints.openai.chat_completion.protocol import (
    ChatCompletionLogProb,
    ChatCompletionLogProbs,
    ChatCompletionLogProbsContent,
    ChatCompletionRequest,
)
from vllm.entrypoints.openai.chat_completion.stream_processor import (
    ChatStreamProcessor,
)
from vllm.entrypoints.openai.models.serving import OpenAIServingModels
from vllm.entrypoints.serve.engine.protocol import (
    CompletionTokenUsageInfo,
    ErrorResponse,
    PromptTokenUsageInfo,
    UsageInfo,
)
from vllm.entrypoints.serve.utils.api_utils import get_max_tokens, should_include_usage
from vllm.entrypoints.serve.utils.request_logger import RequestLogger
from vllm.exceptions import (
    GenerationError,
    PromptUpdateMismatchError,
    VLLMClientError,
    VLLMValidationError,
)
from vllm.inputs import EngineInput, MultiModalInput, TokensPrompt, mm_input
from vllm.logger import init_logger
from vllm.logprobs import FlatLogprobs, Logprob
from vllm.multimodal.azure_transport import AzureBlobMMReader
from vllm.multimodal.cache.shm import ShmObjectStoreSenderCache
from vllm.multimodal.inputs import (
    MultiModalKwargsItem,
    MultiModalKwargsItems,
)
from vllm.multimodal.media.connector import merge_media_io_kwargs
from vllm.multimodal.s3_transport import S3MMReader
from vllm.multimodal.tensor_transport import (
    MMTensorMemoryBudget,
    MMTensorReader,
    MMTensorReservation,
    MMTensorTransportError,
    MultiStoreMMReader,
    ReleasingStream,
    run_in_read_slot,
    validate_mm_tensor_request_size,
)
from vllm.outputs import RequestOutput
from vllm.renderers.chat_utils import AsyncMultiModalItemTracker
from vllm.renderers.online_derenderer import OnlineDerenderer
from vllm.renderers.online_renderer import OnlineRenderer
from vllm.sampling_params import (
    STOP_STRINGS_REQUIRE_TOKENIZER_ERROR,
    RequestOutputKind,
    SamplingParams,
)
from vllm.tokenizers import TokenizerLike
from vllm.utils.collection_utils import as_list
from vllm.utils.serial_utils import numpy2base64

from .logprobs_render import render_json_with_fragments, render_tokens_logprobs
from .mm_features import (
    extract_mm_features,
    mm_hashes_from_engine_input,
    mm_kwargs_from_features,
    placeholder_ranges_from_engine_input,
    rebuild_mm_placeholders,
)
from .protocol import (
    GenerateDerenderChoice,
    GenerateDerenderResponse,
    GenerateDerenderStreamChoice,
    GenerateDerenderStreamResponse,
    GenerateLogProb,
    GenerateLogProbs,
    GenerateLogProbsContent,
    GenerateRequest,
    GenerateResponse,
    GenerateStreamChoiceBase,
    GenerateStreamResponseBase,
    GenerateTextChoice,
    GenerateTextResponse,
    GenerateTextStreamChoice,
    GenerateTextStreamResponse,
    GenerateTokensChoice,
    GenerateTokensResponse,
    GenerateTokensStreamChoice,
    GenerateTokensStreamResponse,
    MMTensorReference,
    OutputMode,
    RenderedGenerateResponse,
)

logger = init_logger(__name__)

_FRAGMENT_PART_TYPES = {
    "image": ("image_url",),
    "audio": ("audio_url", "input_audio"),
    "video": ("video_url",),
}


def _contains_list(value: object) -> bool:
    return isinstance(value, list) or (
        isinstance(value, dict) and any(_contains_list(v) for v in value.values())
    )


_STREAM_RESPONSE_CLS: dict[OutputMode, Callable[..., GenerateStreamResponseBase]] = {
    "tokens": GenerateTokensStreamResponse,
    "text": GenerateTextStreamResponse,
    "derender": GenerateDerenderStreamResponse,
}

_background_tasks: set[asyncio.Task[None]] = set()


class _MMTensorRefs:
    """Server-wide state for `features.kwargs_refs`, created at startup."""

    def __init__(self, config: MMTensorRefsConfig) -> None:
        self.config = config
        readers: dict[str, MMTensorReader] = {}
        if config.s3_allowed_uri_prefix:
            readers["s3"] = S3MMReader(config)
        if config.azure_allowed_uri_prefix:
            readers["az"] = AzureBlobMMReader(config)
        self.reader: MMTensorReader = MultiStoreMMReader(readers)
        self.read_slots = asyncio.Semaphore(config.max_concurrent_reads)
        # Own threads, so slow reads don't hold the loop's default executor.
        self.read_executor = ThreadPoolExecutor(
            max_workers=config.max_concurrent_reads,
            thread_name_prefix="vllm-mm-tensor-read",
        )
        self.memory = MMTensorMemoryBudget(config.max_reserved_bytes)


async def _close_result_generator(
    result_generator: AsyncGenerator[RequestOutput, None], request_id: str
) -> None:
    """Close `generate()` so it aborts this request by its internal ID."""
    try:
        await result_generator.aclose()
    except Exception:
        logger.exception("Failed to abort request %s.", request_id)


def _clamp_logprob(logprob: float) -> float:
    """The OpenAI shapes' floor for a logprob: `-inf` and NaN become `-9999.0`.

    `max(nan, -9999.0)` is NaN in Python, so NaN needs its own check; NaN
    would otherwise fail `JSONResponse` or reach the client as `null`.
    """
    return -9999.0 if math.isnan(logprob) else max(logprob, -9999.0)


def _logprob_token(
    token_id: int, logprob: Logprob | None, tokenizer: TokenizerLike | None
) -> tuple[str, list[int] | None]:
    """Token string and UTF-8 bytes for one logprob entry.

    Without a tokenizer the token is a `token_id:N` placeholder with no bytes.
    """
    if tokenizer is None:
        return format_token_id_placeholder(token_id), None
    token = (
        tokenizer.decode([token_id])
        if logprob is None
        else GenerateBaseServing._get_decoded_token(logprob, token_id, tokenizer)
    )
    return token, list(token.encode("utf-8", errors="replace"))


def _top_logprob(
    token_id: int, logprob: Logprob, tokenizer: TokenizerLike | None
) -> ChatCompletionLogProb:
    token, token_bytes = _logprob_token(token_id, logprob, tokenizer)
    return ChatCompletionLogProb(
        token=token, logprob=_clamp_logprob(logprob.logprob), bytes=token_bytes
    )


class ServingTokens(GenerateBaseServing):
    """Provides Tokens IN <> Tokens OUT functionality to vLLM API."""

    def __init__(
        self,
        engine_client: EngineClient,
        models: OpenAIServingModels,
        online_renderer: OnlineRenderer,
        *,
        online_derenderer: OnlineDerenderer,
        request_logger: RequestLogger | None,
        force_no_detokenize: bool = False,
        return_tokens_as_token_ids: bool = False,
        enable_prompt_tokens_details: bool = False,
        enable_log_outputs: bool = False,
        enable_force_include_usage: bool = False,
        mm_tensor_refs_config: MMTensorRefsConfig | None = None,
    ):
        super().__init__(
            engine_client=engine_client,
            models=models,
            request_logger=request_logger,
            return_tokens_as_token_ids=return_tokens_as_token_ids,
        )
        self.online_renderer = online_renderer
        self.online_derenderer = online_derenderer
        self.render_lock = asyncio.Lock()
        self.enable_prompt_tokens_details = enable_prompt_tokens_details
        self.enable_log_outputs = enable_log_outputs
        self.enable_force_include_usage = enable_force_include_usage
        self.force_no_detokenize = force_no_detokenize
        self.has_tokenizer = (
            not force_no_detokenize and self.renderer.tokenizer is not None
        )
        if force_no_detokenize:
            logger.info(
                "Tokens-only mode is enabled, skipping detokenization "
                "step for incoming requests."
            )

        self._mm_tensor_refs = (
            None
            if mm_tensor_refs_config is None
            else _MMTensorRefs(mm_tensor_refs_config)
        )

        # Mirrors ``OpenAIServingChat`` so we can apply server-side
        # ``max_tokens`` defaulting when the client omits it. Without this,
        # ``SamplingParams.max_tokens`` falls back to its dataclass default
        # of 16 and silently truncates every generation.
        self.default_sampling_params = self.model_config.get_diff_sampling_param()
        mc = self.model_config
        self.override_max_tokens = (
            self.default_sampling_params.get("max_tokens")
            if mc.generation_config not in ("auto", "vllm")
            else getattr(mc, "override_generation_config", {}).get("max_new_tokens")
        )

    def _load_external_mm_item(
        self,
        modality: str,
        reference: MMTensorReference,
    ) -> MultiModalKwargsItem:
        assert self._mm_tensor_refs is not None
        tensors = self._mm_tensor_refs.reader.read(reference)
        processor = self.online_renderer.renderer.get_mm_processor()
        try:
            kwargs = processor.build_mm_kwargs_from_processed_tensors(tensors)
        except Exception as e:
            raise MMTensorTransportError(
                f"Multimodal tensor object {reference.uri!r} is not compatible "
                "with the served model"
            ) from e

        items = kwargs.get(modality, [])
        if set(kwargs) != {modality} or len(items) != 1:
            counts = {m: len(v) for m, v in kwargs.items()}
            raise MMTensorTransportError(
                f"Multimodal tensor object {reference.uri!r} must hold exactly "
                f"one {modality} item; got {counts}"
            )
        return items[0]

    def _validate_mm_cache_handles(
        self,
        mm_kwargs: dict[str, list[MultiModalKwargsItem | None]],
        mm_hashes: dict[str, list[str]],
    ) -> None:
        cache = self.online_renderer.renderer.mm_processor_cache
        if cache is None:
            return

        for modality, items in mm_kwargs.items():
            for mm_hash, item in zip(mm_hashes[modality], items, strict=True):
                if item is not None:
                    cache.validate_input_item(item, mm_hash)

    async def serve_tokens(
        self,
        request: GenerateRequest,
        raw_request: Request | None = None,
    ) -> (
        GenerateResponse | RenderedGenerateResponse | ErrorResponse | AsyncIterator[str]
    ):
        # The request keeps its referenced tensors until it finishes, so its
        # memory reservation lasts as long, through the end of a stream.
        reservations: list[MMTensorReservation] = []
        try:
            response = await self._serve_tokens(request, raw_request, reservations)
        except BaseException:
            for reservation in reservations:
                reservation.release()
            raise
        if reservations and isinstance(response, AsyncGenerator):
            return ReleasingStream(response, reservations)
        for reservation in reservations:
            reservation.release()
        return response

    async def _serve_tokens(
        self,
        request: GenerateRequest,
        raw_request: Request | None,
        mm_reservations: list[MMTensorReservation],
    ) -> (
        GenerateResponse
        | RenderedGenerateResponse
        | ErrorResponse
        | AsyncGenerator[str, None]
    ):
        error_check_ret = await self._check_model(request)
        if error_check_ret is not None:
            logger.error("Error with model %s", error_check_ret)
            return error_check_ret

        self._preflight()

        if request.return_prompt_features and (
            request.stream
            or not request.content_parts
            or request.features is not None
            or not self.model_config.is_multimodal_model
            or self.model_config.is_encoder_decoder
        ):
            return self.create_error_response(
                "return_prompt_features requires a non-streaming request with "
                "raw content_parts only and a decoder-only multimodal model."
            )

        if request.content_parts:
            try:
                self.renderer.validate_request_mm_kwargs(
                    mm_processor_kwargs=request.mm_processor_kwargs,
                    media_io_kwargs=request.media_io_kwargs,
                )
            except VLLMValidationError as exc:
                return self.create_error_response(exc)

        fragment = request.encode_media_fragment
        if fragment:
            if not request.return_prompt_features:
                return self.create_error_response(
                    "encode_media_fragment requires return_prompt_features."
                )
            parts = request.content_parts or []
            fragment_mm_config = self.model_config.get_multimodal_config()
            if (
                len(request.token_ids) != len(parts)
                or len(set(request.token_ids)) != 1
                or any(
                    part.get("type") not in _FRAGMENT_PART_TYPES[fragment]
                    for part in parts
                )
                # Per-item option lists would start at index zero on each E.
                or _contains_list(
                    fragment_mm_config.merge_mm_processor_kwargs(
                        request.mm_processor_kwargs or {}
                    )
                )
                or _contains_list(
                    merge_media_io_kwargs(
                        fragment_mm_config.media_io_kwargs, request.media_io_kwargs
                    )
                )
            ):
                return self.create_error_response(
                    "This request cannot be encoded as an independent media fragment.",
                    err_type="MediaFragmentUnsupported",
                    status_code=HTTPStatus.NOT_IMPLEMENTED,
                )

        lora_request = None
        lora_request = self._maybe_get_adapters(request, supports_default_mm_loras=True)

        model_name = self.models.model_name(lora_request)

        request_id = (
            f"generate-tokens-{self._base_request_id(raw_request, request.request_id)}"
        )

        request_metadata = RequestResponseMetadata(request_id=request_id)
        if raw_request:
            raw_request.state.request_metadata = request_metadata

        sampling_params = request.sampling_params
        max_num_seqs = self.engine_client.vllm_config.scheduler_config.max_num_seqs
        if sampling_params.n > max_num_seqs:
            return self.create_error_response(
                f"sampling_params.n must be at most the server's max_num_seqs "
                f"({max_num_seqs}), got {sampling_params.n}."
            )
        # The stream schema has no field for the scores.
        if request.stream and sampling_params.prompt_logprob_token_ids is not None:
            return self.create_error_response(
                "prompt_logprob_token_ids are not available when stream=true."
            )
        if sampling_params.stop and not self.has_tokenizer:
            # Without a tokenizer (or with detokenization forced off) stop
            # strings would silently never be applied.
            return self.create_error_response(STOP_STRINGS_REQUIRE_TOKENIZER_ERROR)
        if sampling_params.bad_words and not self.has_tokenizer:
            # bad_words are tokenized in the input processor, which skips
            # them without a tokenizer, so they would silently never apply.
            return self.create_error_response(
                "sampling_params.bad_words requires a tokenizer, but this "
                "server does not load one (--tokens-only or "
                "--skip-tokenizer-init). Send the request to a server that "
                "loads a tokenizer, or remove bad_words."
            )
        if request.output_mode != "tokens" and not self.has_tokenizer:
            # The no-op detokenizer returns "", so without this check the
            # request would succeed with empty text.
            return self.create_error_response(
                f"output_mode={request.output_mode!r} requires a tokenizer, but "
                "this server does not load one (--tokens-only or "
                "--skip-tokenizer-init). Send the request to a server that "
                "loads a tokenizer, or use output_mode='tokens'."
            )
        # Built before generating so an invalid parse_context fails fast.
        derender_request: ChatCompletionRequest | None = None
        processors: list[ChatStreamProcessor] | None = None
        if request.output_mode == "derender":
            # TODO(#57442, #60915): reject the sampled-only and top-k logprob
            # flags here once either lands.
            history_tool_call_cnt = 0
            if self.online_derenderer.parser is not None:
                if request.parse_context is None:
                    return self.create_error_response(
                        "output_mode='derender' requires parse_context on a "
                        "server with a tool or reasoning parser. Use the one "
                        "returned by /render."
                    )
                history_tool_call_cnt = request.parse_context.history_tool_call_cnt
                try:
                    derender_request = request.parse_context.to_chat_request()
                except (ValueError, VLLMValidationError) as e:
                    return self.create_error_response(e)
            if request.stream:
                # One parser per choice, built here so a bad parse_context
                # fails fast.
                try:
                    processors = [
                        self.online_derenderer.make_stream_processor(
                            derender_request, history_tool_call_cnt
                        )
                        for _ in range(sampling_params.n)
                    ]
                except (ValueError, VLLMValidationError) as e:
                    return self.create_error_response(e)
        try:
            msgspec.msgpack.encode(
                (
                    sampling_params,
                    request.kv_transfer_params,
                    request.ec_transfer_params,
                )
            )
        except (OverflowError, TypeError, ValueError) as e:
            return self.create_error_response(e)

        try:
            engine_input = await self.build_engine_input(request, mm_reservations)
        except PromptUpdateMismatchError:
            if not fragment:
                raise
            return self.create_error_response(
                "The model could not expand the media fragment markers.",
                err_type="MediaFragmentUnsupported",
                status_code=HTTPStatus.NOT_IMPLEMENTED,
            )

        if request.return_prompt_features:
            parser = self.renderer.get_mm_processor().info.data_parser
            try:
                prompt_features = extract_mm_features(
                    engine_input,
                    metadata_fields_for=parser.placeholder_metadata_fields,
                    mm_payload="metadata",
                    include_empty_metadata=True,
                )
            except ValueError as exc:
                return self.create_error_response(exc)
            if prompt_features is None or prompt_features.mm_metadata is None:
                return self.create_error_response(
                    "No multimodal features were produced from content_parts."
                )
            request._response_prompt_features = prompt_features

        # Offsets are relative to the decoder prompt, so they are not
        # meaningful for encoder-decoder models.
        return_mm_info = (
            request.return_token_ids and not self.model_config.is_encoder_decoder
        )
        request._response_mm_placeholders = (
            placeholder_ranges_from_engine_input(engine_input)
            if return_mm_info
            else None
        )
        request._response_mm_hashes = (
            mm_hashes_from_engine_input(engine_input) if return_mm_info else None
        )

        # Schedule the request and get the result generator.
        result_generator: AsyncGenerator[RequestOutput, None] | None = None

        # Pass disaggregated-serving parameters through to the engine.
        if request.kv_transfer_params is not None:
            extra = sampling_params.extra_args or {}
            extra["kv_transfer_params"] = request.kv_transfer_params
            sampling_params.extra_args = extra
        if request.ec_transfer_params is not None:
            extra = sampling_params.extra_args or {}
            extra["ec_transfer_params"] = request.ec_transfer_params
            sampling_params.extra_args = extra

        # Apply server-side ``max_tokens`` defaulting when the client did
        # not set it, matching the OpenAI-compat endpoints. ``SamplingParams``
        # defaults ``max_tokens`` to 16, which would otherwise silently cap
        # every generation that omits the field.
        if (
            not request.is_sampling_param_provided("max_tokens")
            or sampling_params.max_tokens is None
        ):
            sampling_params.max_tokens = get_max_tokens(
                max_model_len=self.model_config.max_model_len,
                max_tokens=None,
                input_length=self._extract_prompt_len(engine_input),
                default_sampling_params=self.default_sampling_params,
                override_max_tokens=self.override_max_tokens,
            )
            if sampling_params.min_tokens > sampling_params.max_tokens:
                return self.create_error_response(
                    f"min_tokens must be less than or equal to "
                    f"max_tokens={sampling_params.max_tokens}, got "
                    f"{sampling_params.min_tokens}.",
                    param="min_tokens",
                )

        if self.force_no_detokenize:
            sampling_params.detokenize = False
        sampling_params.output_kind = (
            RequestOutputKind.DELTA if request.stream else RequestOutputKind.FINAL_ONLY
        )
        if (
            not request.stream
            and request.output_mode == "tokens"
            and sampling_params.logprobs is not None
            and sampling_params.logprobs >= 0
            and sampling_params.prompt_logprobs is None
        ):
            # Keep sample logprobs as rows without decoded tokens, to render
            # them without a Python object per entry (see logprobs_render).
            sampling_params.flat_logprobs = True
            sampling_params._detokenize_logprobs = False

        self._log_inputs(
            request_id,
            engine_input,
            params=sampling_params,
            lora_request=lora_request,
        )

        trace_headers = (
            None
            if raw_request is None
            else await self._get_trace_headers(raw_request.headers)
        )

        # Extract data_parallel_rank from header (router can inject it)
        data_parallel_rank = self._get_data_parallel_rank(raw_request)
        session_id = self._get_session_id_from_headers(raw_request)

        result_generator = self.engine_client.generate(
            engine_input,
            sampling_params,
            request_id,
            lora_request=lora_request,
            trace_headers=trace_headers,
            priority=self._get_priority(request, raw_request),
            data_parallel_rank=data_parallel_rank,
            session_id=session_id,
            reasoning_ended=request.reasoning_ended,
            reasoning_parser_kwargs=(
                request.reasoning_parser_kwargs.model_dump()
                if request.reasoning_parser_kwargs is not None
                else None
            ),
        )

        assert result_generator is not None

        if request.stream:
            return self.serve_tokens_stream_generator(
                request,
                result_generator,
                request_id,
                model_name,
                request_metadata,
                processors=processors,
            )

        # Internal E -> proxy protocol. The public Generate stream is unchanged.
        if (
            request.return_prompt_features
            and raw_request is not None
            and raw_request.headers.get("X-vLLM-EC-Handoff") == "early"
            and self.engine_client.vllm_config.is_mm_encoder_only
            and lora_request is None
            and engine_input["type"] == "multimodal"
            and set(engine_input["mm_hashes"]) == {"image"}
        ):
            features = request._response_prompt_features
            assert features is not None
            if features.mm_metadata and all(features.mm_metadata.get("image", [])):
                return self._stream_ec_handoff(
                    result_generator,
                    request_id,
                    {
                        "prompt_token_ids": engine_input["prompt_token_ids"],
                        "features": features.model_dump(),
                        "media_fragment": bool(fragment),
                    },
                )

        return await self.serve_tokens_full_generator(
            request,
            result_generator,
            request_id,
            model_name,
            request_metadata,
            derender_request=derender_request,
        )

    async def _stream_ec_handoff(
        self,
        results: AsyncGenerator[RequestOutput, None],
        request_id: str,
        handoff: dict[str, Any],
    ) -> AsyncGenerator[str, None]:
        """Publish expanded placeholders before ViT finishes. Only acknowledge
        success after the encoder has actually published the embeddings.
        """
        try:
            yield "data: " + msgspec.json.encode(handoff).decode() + "\n\n"
            final = None
            async for output in results:
                final = output
            if final is None or not final.finished or not final.ec_transfer_params:
                yield "data: [ERROR]\n\n"
                return
            for choice in final.outputs:
                self._raise_if_error(choice.finish_reason, request_id)
            if any(
                isinstance(item, dict) and item.get("unavailable")
                for item in final.ec_transfer_params.values()
            ):
                yield "data: [ERROR]\n\n"
                return
            yield "data: [DONE]\n\n"
        finally:
            await _close_result_generator(results, request_id)

    async def build_engine_input(
        self,
        request: GenerateRequest,
        mm_reservations: list[MMTensorReservation] | None = None,
    ) -> EngineInput:
        engine_input: EngineInput
        features = request.features
        reservations = mm_reservations if mm_reservations is not None else []

        metadata_only = features.metadata_only_indices() if features else {}
        if metadata_only:
            config = self.engine_client.vllm_config
            mm_config = self.model_config.multimodal_config
            if request.ec_transfer_params:
                ec = config.ec_transfer_config
                is_consumer = ec is not None and ec.is_ec_consumer
                error = (
                    "Metadata-only features with EC parameters require an EC consumer."
                )
            else:
                kv = config.kv_transfer_config
                is_consumer = kv is not None and kv.is_kv_consumer
                error = (
                    "Metadata-only remote prefill requires a multimodal KV consumer."
                )
            if (
                not is_consumer
                or mm_config is None
                or not mm_config.allow_missing_mm_embeddings
            ):
                raise VLLMValidationError(error)

        if request.content_parts:
            # Items in features are already expanded; render every token
            # after the last of them, so new placeholders must lie there.
            feature_ranges = features.mm_placeholders.values() if features else ()
            start = max(
                (p.offset + p.length for rs in feature_ranges for p in rs), default=0
            )
            mm_config = self.model_config.multimodal_config
            media_io_kwargs = merge_media_io_kwargs(
                mm_config.media_io_kwargs if mm_config else None,
                request.media_io_kwargs,
            )
            tracker = AsyncMultiModalItemTracker(
                self.model_config, media_io_kwargs=media_io_kwargs
            )
            mm_parser = tracker.create_parser(
                mm_processor_kwargs=request.mm_processor_kwargs
            )
            for part in request.content_parts:
                ptype = part.get("type", "")
                url = part.get("url")
                uuid = part.get("uuid")
                if ptype == "image_url":
                    mm_parser.parse_image(url, uuid)
                elif ptype == "audio_url":
                    mm_parser.parse_audio(url, uuid)
                elif ptype == "input_audio":
                    audio = part.get("input_audio")
                    if not isinstance(audio, dict) or not all(
                        isinstance(audio.get(key), str) for key in ("data", "format")
                    ):
                        raise VLLMValidationError(
                            "input_audio requires data and format strings."
                        )
                    mm_parser.parse_input_audio(audio, uuid)
                elif ptype == "video_url":
                    mm_parser.parse_video(url, uuid)
                else:
                    raise VLLMValidationError("Unsupported content_parts type.")
            mm_data, mm_uuids = await tracker.resolve_items()
            prompt = TokensPrompt(prompt_token_ids=request.token_ids[start:])
            if request.cache_salt is not None:
                prompt["cache_salt"] = request.cache_salt
            if mm_data:
                prompt["multi_modal_data"] = mm_data
            if mm_uuids:
                prompt["multi_modal_uuids"] = mm_uuids
            if request.mm_processor_kwargs is not None:
                prompt["mm_processor_kwargs"] = request.mm_processor_kwargs
            if media_io_kwargs is not None:
                prompt["media_io_kwargs"] = media_io_kwargs
            try:
                (engine_input,) = await self.online_renderer.renderer.render_cmpl_async(
                    [prompt], skip_mm_cache=request.return_prompt_features
                )
            except PromptUpdateMismatchError as e:
                if not features:
                    raise
                raise VLLMValidationError(
                    f"{e}; content_parts placeholders must come after the last "
                    f"features range, which ends at offset {start}"
                ) from e
        if features:
            mm_placeholders = rebuild_mm_placeholders(features.mm_placeholders)

            # Deserialize full tensor data and optional metadata-only data.
            # `null` entries fall back to `kwargs_data` or the cache.
            references = [
                ref
                for refs in (features.kwargs_refs or {}).values()
                for ref in refs
                if ref is not None
            ]
            if references:
                tensor_refs = self._mm_tensor_refs
                if tensor_refs is None:
                    raise VLLMClientError(
                        "kwargs_refs are disabled on this server. Start it "
                        "with --mm-tensor-refs-config to enable them."
                    )
                # Reject bad references before queueing or downloading.
                for ref in references:
                    tensor_refs.reader.validate(ref)
                nbytes = validate_mm_tensor_request_size(
                    references, tensor_refs.config.max_request_bytes
                )
                # The downloaded bytes and the decoded tensors.
                reservation = await tensor_refs.memory.reserve(2 * nbytes)

                reservations.append(reservation)
                try:
                    mm_kwargs = await run_in_read_slot(
                        tensor_refs.read_slots,
                        partial(
                            mm_kwargs_from_features,
                            features,
                            reference_loader=self._load_external_mm_item,
                        ),
                        reservation,
                        tensor_refs.read_executor,
                    )
                except ValueError as exc:
                    raise VLLMValidationError(str(exc), parameter="features") from exc
            else:
                try:
                    mm_kwargs = mm_kwargs_from_features(features)
                except ValueError as exc:
                    raise VLLMValidationError(str(exc), parameter="features") from exc

            self._validate_mm_cache_handles(mm_kwargs, features.mm_hashes)
            renderer = self.online_renderer.renderer
            processor = renderer.mm_processor
            if processor is None and any(mm_kwargs.values()):
                raise VLLMValidationError(
                    "This server does not accept preprocessed multimodal features",
                    parameter="features",
                )
            allow_shm_handles = isinstance(
                renderer.mm_processor_cache, ShmObjectStoreSenderCache
            )
            for modality, items in mm_kwargs.items():
                metadata_only_indices = metadata_only.get(modality, ())
                for i, (item, placeholder) in enumerate(
                    zip(items, mm_placeholders[modality], strict=True)
                ):
                    if item is None:
                        continue
                    is_metadata_only = i in metadata_only_indices
                    if not is_metadata_only:
                        for elem in item.values():
                            elem.skip_mm_cache = True
                    if processor is not None and not (
                        allow_shm_handles and "address" in item
                    ):
                        try:
                            processor.validate_preprocessed_item(
                                modality,
                                item,
                                placeholder_length=placeholder.length,
                                metadata_only=is_metadata_only,
                                allow_metadata_only=is_metadata_only,
                            )
                        except ValueError as exc:
                            raise VLLMValidationError(
                                str(exc), parameter="features"
                            ) from exc

            token_ids = request.token_ids
            mm_hashes = {m: list(h) for m, h in features.mm_hashes.items()}
            if request.content_parts:
                rendered = cast(MultiModalInput, engine_input)
                token_ids = token_ids[:start] + rendered["prompt_token_ids"]
                for m, ps in rendered.get("mm_placeholders", {}).items():
                    mm_placeholders.setdefault(m, []).extend(
                        replace(p, offset=p.offset + start) for p in ps
                    )
                    mm_kwargs.setdefault(m, []).extend(rendered["mm_kwargs"][m])
                    mm_hashes.setdefault(m, []).extend(rendered["mm_hashes"][m])

            engine_input = mm_input(
                prompt_token_ids=token_ids,
                mm_kwargs=MultiModalKwargsItems(mm_kwargs),
                mm_hashes=mm_hashes,
                mm_placeholders=mm_placeholders,
                cache_salt=request.cache_salt,
            )
            if metadata_only:
                engine_input["mm_metadata_only"] = metadata_only
        elif not request.content_parts:
            (engine_input,) = await self.online_renderer.preprocess_completion(
                request,
                prompt_input=request.token_ids,
                prompt_embeds=None,
                skip_mm_cache=True,
            )

        return engine_input

    async def serve_tokens_full_generator(
        self,
        request: GenerateRequest,
        result_generator: AsyncGenerator[RequestOutput, None],
        request_id: str,
        model_name: str,
        request_metadata: RequestResponseMetadata,
        derender_request: ChatCompletionRequest | None = None,
    ) -> ErrorResponse | GenerateResponse | RenderedGenerateResponse:
        created_time = int(time.time())
        final_res: RequestOutput | None = None
        sampling_params: SamplingParams = request.sampling_params
        derender_mode = request.output_mode == "derender"
        text_mode = request.output_mode == "text" or derender_mode
        tokenizer = self._logprobs_tokenizer(request, text_mode)
        num_logprobs, top_limit = self._logprob_settings(sampling_params, derender_mode)

        try:
            async for res in result_generator:
                final_res = res
        except asyncio.CancelledError:
            return self.create_error_response("Client disconnected")

        assert final_res is not None

        fragments: dict[int, list[bytes]] = {}  # choice -> rendered logprobs
        tokens_choices: list[GenerateTokensChoice] = []
        text_choices: list[GenerateTextChoice] = []
        derender_choice_fields: list[dict[str, Any]] = []
        num_generated_tokens = 0
        for output in final_res.outputs:
            self._raise_if_error(output.finish_reason, request_id)

            token_ids = output.token_ids
            out_logprobs = output.logprobs

            # This is top_logprobs in completions API
            if num_logprobs is not None:
                assert out_logprobs is not None, "Did not output logprobs"
                logprobs: GenerateLogProbs | ChatCompletionLogProbs | None
                if text_mode:
                    logprobs = self._create_text_logprobs(
                        token_ids=token_ids,
                        top_logprobs=out_logprobs,
                        tokenizer=tokenizer,
                        top_limit=top_limit,
                    )
                elif isinstance(out_logprobs, FlatLogprobs) and (
                    rendered := await render_tokens_logprobs(
                        token_ids, out_logprobs, self.render_lock
                    )
                ):
                    fragments[len(tokens_choices)] = rendered
                    logprobs = None
                else:
                    logprobs = self._create_tokens_logprobs(
                        token_ids=token_ids,
                        # One pass, rather than indexing a FlatLogprobs.
                        top_logprobs=list(out_logprobs),
                    )
            else:
                logprobs = None

            routed_experts_b64 = (
                numpy2base64(output.routed_experts)
                if output.routed_experts is not None
                else None
            )

            sampling_mask = None
            if output.sampling_mask is not None:
                sampling_mask = output.sampling_mask.token_ids

            choice_fields: dict[str, Any] = dict(
                index=output.index,
                logprobs=logprobs,
                finish_reason=output.finish_reason if output.finish_reason else "stop",
                stop_reason=output.stop_reason,
                token_ids=as_list(output.token_ids),
                routed_experts=routed_experts_b64,
                sampling_mask=sampling_mask,
                weight_versions=output.weight_versions,
                aux_objects=output.aux_objects,
            )
            if derender_mode:
                derender_choice_fields.append(choice_fields)
            elif text_mode:
                text_choices.append(
                    GenerateTextChoice(text=output.text, **choice_fields)
                )
            else:
                tokens_choices.append(GenerateTokensChoice(**choice_fields))
            num_generated_tokens += len(output.token_ids)

        derender_choices: list[GenerateDerenderChoice] = []
        completion_tokens_details: CompletionTokenUsageInfo | None = None
        if derender_mode:
            history_tool_call_cnt = (
                request.parse_context.history_tool_call_cnt
                if request.parse_context is not None
                else 0
            )
            try:
                (
                    parsed,
                    completion_tokens_details,
                ) = await self.online_derenderer.derender_text_choices(
                    final_res.outputs,
                    derender_request,
                    history_tool_call_cnt,
                    final_res.prompt_token_ids,
                )
            except (ValueError, VLLMValidationError) as e:
                return self.create_error_response(e)
            # Like coupled chat, hide per-token metadata when a parser hides
            # the reasoning: logprobs, token IDs or sampling masks would leak it.
            hide_metadata = (
                derender_request is not None and not derender_request.include_reasoning
            )
            for (message, finish_reason), fields in zip(
                parsed, derender_choice_fields, strict=True
            ):
                fields["finish_reason"] = finish_reason
                if hide_metadata:
                    fields["logprobs"] = None
                    fields["token_ids"] = None
                    fields["sampling_mask"] = None
                derender_choices.append(
                    GenerateDerenderChoice(message=message, **fields)
                )

        response_fields = self._build_response_fields(
            request,
            final_res,
            request_id,
            model_name,
            created_time,
            num_generated_tokens,
            request_metadata,
            completion_tokens_details,
        )
        response: (
            GenerateTokensResponse | GenerateTextResponse | GenerateDerenderResponse
        )
        if derender_mode:
            response = GenerateDerenderResponse(
                choices=derender_choices, **response_fields
            )
        elif text_mode:
            response = GenerateTextResponse(choices=text_choices, **response_fields)
        else:
            response = GenerateTokensResponse(choices=tokens_choices, **response_fields)

        # Log complete response if output logging is enabled
        if self.enable_log_outputs and self.request_logger:
            for choice in response.choices:
                # Get the corresponding output token IDs
                output_token_ids = None
                if choice.index < len(final_res.outputs):
                    output_token_ids = final_res.outputs[choice.index].token_ids

                if output_token_ids:
                    # Log token_ids only.
                    self.request_logger.log_outputs(
                        request_id=request_id,
                        outputs="",
                        output_token_ids=output_token_ids,
                        finish_reason=choice.finish_reason,
                        is_streaming=False,
                        delta=False,
                    )

        if fragments:
            return RenderedGenerateResponse(
                render_json_with_fragments(response.model_dump(), "logprobs", fragments)
            )
        return response

    def _build_response_fields(
        self,
        request: GenerateRequest,
        final_res: RequestOutput,
        request_id: str,
        model_name: str,
        created_time: int,
        num_generated_tokens: int,
        request_metadata: RequestResponseMetadata,
        completion_tokens_details: CompletionTokenUsageInfo | None = None,
    ) -> dict[str, Any]:
        """Build the fields shared by every non-streaming response level."""
        assert final_res.prompt_token_ids is not None
        num_prompt_tokens = len(final_res.prompt_token_ids)
        if final_res.encoder_prompt_token_ids is not None:
            num_prompt_tokens += len(final_res.encoder_prompt_token_ids)

        usage = UsageInfo(
            prompt_tokens=num_prompt_tokens,
            completion_tokens=num_generated_tokens,
            total_tokens=num_prompt_tokens + num_generated_tokens,
            completion_tokens_details=completion_tokens_details,
        )
        if (
            self.enable_prompt_tokens_details
            and final_res.num_cached_tokens is not None
        ):
            # This info is not available at the /coordinator level
            usage.prompt_tokens_details = PromptTokenUsageInfo(
                cached_tokens=final_res.num_cached_tokens
            )

        request_metadata.final_usage_info = usage

        per_request_metrics = None
        if request.sampling_params.n == 1:
            spec_stats = build_spec_decoding_metrics(final_res)
            if spec_stats is not None:
                per_request_metrics = PerRequestMetrics(speculative_decoding=spec_stats)
        return dict(
            request_id=request_id,
            created=created_time,
            model=model_name,
            usage=usage,
            prompt_logprobs=clamp_prompt_logprobs(final_res.prompt_logprobs),
            prompt_token_id_logprobs=(
                numpy2base64(final_res.prompt_token_id_logprobs)
                if final_res.prompt_token_id_logprobs is not None
                else None
            ),
            prompt_token_ids=(
                final_res.prompt_token_ids
                if request.return_token_ids or request.return_prompt_features
                else None
            ),
            features=request._response_prompt_features,
            media_fragment=True if request.encode_media_fragment else None,
            mm_placeholders=request._response_mm_placeholders,
            mm_hashes=request._response_mm_hashes,
            metrics=per_request_metrics,
            kv_transfer_params=final_res.kv_transfer_params,
            ec_transfer_params=final_res.ec_transfer_params,
        )

    async def serve_tokens_stream_generator(
        self,
        request: GenerateRequest,
        result_generator: AsyncGenerator[RequestOutput, None],
        request_id: str,
        model_name: str,
        request_metadata: RequestResponseMetadata,
        processors: list[ChatStreamProcessor] | None = None,
    ) -> AsyncGenerator[str, None]:
        num_prompt_tokens = 0
        first_iteration = True
        prompt_token_ids: list[int] | None = None
        num_cached_tokens = None
        sampling_params: SamplingParams = request.sampling_params
        # With n > 1, the first output may not include every choice yet.
        num_generated_tokens = [0] * sampling_params.n
        output_token_ids: list[list[int]] | None = (
            [[] for _ in range(sampling_params.n)]
            if processors is not None
            and self.online_renderer.include_reasoning_tokens_details
            else None
        )
        last_res: RequestOutput | None = None
        derender_mode = request.output_mode == "derender"
        assert derender_mode == (processors is not None)
        text_mode = request.output_mode == "text" or derender_mode
        tokenizer = self._logprobs_tokenizer(request, text_mode)
        num_logprobs, top_limit = self._logprob_settings(sampling_params, derender_mode)
        response_cls = _STREAM_RESPONSE_CLS[request.output_mode]
        role_sent = [False] * sampling_params.n
        finish_reason_sent = [False] * sampling_params.n

        include_usage, include_continuous_usage = should_include_usage(
            request.stream_options, self.enable_force_include_usage
        )

        try:
            async for res in result_generator:
                last_res = res
                if first_iteration:
                    if res.prompt_token_ids is not None:
                        num_prompt_tokens = len(res.prompt_token_ids)
                        if request.return_token_ids:
                            prompt_token_ids = res.prompt_token_ids
                    if res.encoder_prompt_token_ids is not None:
                        num_prompt_tokens += len(res.encoder_prompt_token_ids)
                    num_cached_tokens = res.num_cached_tokens
                    first_iteration = False

                for output in res.outputs:
                    i = output.index
                    delta_token_ids = output.token_ids
                    num_generated_tokens[i] += len(delta_token_ids)

                    finish_reason = output.finish_reason
                    self._raise_if_error(finish_reason, request_id)

                    # Terminal outputs are always emitted so the client sees
                    # the finish reason, e.g. an abort, which has no new
                    # tokens. Text mode also emits text held back for stop
                    # string matching, which can arrive without token IDs.
                    # Like coupled chat, derender keeps stepping the parser
                    # once it has seen tokens.
                    if not (
                        delta_token_ids
                        or finish_reason is not None
                        or (text_mode and output.text)
                        or (processors is not None and processors[i].num_output_tokens)
                    ):
                        continue

                    delta: DeltaMessage | None = None
                    hide_metadata = False
                    if processors is not None:
                        if finish_reason_sent[i]:
                            continue
                        processor = processors[i]
                        if output_token_ids is not None:
                            output_token_ids[i].extend(delta_token_ids)
                        delta, finish_reason = processor.step(
                            output.text,
                            as_list(delta_token_ids),
                            finish_reason,
                            res.prompt_token_ids,
                        )
                        finish_reason_sent[i] = finish_reason is not None
                        hide_metadata = processor.hide_metadata

                    if num_logprobs is not None and not hide_metadata:
                        out_logprobs = output.logprobs
                        assert out_logprobs is not None, "Did not output logprobs"
                        logprobs: GenerateLogProbs | ChatCompletionLogProbs | None
                        if text_mode:
                            logprobs = self._create_text_logprobs(
                                token_ids=delta_token_ids,
                                top_logprobs=out_logprobs,
                                tokenizer=tokenizer,
                                top_limit=top_limit,
                            )
                        else:
                            logprobs = self._create_tokens_logprobs(
                                token_ids=delta_token_ids,
                                top_logprobs=out_logprobs,
                            )
                    else:
                        logprobs = None

                    routed_experts_b64 = (
                        numpy2base64(output.routed_experts)
                        if output.routed_experts is not None
                        else None
                    )

                    sampling_mask = None
                    if output.sampling_mask is not None:
                        sampling_mask = output.sampling_mask.token_ids
                    token_ids_out: list[int] | None = as_list(delta_token_ids)
                    if hide_metadata:
                        token_ids_out = None
                        sampling_mask = None

                    if derender_mode and (
                        delta is None
                        and finish_reason is None
                        and not (logprobs and logprobs.content)
                        and not token_ids_out
                    ):
                        continue

                    choice_fields: dict[str, Any] = dict(
                        index=i,
                        logprobs=logprobs,
                        finish_reason=finish_reason,
                        stop_reason=output.stop_reason,
                        token_ids=token_ids_out,
                        routed_experts=routed_experts_b64,
                        sampling_mask=sampling_mask,
                        weight_versions=output.weight_versions,
                        aux_objects=output.aux_objects,
                    )
                    choice: GenerateStreamChoiceBase
                    if derender_mode:
                        delta = delta or DeltaMessage()
                        if not role_sent[i]:
                            delta.role = "assistant"
                            role_sent[i] = True
                        choice = GenerateDerenderStreamChoice(
                            delta=delta, **choice_fields
                        )
                    elif text_mode:
                        choice = GenerateTextStreamChoice(
                            text=output.text, **choice_fields
                        )
                    else:
                        choice = GenerateTokensStreamChoice(**choice_fields)
                    chunk = response_cls(request_id=request_id, choices=[choice])

                    if prompt_token_ids is not None:
                        chunk.prompt_token_ids = prompt_token_ids
                        chunk.mm_placeholders = request._response_mm_placeholders
                        chunk.mm_hashes = request._response_mm_hashes
                        prompt_token_ids = None
                    if include_continuous_usage:
                        chunk.usage = UsageInfo(
                            prompt_tokens=num_prompt_tokens,
                            completion_tokens=num_generated_tokens[i],
                            total_tokens=(num_prompt_tokens + num_generated_tokens[i]),
                        )

                    # Omit fields that are absent from token-bearing chunks.
                    exclude = {
                        name
                        for name in (
                            "prompt_token_ids",
                            "mm_placeholders",
                            "mm_hashes",
                            "metrics",
                        )
                        if getattr(chunk, name) is None
                    }
                    yield f"data: {chunk.model_dump_json(exclude=exclude)}\n\n"

            total_completion_tokens = sum(num_generated_tokens)
            final_usage_info = UsageInfo(
                prompt_tokens=num_prompt_tokens,
                completion_tokens=total_completion_tokens,
                total_tokens=num_prompt_tokens + total_completion_tokens,
                completion_tokens_details=(
                    self.online_derenderer.stream_completion_tokens_details(
                        processors, output_token_ids
                    )
                    if processors is not None and output_token_ids is not None
                    else None
                ),
            )

            if self.enable_prompt_tokens_details and num_cached_tokens is not None:
                final_usage_info.prompt_tokens_details = PromptTokenUsageInfo(
                    cached_tokens=num_cached_tokens
                )

            if include_usage:
                per_request_metrics = None
                if sampling_params.n == 1:
                    spec_stats = build_spec_decoding_metrics(last_res)
                    if spec_stats is not None:
                        per_request_metrics = PerRequestMetrics(
                            speculative_decoding=spec_stats
                        )
                final_chunk = response_cls(
                    request_id=request_id,
                    choices=[],
                    usage=final_usage_info,
                    metrics=per_request_metrics,
                )
                yield f"data: {final_chunk.model_dump_json(exclude_none=True)}\n\n"

            request_metadata.final_usage_info = final_usage_info

        except GenerationError as e:
            yield (
                f"data: {self._convert_generation_error_to_streaming_response(e)}\n\n"
            )
        except Exception as e:
            logger.exception("Error in token generation stream.")
            # Stop the engine decoding for a stream nobody reads without
            # delaying the error event or being cancelled by a disconnect.
            task = asyncio.create_task(
                _close_result_generator(result_generator, request_id)
            )
            _background_tasks.add(task)
            task.add_done_callback(_background_tasks.discard)
            data = self.create_streaming_error_response(e)
            yield f"data: {data}\n\n"
        yield "data: [DONE]\n\n"

    @staticmethod
    def _logprob_settings(
        sampling_params: SamplingParams, derender_mode: bool
    ) -> tuple[int | None, int | None]:
        """Logprob count to gate on and the `top_logprobs` cut.

        The derender level returns chat logprobs, so it honors
        logprob_token_ids and applies the chat top_logprobs cut.
        """
        if derender_mode:
            return sampling_params.num_logprobs, chat_top_logprobs_limit(
                sampling_params.logprobs, bool(sampling_params.logprob_token_ids)
            )
        return sampling_params.logprobs, None

    def _logprobs_tokenizer(
        self, request: GenerateRequest, text_mode: bool
    ) -> TokenizerLike | None:
        """Tokenizer that resolves logprob tokens, or None for placeholders."""
        return_tokens_as_token_ids = self.return_tokens_as_token_ids
        if request.output_mode == "derender" and request.parse_context is not None:
            override = request.parse_context.return_tokens_as_token_ids
            if override is not None:
                return_tokens_as_token_ids = override
        if not text_mode or return_tokens_as_token_ids:
            return None
        return self.renderer.tokenizer

    def _create_text_logprobs(
        self,
        token_ids: GenericSequence[int],
        top_logprobs: GenericSequence[dict[int, Logprob] | None],
        tokenizer: TokenizerLike | None = None,
        top_limit: int | None = None,
    ) -> ChatCompletionLogProbs:
        """Create OpenAI style logprobs for the `text` and `derender` levels.

        With a `tokenizer` the tokens are decoded strings and carry `bytes`.
        Without one (`--return-tokens-as-token-ids`) they are `token_id:N`
        placeholders. `top_logprobs` keeps the first `top_limit` candidates
        the engine returned (the sampled token first, then the top k) or all
        of them when `top_limit` is None, as in tokens mode.
        """
        logprobs_content: list[ChatCompletionLogProbsContent] = []

        for i, token_id in enumerate(token_ids):
            step_top_logprobs = top_logprobs[i]
            if step_top_logprobs is None or step_top_logprobs.get(token_id) is None:
                token, token_bytes = _logprob_token(token_id, None, tokenizer)
                logprobs_content.append(
                    ChatCompletionLogProbsContent(token=token, bytes=token_bytes)
                )
            else:
                step_token = step_top_logprobs[token_id]
                token, token_bytes = _logprob_token(token_id, step_token, tokenizer)

                logprobs_content.append(
                    ChatCompletionLogProbsContent(
                        token=token,
                        logprob=_clamp_logprob(step_token.logprob),
                        bytes=token_bytes,
                        top_logprobs=[
                            _top_logprob(top_id, logprob, tokenizer)
                            for top_id, logprob in itertools.islice(
                                step_top_logprobs.items(), top_limit
                            )
                        ],
                    )
                )

        return ChatCompletionLogProbs(content=logprobs_content)

    def _create_tokens_logprobs(
        self,
        token_ids: GenericSequence[int],
        top_logprobs: GenericSequence[dict[int, Logprob] | None],
    ) -> GenerateLogProbs:
        """Create generate-shaped logprobs (integer token ids, no tokenizer).

        `top_logprobs` carries every candidate the engine returned for the
        position: the sampled token first, then the top k, so k entries when the
        sampled token is in the top k and k + 1 when it is not. It is not cut to
        the requested count: `/v1/chat/completions` and
        `/v1/completions` cut differently, and derender applies each endpoint's
        cut the way the coupled server does.

        The engine reports rank 0 for a sampled token whose logprob is NaN; that
        is not a rank, so it is sent as `None` (the logprob is clamped).
        """
        logprobs_content: list[GenerateLogProbsContent] = []

        for i, token_id in enumerate(token_ids):
            step_top_logprobs = top_logprobs[i]
            if step_top_logprobs is None or step_top_logprobs.get(token_id) is None:
                # Same sentinel the OpenAI shapes use when the sampled token
                # has no entry in the engine's top-k map.
                logprobs_content.append(
                    GenerateLogProbsContent(token_id=token_id, logprob=-9999.0)
                )
            else:
                step_token = step_top_logprobs[token_id]

                logprobs_content.append(
                    GenerateLogProbsContent(
                        token_id=token_id,
                        logprob=_clamp_logprob(step_token.logprob),
                        rank=step_token.rank or None,
                        top_logprobs=[
                            GenerateLogProb(
                                token_id=top_token_id,
                                logprob=_clamp_logprob(top_logprob.logprob),
                                rank=top_logprob.rank or None,
                            )
                            for top_token_id, top_logprob in step_top_logprobs.items()
                        ],
                    )
                )

        return GenerateLogProbs(content=logprobs_content)
