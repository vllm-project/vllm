# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
import time

import vllm.envs as envs
from vllm.entrypoints.openai.chat_completion.protocol import (
    ChatCompletionResponse,
    ChatCompletionStreamResponse,
)
from vllm.entrypoints.openai.completion.protocol import (
    CompletionResponse,
    CompletionStreamResponse,
)
from vllm.entrypoints.openai.models.serving import (
    OpenAIModelRegistry,
    OpenAIServingModels,
)
from vllm.entrypoints.serve.engine.protocol import ErrorResponse, UsageInfo
from vllm.entrypoints.serve.engine.serving import BaseServing
from vllm.entrypoints.serve.utils.request_logger import RequestLogger
from vllm.inputs import EngineInput
from vllm.logger import init_logger
from vllm.renderers.online_derenderer import OnlineDerenderer, resolve_prompt_tokens
from vllm.sampling_params import MAX_LOGPROB_TOKEN_IDS

from ..token_in_token_out.mm_features import extract_mm_features
from ..token_in_token_out.protocol import (
    DerenderChatRequest,
    DerenderChatStreamRequest,
    DerenderCompletionRequest,
    DerenderCompletionStreamRequest,
    DerenderStreamState,
    GenerateTokensResponse,
    GenerateTokensStreamResponse,
    MultiModalFeatures,
)

logger = init_logger(__name__)

# A stop string can span chunks, so cutting it needs text held back across
# calls. The engine already does that for output_mode=text.
_STREAM_STOP_STRINGS_ERROR = (
    "stop strings are not supported by streaming derender because text "
    "already sent cannot be cut. Use non-streaming derender or "
    "output_mode=text on /inference/v1/generate which holds stop strings back."
)


class ServingDerender(BaseServing):
    def __init__(
        self,
        models: OpenAIServingModels | OpenAIModelRegistry,
        online_derenderer: "OnlineDerenderer",
        *,
        request_logger: RequestLogger | None = None,
    ) -> None:
        super().__init__(
            models=models,
            model_config=models.model_config,
            request_logger=request_logger,
        )

        self.online_derenderer = online_derenderer

    def _validate_derender_bounds(
        self,
        generate_responses: list[GenerateTokensResponse],
    ) -> ErrorResponse | None:
        """Reject derender payloads that exceed resource bounds.

        Runs before any tokenizer.decode() or parser invocation to prevent
        CPU/memory exhaustion from oversized caller-supplied token structures.
        """
        max_n = envs.VLLM_MAX_N_SEQUENCES
        max_model_len = self.model_config.max_model_len
        # See ModelConfig.max_logprobs for semantics and default value.
        max_logprobs = self.model_config.max_logprobs

        if len(generate_responses) > max_n:
            return self.create_error_response(
                f"generate_responses count ({len(generate_responses)}) "
                f"exceeds server maximum ({max_n}). "
                f"Set VLLM_MAX_N_SEQUENCES to increase this limit."
            )

        for gen in generate_responses:
            if len(gen.choices) > max_n:
                return self.create_error_response(
                    f"choices count ({len(gen.choices)}) in response "
                    f"'{gen.request_id}' exceeds server maximum ({max_n})."
                )

            for choice in gen.choices:
                if choice.token_ids and len(choice.token_ids) > max_model_len:
                    return self.create_error_response(
                        f"token_ids length ({len(choice.token_ids)}) in "
                        f"choice {choice.index} exceeds "
                        f"max_model_len ({max_model_len})."
                    )
                if choice.logprobs and choice.logprobs.content:
                    if len(choice.logprobs.content) > max_model_len:
                        return self.create_error_response(
                            f"logprobs.content length "
                            f"({len(choice.logprobs.content)}) in "
                            f"choice {choice.index} exceeds "
                            f"max_model_len ({max_model_len})."
                        )
                    for entry in choice.logprobs.content:
                        if (
                            max_logprobs >= 0
                            and entry.top_logprobs
                            and len(entry.top_logprobs) > max_logprobs
                        ):
                            return self.create_error_response(
                                f"top_logprobs count "
                                f"({len(entry.top_logprobs)}) in "
                                f"choice {choice.index} exceeds "
                                f"max_logprobs ({max_logprobs})."
                            )

            if gen.prompt_logprobs and len(gen.prompt_logprobs) > max_model_len:
                return self.create_error_response(
                    f"prompt_logprobs length ({len(gen.prompt_logprobs)}) "
                    f"in response '{gen.request_id}' exceeds "
                    f"max_model_len ({max_model_len})."
                )

        return None

    def _validate_stream_chunk_bounds(
        self,
        chunk: GenerateTokensStreamResponse,
        logprob_token_ids: list[int] | None = None,
    ) -> ErrorResponse | None:
        if error := self._validate_prompt_token_ids([chunk.prompt_token_ids]):
            return error

        if len(chunk.choices) > 1:
            return self.create_error_response(
                "streaming derender expects at most one choice per chunk "
                f"(got {len(chunk.choices)})."
            )
        if not chunk.choices:
            return None

        choice = chunk.choices[0]
        num_tokens = len(choice.token_ids) if choice.token_ids is not None else 0
        max_model_len = self.model_config.max_model_len
        if num_tokens > max_model_len:
            return self.create_error_response(
                f"token_ids length ({num_tokens}) exceeds max_model_len "
                f"({max_model_len})."
            )

        content = choice.logprobs.content if choice.logprobs is not None else None
        if not content:
            return None
        if len(content) > num_tokens:
            return self.create_error_response(
                f"logprobs.content length ({len(content)}) exceeds token_ids "
                f"length ({num_tokens})."
            )

        max_logprobs = self.model_config.max_logprobs
        if logprob_token_ids:
            max_logprobs = min(len(logprob_token_ids), MAX_LOGPROB_TOKEN_IDS)
        max_candidates = self.model_config.get_vocab_size()
        if max_logprobs >= 0:
            # The sampled token can be outside the top k or the requested IDs.
            max_candidates = min(max_candidates, max_logprobs + 1)
        if any(len(entry.top_logprobs) > max_candidates for entry in content):
            return self.create_error_response(
                f"top_logprobs count exceeds the per-token limit ({max_candidates})."
            )

        return None

    def _validate_prompt_token_ids(
        self,
        prompt_token_ids: list[list[int] | None],
    ) -> ErrorResponse | None:
        """Reject caller-supplied prompt_token_ids longer than max_model_len."""
        max_model_len = self.model_config.max_model_len
        for ids in prompt_token_ids:
            if ids is not None and len(ids) > max_model_len:
                return self.create_error_response(
                    f"prompt_token_ids length ({len(ids)}) exceeds "
                    f"max_model_len ({max_model_len})."
                )
        return None

    async def derender_chat_response(
        self,
        request: DerenderChatRequest,
    ) -> ChatCompletionResponse | ErrorResponse:
        """Postprocess a GenerateResponse into a ChatCompletionResponse.

        Non-streaming only: expects the complete GenerateResponse with all
        token IDs present.  Uses `parser.parse()` for one-shot extraction.

        When `request.chat_request` is provided, the parser splits the
        output into (reasoning, content, tool_calls).  Otherwise falls
        back to plain detokenization.
        """
        error_check_ret = await self._check_model(request)
        if error_check_ret is not None:
            return error_check_ret

        bounds_error = self._validate_derender_bounds([request.generate_response])
        if bounds_error is not None:
            return bounds_error

        prompt_ids_error = self._validate_prompt_token_ids([request.prompt_token_ids])
        if prompt_ids_error is not None:
            return prompt_ids_error

        if self.online_derenderer.parser is not None and request.chat_request is None:
            return self.create_error_response(
                "chat_request is required when a tool or reasoning parser is "
                "configured because plain detokenization would leak raw parser "
                "markup into content."
            )

        try:
            (
                choices,
                prompt_logprobs,
                completion_tokens_details,
            ) = await self.online_derenderer.derender_chat(
                request.generate_response,
                request.chat_request,
                request.prompt_token_ids,
            )
        except ValueError as exc:
            return self.create_error_response(str(exc))

        gen = request.generate_response
        prompt_tokens = resolve_prompt_tokens(request.prompt_tokens, gen.usage)
        completion_tokens = sum(len(ch.token_ids) for ch in gen.choices if ch.token_ids)
        usage = UsageInfo(
            prompt_tokens=prompt_tokens,
            completion_tokens=completion_tokens,
            total_tokens=prompt_tokens + completion_tokens,
            # Only the generate step knows the prefix cache hit, so its
            # usage is the source for `prompt_tokens_details`.
            prompt_tokens_details=(
                gen.usage.prompt_tokens_details if gen.usage is not None else None
            ),
            completion_tokens_details=completion_tokens_details,
        )

        model_name = request.model or self.models.model_name()
        logger.debug(
            "derender_chat request_id=%s model=%s choices=%d completion_tokens=%d",
            gen.request_id,
            model_name,
            len(choices),
            completion_tokens,
        )
        return ChatCompletionResponse(
            id=gen.request_id,
            model=model_name,
            created=int(time.time()),
            choices=choices,
            usage=usage,
            prompt_logprobs=prompt_logprobs,
            prompt_token_ids=(
                gen.prompt_token_ids
                if request.chat_request is not None
                and request.chat_request.return_token_ids
                else None
            ),
            kv_transfer_params=gen.kv_transfer_params,
            metrics=gen.metrics,
        )

    async def derender_completion_response(
        self,
        request: DerenderCompletionRequest,
    ) -> CompletionResponse | ErrorResponse:
        """Postprocess a list of GenerateResponses into a CompletionResponse.

        Non-streaming only.  Mirrors the multi-prompt completions case: one
        GenerateResponse per prompt, parallel to the list[GenerateRequest]
        from /v1/completions/render.
        """
        error_check_ret = await self._check_model(request)
        if error_check_ret is not None:
            return error_check_ret

        if not request.generate_responses:
            return self.create_error_response("generate_responses must not be empty")

        bounds_error = self._validate_derender_bounds(request.generate_responses)
        if bounds_error is not None:
            return bounds_error

        if request.prompt_token_ids is not None:
            prompt_ids_error = self._validate_prompt_token_ids(request.prompt_token_ids)
            if prompt_ids_error is not None:
                return prompt_ids_error

        (
            choices,
            total_prompt_tokens,
            total_completion_tokens,
        ) = await self.online_derenderer.derender_completion(
            request.generate_responses,
            request.prompt_tokens,
            completion_request=request.completion_request,
            prompt_token_ids=request.prompt_token_ids,
        )

        first = request.generate_responses[0]
        kv_params = first.kv_transfer_params
        if any(
            r.kv_transfer_params != kv_params for r in request.generate_responses[1:]
        ):
            logger.warning(
                "derender_completion: kv_transfer_params differ across responses; "
                "setting to None on the aggregated response"
            )
            kv_params = None

        usage = UsageInfo(
            prompt_tokens=total_prompt_tokens,
            completion_tokens=total_completion_tokens,
            total_tokens=total_prompt_tokens + total_completion_tokens,
        )

        model_name = request.model or self.models.model_name()
        logger.debug(
            "derender_completion request_id=%s model=%s choices=%d"
            " completion_tokens=%d",
            first.request_id,
            model_name,
            len(choices),
            total_completion_tokens,
        )
        return CompletionResponse(
            id=first.request_id,
            model=model_name,
            created=int(time.time()),
            choices=choices,
            usage=usage,
            kv_transfer_params=kv_params,
            # Metrics describe one prompt. Parallel samples are already
            # suppressed by /generate; multi-prompt responses cannot be merged.
            metrics=first.metrics if len(request.generate_responses) == 1 else None,
        )

    async def derender_chat_stream_response(
        self,
        request: DerenderChatStreamRequest,
    ) -> tuple[ChatCompletionStreamResponse, DerenderStreamState] | ErrorResponse:
        """Streaming counterpart to `derender_chat_response`.

        Processes one `GenerateStreamResponse` chunk and returns the
        derendered chunk together with the updated client carried state.
        """
        error_check_ret = await self._check_model(request)
        if error_check_ret is not None:
            return error_check_ret

        if request.chat_request is not None and request.chat_request.stop:
            return self.create_error_response(_STREAM_STOP_STRINGS_ERROR)

        if self.online_derenderer.parser is not None and request.chat_request is None:
            return self.create_error_response(
                "chat_request is required when a tool or reasoning parser is "
                "configured because plain detokenization would leak raw parser "
                "markup into content."
            )

        if (
            self.online_derenderer.parser is not None
            and request.prompt_token_ids is None
        ):
            return self.create_error_response(
                "prompt_token_ids is required when a tool or reasoning "
                "parser is configured. Without it parse_delta cannot tell "
                "whether the prompt left reasoning open (e.g. a chat "
                "template that pre-opens <think>) and would misclassify "
                "reasoning content as plain content."
            )

        if error := self._validate_stream_chunk_bounds(
            request.generate_chunk,
            request.chat_request.logprob_token_ids if request.chat_request else None,
        ):
            return error

        prompt_ids = request.prompt_token_ids
        if prompt_ids is None:
            prompt_ids = request.generate_chunk.prompt_token_ids
        prompt_len = len(prompt_ids) if prompt_ids is not None else 0
        prior_len = (
            len(request.stream_state.output_token_ids)
            if request.stream_state is not None
            else 0
        )
        delta_len = sum(
            len(c.token_ids) for c in request.generate_chunk.choices if c.token_ids
        )
        max_model_len = self.model_config.max_model_len
        if prompt_len + prior_len + delta_len > max_model_len:
            return self.create_error_response(
                f"prompt_token_ids length ({prompt_len}) plus "
                f"output_token_ids length ({prior_len}) plus delta "
                f"({delta_len}) exceeds max_model_len ({max_model_len})."
            )

        model_name = request.model or self.models.model_name()
        try:
            chunk, updated_state = await self.online_derenderer.derender_chat_stream(
                model=model_name,
                generate_chunk=request.generate_chunk,
                state=request.stream_state,
                chat_request=request.chat_request,
                prompt_tokens=request.prompt_tokens,
                prompt_token_ids=request.prompt_token_ids,
            )
        except Exception as exc:
            # The two ValueErrors derender_chat_stream can raise directly
            # (missing chat_request, >1 choice per chunk) are already
            # pre-checked above, so anything reaching here comes from the
            # parser replaying entirely client controlled state. Hermes
            # swallows its own streaming exceptions but finalize_generation
            # and engine based parsers don't, so an unexpected parser
            # failure on malformed (but well typed) state must surface as
            # a 400 here rather than an unhandled 500.
            logger.debug(
                "derender stream replay failed: %s: %s", type(exc).__name__, exc
            )
            return self.create_error_response("invalid stream_state: derender failed")

        if request.chat_request is not None and request.chat_request.return_token_ids:
            chunk.prompt_token_ids = request.generate_chunk.prompt_token_ids

        logger.debug(
            "derender_chat_stream request_id=%s model=%s delta_tokens=%d",
            request.generate_chunk.request_id,
            model_name,
            sum(
                len(c.token_ids) for c in request.generate_chunk.choices if c.token_ids
            ),
        )
        return chunk, updated_state

    async def derender_completion_stream_response(
        self,
        request: DerenderCompletionStreamRequest,
    ) -> tuple[CompletionStreamResponse, DerenderStreamState] | ErrorResponse:
        """Streaming counterpart to `derender_completion_response`.

        Processes one `GenerateStreamResponse` chunk (one output sequence's
        delta) and returns the derendered chunk and updated state.
        """
        error_check_ret = await self._check_model(request)
        if error_check_ret is not None:
            return error_check_ret

        if request.completion_request is not None and request.completion_request.stop:
            return self.create_error_response(_STREAM_STOP_STRINGS_ERROR)

        prompt_ids_error = self._validate_prompt_token_ids([request.prompt_token_ids])
        if prompt_ids_error is not None:
            return prompt_ids_error

        if error := self._validate_stream_chunk_bounds(
            request.generate_chunk,
            request.completion_request.logprob_token_ids
            if request.completion_request
            else None,
        ):
            return error

        if request.stream_state is not None:
            prior_len = len(request.stream_state.output_token_ids)
            max_model_len = self.model_config.max_model_len
            if prior_len > max_model_len:
                return self.create_error_response(
                    f"output_token_ids length ({prior_len}) exceeds max_model_len "
                    f"({max_model_len})."
                )

        model_name = request.model or self.models.model_name()
        try:
            (
                chunk,
                updated_state,
            ) = await self.online_derenderer.derender_completion_stream(
                model=model_name,
                generate_chunk=request.generate_chunk,
                state=request.stream_state,
                prompt_tokens=request.prompt_tokens,
                completion_request=request.completion_request,
                prompt_token_ids=request.prompt_token_ids,
            )
        except ValueError as exc:
            return self.create_error_response(str(exc))
        except (KeyError, IndexError) as exc:
            return self.create_error_response(
                f"invalid stream_state: detokenization failed ({exc})"
            )

        logger.debug(
            "derender_completion_stream request_id=%s model=%s delta_tokens=%d",
            request.generate_chunk.request_id,
            model_name,
            sum(
                len(c.token_ids) for c in request.generate_chunk.choices if c.token_ids
            ),
        )
        return chunk, updated_state

    @staticmethod
    def _extract_mm_features(
        engine_input: EngineInput,
    ) -> MultiModalFeatures | None:
        return extract_mm_features(engine_input)
