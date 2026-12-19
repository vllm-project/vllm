# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
import asyncio
import time
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any, Literal, cast

import torch
from openai.types.chat import (
    ChatCompletionContentPartImageParam,
    ChatCompletionContentPartTextParam,
)

from vllm import PoolingParams, envs
from vllm.exceptions import VLLMValidationError
from vllm.inputs import tokens_input
from vllm.logger import init_logger
from vllm.multimodal.media.connector import global_thread_pool
from vllm.outputs import PoolingOutput, PoolingRequestOutput
from vllm.renderers.chat_utils import (
    ChatCompletionContentPartParam,
    ChatCompletionMessageParam,
    CustomChatCompletionMessageParam,
    ImageURL,
)
from vllm.renderers.chat_utils.item_tracker import (
    MediaRequestBudgets,
    use_media_request_budgets,
)
from vllm.renderers.hf import HfRenderer
from vllm.renderers.inputs import TokPrompt
from vllm.tokenizers.hf import ThreadSafeHFTokenizerMixin
from vllm.utils.async_utils import make_async
from vllm.utils.collection_utils import chunk_list

from ..base.io_processor import PoolingIOProcessor
from ..scoring.io_processor import JinaRankingIOProcessorMixin
from ..token_embed.late_chunking import (
    attach_late_chunking_metadata,
    build_late_chunking_metadata,
    prepare_late_chunking_input,
)
from ..types import (
    AnyOfflineInputsContext,
    AnyRenderParam,
    ChunkedEmbeddingMetadata,
    EncodeChatRenderParams,
    LateChunkingSlot,
    OfflineEncodeInputsContext,
    OfflineOutputsContext,
    PoolingChatLikeRequest,
    PoolingCompletionLikeRequest,
    PoolingEngineInput,
    PoolingServeContext,
    RequestFactory,
    RequestGenerator,
)
from .protocol import (
    CohereEmbedContent,
    CohereEmbedInput,
    CohereEmbedRequest,
    EmbeddingBatchChatInputRequest,
    EmbeddingBatchChatRequest,
    EmbeddingChatInputRequest,
    EmbeddingChatRequest,
    EmbeddingCompletionRequest,
)

logger = init_logger(__name__)


@dataclass(slots=True)
class _ChunkedPromptAggregator:
    weighted_sum: torch.Tensor | None = None
    total_weight: int = 0
    num_chunks: int = 0
    all_chunks_l2_normalized: bool = True


class EmbedIOProcessor(PoolingIOProcessor):
    name = "embed"

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        assert self.model_config.pooler_config is not None

        # Bound decoded inputs waiting for the serial MM processor.
        self._media_slots = asyncio.Semaphore(envs.VLLM_MEDIA_LOADING_THREAD_COUNT)
        self._prepare_chat_async = make_async(
            self._prepare_chat, executor=global_thread_pool
        )
        self.pooler_config = self.model_config.pooler_config
        self.enable_chunked_processing = self.pooler_config.enable_chunked_processing

        # Load task instructions from HF config or sentence-transformers config
        self.task_instructions: dict[str, str] | None = self._load_task_instructions(
            self.model_config.hf_config
        ) or self._load_st_prompts(self.model_config.model, self.model_config.revision)
        if self.task_instructions:
            logger.info(
                "Loaded prompt prefixes for input_type: %s",
                list(self.task_instructions.keys()),
            )

    def get_request_factory_online(
        self, ctx: PoolingServeContext
    ) -> Sequence[AnyRenderParam]:
        if isinstance(ctx.request, CohereEmbedRequest):
            requests = self._get_request_factory_cohere_online(ctx)
        elif isinstance(
            ctx.request,
            (
                EmbeddingChatRequest,
                EmbeddingBatchChatRequest,
                EmbeddingChatInputRequest,
                EmbeddingBatchChatInputRequest,
            ),
        ):
            requests = self._get_request_factory_chat_input_online(ctx)
        else:
            requests = super().get_request_factory_online(ctx)

        return requests

    @staticmethod
    def _has_image_input(request: EncodeChatRenderParams) -> bool:
        # Leave explicit UUID dependencies and other modalities on the original path.
        has_image = False
        for message in request["conversations"]:
            content = message.get("content")
            if not isinstance(content, list):
                continue
            for part in content:
                if not isinstance(part, dict) or "uuid" in part:
                    return False
                if part.get("type") == "image_url":
                    has_image = True
                elif part.get("type") != "text":
                    return False
        return has_image

    def _prepare_chat(
        self, request: EncodeChatRenderParams, budgets: MediaRequestBudgets
    ) -> tuple[float, TokPrompt]:
        arrival_time = time.time()
        with use_media_request_budgets(budgets):
            _, (prompt,) = self.renderer.render_chat_prompts(
                conversations=[request["conversations"]],
                chat_params=request["chat_params"],
                tok_params=request["tok_params"],
                prompt_extras=request["prompt_extras"],
            )
        return arrival_time, prompt

    async def render_online(
        self, requests: Sequence[AnyRenderParam], budgets: MediaRequestBudgets
    ) -> list[PoolingEngineInput]:
        # Preserve input order for batches that can refer to earlier media by UUID.
        if (
            len(requests) != 1
            or "conversations" not in requests[0]
            or not self.model_config.is_multimodal_model
            or self.model_config.renderer_num_workers != 1
            or not isinstance(self.renderer, HfRenderer)
            or not isinstance(self.renderer.tokenizer, ThreadSafeHFTokenizerMixin)
        ):
            return await super().render_online(requests, budgets)

        request = cast(EncodeChatRenderParams, requests[0])
        if not self._has_image_input(request):
            return await super().render_online(requests, budgets)

        # Only the original renderer worker may access the MM processor cache.
        tok_params = request["tok_params"]
        async with self._media_slots:
            prepared: TokPrompt | None
            arrival_time, prepared = await self._prepare_chat_async(request, budgets)

            def process():
                item = prepared
                if item is None:
                    raise asyncio.CancelledError
                with use_media_request_budgets(budgets):
                    return self.renderer.process_for_engine(
                        item, arrival_time, tok_params=tok_params
                    )

            try:
                prompt = await asyncio.get_running_loop().run_in_executor(
                    self._executor, process
                )
            finally:
                # A cancelled work item can stay queued behind another render.
                # Drop its decoded images before handing the slot to a new request.
                prepared = None
        return [
            PoolingEngineInput(
                prompts=prompt,
                params=request["params"],
                lora_requests=request["lora_requests"],
                priorities=request["priorities"],
            )
        ]

    def post_process_online(
        self,
        ctx: PoolingServeContext,
    ):
        if ctx.final_res_batch is None:
            raise ValueError("Final response batch not available")

        # /pooling shares this processor but never chunks its inputs.
        if ctx.chunked_embedding_metadata is None:
            self._enforce_cohere_max_tokens(ctx)
            return super().post_process_online(ctx)

        self._post_process_chunked(ctx)
        self._enforce_cohere_max_tokens(ctx)

    #################################################################
    # Long Text Embedding with Chunked Processing
    # PTAL: examples/pooling/embed/openai_embedding_long_text
    #################################################################

    def maybe_pre_process_chunked(self, ctx: PoolingServeContext) -> None:
        if not self.enable_chunked_processing:
            return None

        if ctx.engine_inputs is None:
            raise ValueError("Engine prompts not available")

        if any(
            engine_input["prompts"]["type"] == "multimodal"
            for engine_input in ctx.engine_inputs
        ):
            raise VLLMValidationError(
                "Chunked embedding processing does not support multimodal inputs. "
                "Disable enable_chunked_processing to use multimodal inputs."
            )

        ctx.original_engine_inputs = ctx.engine_inputs
        request_id = ctx.request_id
        max_model_len = self.model_config.max_model_len
        chunked_engine_inputs: list[PoolingEngineInput] = []
        prompt_request_ids: list[str] = []
        chunked_embedding_metadata: list[ChunkedEmbeddingMetadata] = []
        for prompt_idx, engine_input in enumerate(ctx.engine_inputs):
            token_ids = engine_input["prompts"].get("prompt_token_ids", None)
            if token_ids is None:
                raise NotImplementedError(
                    "Long Text Embedding with Chunked Processing does "
                    "not support EmbedsPrompt and EncoderDecoderInput."
                )

            prompt_token_ids = cast(list[int], token_ids)
            cache_salt = cast(str | None, engine_input["prompts"].get("cache_salt"))

            for chunk_idx, chunk_tokens in enumerate(
                chunk_list(prompt_token_ids, max_model_len)
            ):
                chunked_engine_inputs.append(
                    PoolingEngineInput(
                        prompts=tokens_input(
                            prompt_token_ids=chunk_tokens, cache_salt=cache_salt
                        ),
                        params=engine_input["params"],
                        lora_requests=engine_input["lora_requests"],
                        priorities=engine_input["priorities"],
                    )
                )
                prompt_request_ids.append(
                    f"{request_id}-prompt-{prompt_idx}-chunk-{chunk_idx}"
                )
                chunked_embedding_metadata.append(
                    ChunkedEmbeddingMetadata(
                        prompt_index=prompt_idx,
                        chunk_index=chunk_idx,
                    )
                )

        ctx.engine_inputs = chunked_engine_inputs
        ctx.prompt_request_ids = prompt_request_ids
        ctx.chunked_embedding_metadata = chunked_embedding_metadata

        return None

    def _post_process_chunked(self, ctx: PoolingServeContext) -> None:
        # Online aggregation for chunked requests to
        # minimize memory usage
        # Track aggregation state for each prompt
        if ctx.chunked_embedding_metadata is None:
            raise ValueError("Chunked embedding metadata not available")
        if len(ctx.chunked_embedding_metadata) != len(ctx.final_res_batch):
            raise ValueError(
                "Chunked embedding metadata count does not match result count"
            )

        prompt_aggregators: dict[int, _ChunkedPromptAggregator] = {}
        for result, chunk_metadata in zip(
            ctx.final_res_batch, ctx.chunked_embedding_metadata
        ):
            prompt_idx = chunk_metadata.prompt_index
            aggregator = prompt_aggregators.setdefault(
                prompt_idx, _ChunkedPromptAggregator()
            )

            # MEAN pooling with online weighted averaging
            # Ensure result is PoolingRequestOutput
            # for embedding processing
            if not isinstance(result, PoolingRequestOutput):
                raise ValueError(
                    f"Expected PoolingRequestOutput for "
                    f"chunked embedding, got "
                    f"{type(result).__name__}"
                )
            if result.prompt_token_ids is None:
                raise ValueError(
                    "prompt_token_ids cannot be None for chunked processing"
                )

            weight = len(result.prompt_token_ids)
            embedding_data = result.outputs.data
            float_embedding = embedding_data.to(dtype=torch.float32)
            if ctx.pooling_params.use_activation:
                # Custom activations need not L2-normalize; allow BF16 rounding.
                embedding_norm = torch.linalg.vector_norm(float_embedding)
                aggregator.all_chunks_l2_normalized &= torch.allclose(
                    embedding_norm,
                    torch.ones_like(embedding_norm),
                    rtol=1e-2,
                    atol=1e-5,
                )
            weighted_embedding = float_embedding * weight

            if aggregator.weighted_sum is None:
                # First chunk
                aggregator.weighted_sum = weighted_embedding
            else:
                # Accumulate
                aggregator.weighted_sum += weighted_embedding

            aggregator.total_weight += weight
            aggregator.num_chunks += 1

        if ctx.original_engine_inputs is None:
            raise ValueError("Original engine inputs not available")

        original_engine_inputs = ctx.original_engine_inputs
        num_prompts = len(original_engine_inputs)

        # Finalize aggregated results
        final_res_batch: list[PoolingRequestOutput] = []
        for prompt_idx in range(num_prompts):
            if prompt_idx in prompt_aggregators:
                # Finalize MEAN aggregation for this chunked prompt
                aggregator = prompt_aggregators[prompt_idx]

                weighted_sum = aggregator.weighted_sum
                total_weight = aggregator.total_weight

                if (
                    weighted_sum is not None
                    and isinstance(weighted_sum, torch.Tensor)
                    and isinstance(total_weight, (int, float))
                    and total_weight > 0
                ):
                    # Compute final mean embedding
                    final_embedding = weighted_sum / total_weight
                    if (
                        ctx.pooling_params.use_activation
                        and aggregator.num_chunks > 1
                        and aggregator.all_chunks_l2_normalized
                    ):
                        final_embedding = torch.nn.functional.normalize(
                            final_embedding, dim=-1
                        )

                    # Create a PoolingRequestOutput
                    # for the aggregated result
                    pooling_output_data = PoolingOutput(data=final_embedding)

                    # Get original prompt token IDs for this prompt
                    original_prompt = original_engine_inputs[prompt_idx]
                    token_ids = original_prompt["prompts"].get("prompt_token_ids", None)
                    if token_ids is None:
                        raise NotImplementedError(
                            "Long Text Embedding with Chunked Processing does "
                            "not support EmbedsPrompt and EncoderDecoderInput."
                        )

                    original_token_ids = cast(list[int], token_ids)
                    pooling_request_output = PoolingRequestOutput(
                        request_id=f"{ctx.request_id}-prompt-{prompt_idx}",
                        prompt_token_ids=original_token_ids,
                        outputs=pooling_output_data,
                        num_cached_tokens=0,
                        finished=True,
                    )

                    final_res_batch.append(pooling_request_output)
                else:
                    raise ValueError(
                        f"Failed to aggregate chunks for prompt {prompt_idx}"
                    )
            else:
                raise ValueError(f"Result not found for prompt {prompt_idx}")

        ctx.final_res_batch = final_res_batch

        return None

    #################################################################
    # Chat input Request Preprocessing & Postprocessing
    #################################################################

    def _get_request_factory_chat_input_online(
        self,
        ctx: PoolingServeContext,
    ) -> Sequence[AnyRenderParam]:
        request = ctx.request

        if isinstance(
            request, (EmbeddingBatchChatRequest, EmbeddingBatchChatInputRequest)
        ):
            all_messages = request.messages
        else:
            all_messages = [request.messages]
        num_requests = len(all_messages)

        chat_tok_params = request.build_tok_params(
            self.model_config, self.renderer.default_chat_tok_params
        )
        chat_params = self._resolve_chat_params(request.build_chat_params())

        params_seq = self._params_to_seq(ctx.pooling_params, num_requests)
        seq_lora_requests = self._lora_request_to_seq(ctx.lora_request, num_requests)
        seq_priority = self._priority_to_seq(ctx.priorities, num_requests)

        requests = [
            EncodeChatRenderParams(
                conversations=all_messages[i],
                chat_params=chat_params,
                tok_params=chat_tok_params,
                prompt_extras=ctx.prompt_extras,
                params=params_seq[i],
                lora_requests=seq_lora_requests[i],
                priorities=seq_priority[i],
            )
            for i in range(num_requests)
        ]

        return requests

    #################################################################
    # Cohere Request Preprocessing & Postprocessing
    #################################################################

    @staticmethod
    def _load_task_instructions(hf_config: Any) -> dict[str, str] | None:
        """Extract `task_instructions` from the HF model config."""
        ti = getattr(hf_config, "task_instructions", None)
        if not isinstance(ti, dict) or not ti:
            return None
        return {k: v for k, v in ti.items() if isinstance(v, str)}

    @staticmethod
    def _load_st_prompts(
        model: str | Any,
        revision: str | None,
    ) -> dict[str, str] | None:
        """Load `task_instructions` from `config_sentence_transformers.json`."""
        from vllm.transformers_utils.repo_utils import get_hf_file_to_dict

        try:
            cfg = get_hf_file_to_dict(
                "config_sentence_transformers.json", str(model), revision
            )
        except (ValueError, OSError):
            return None

        if cfg is None:
            return None
        prompts = cfg.get("prompts")
        if not isinstance(prompts, dict) or not prompts:
            return None
        return {k: v for k, v in prompts.items() if isinstance(v, str)}

    @staticmethod
    def _mixed_input_to_messages(
        inp: CohereEmbedInput,
        *,
        task_prefix: str | None = None,
    ) -> list[ChatCompletionMessageParam]:
        """Build chat messages from a mixed text+image input.

        When *task_prefix* is given, it is used as the system prompt.
        """
        messages: list[ChatCompletionMessageParam] = []
        if task_prefix is not None:
            messages.append(
                CustomChatCompletionMessageParam(
                    role="system",
                    content=[
                        ChatCompletionContentPartTextParam(
                            type="text", text=task_prefix
                        )
                    ],
                )
            )

        parts: list[ChatCompletionContentPartParam] = []
        for item in inp.content:
            if item.type == "text" and item.text is not None:
                parts.append(
                    ChatCompletionContentPartTextParam(type="text", text=item.text)
                )
            elif item.type == "image_url" and item.image_url is not None:
                parts.append(
                    ChatCompletionContentPartImageParam(
                        type="image_url",
                        image_url=ImageURL(url=item.image_url["url"]),
                    )
                )
        messages.append(CustomChatCompletionMessageParam(role="user", content=parts))
        return messages

    @staticmethod
    def _check_cohere_max_tokens(
        outputs: list[PoolingRequestOutput],
        max_tokens_check: int | None,
    ) -> None:
        """Raise if any output exceeds *max_tokens_check* tokens.

        Used to enforce `truncate=NONE` with an explicit `max_tokens`:
        the pipeline runs without truncation and we reject afterwards.
        """
        if max_tokens_check is None:
            return
        for out in outputs:
            n = len(out.prompt_token_ids)
            if n > max_tokens_check:
                raise ValueError(
                    f"Input of {n} tokens exceeds max_tokens={max_tokens_check} "
                    "with truncate=NONE. Set truncate to END or START to "
                    "allow truncation."
                )

    @staticmethod
    def _resolve_cohere_truncation(
        request: CohereEmbedRequest,
    ) -> tuple[int | None, Literal["left", "right"] | None]:
        """Return `(truncate_prompt_tokens, truncation_side)`."""
        if request.truncate == "NONE":
            return None, None
        if request.truncate == "START":
            tokens = request.max_tokens if request.max_tokens is not None else -1
            return tokens, "left"
        if request.max_tokens is not None:
            return request.max_tokens, None
        return -1, None

    def create_pooling_params(self, request):
        if isinstance(request, CohereEmbedRequest):
            return PoolingParams(
                task="embed",
                dimensions=request.output_dimension,
            )
        return super().create_pooling_params(request)

    def _get_request_factory_cohere_online(
        self, ctx: PoolingServeContext
    ) -> Sequence[AnyRenderParam]:
        """Convert a `CohereEmbedRequest` into engine prompts.

        If a model has a chat template the task instruction are rendered
        as a system prompt. Otherwise they are just prepended to the input text.

        Images and mixed inputs are always batch-rendered through the chat
        template in one `render_chat` call.
        """
        request = ctx.request
        assert isinstance(request, CohereEmbedRequest)

        if request.texts is None and request.images is None and request.inputs is None:
            raise ValueError("One of texts, images, or inputs must be provided")

        truncate_prompt_tokens, truncation_side = self._resolve_cohere_truncation(
            request
        )
        input_type = request.input_type
        self._validate_input_type(input_type)

        if request.images is not None:
            input: list[CohereEmbedInput] = [
                CohereEmbedInput(
                    content=[
                        CohereEmbedContent(type="image_url", image_url={"url": uri})
                    ]
                )
                for uri in request.images
            ]
        elif request.inputs is not None:
            input = request.inputs
        else:
            texts = request.texts or []
            task_prefix = self._get_task_instruction_prefix(input_type)

            if task_prefix is None:
                return self._get_request_factory_cohere_text_completion(
                    ctx,
                    texts,
                    truncate_prompt_tokens,
                    truncation_side,
                )

            all_messages = [
                self._mixed_input_to_messages(
                    CohereEmbedInput(
                        content=[CohereEmbedContent(type="text", text=text)]
                    ),
                    task_prefix=task_prefix,
                )
                for text in texts
            ]
            if self.has_chat_template:
                return self._batch_render_chat(
                    ctx,
                    all_messages,
                    truncate_prompt_tokens,
                    truncation_side,
                )
            else:
                return self._get_request_factory_cohere_text_completion(
                    ctx,
                    self._apply_task_instruction(texts, input_type),
                    truncate_prompt_tokens,
                    truncation_side,
                )

        task_prefix = self._get_task_instruction_prefix(input_type)
        all_messages = [
            self._mixed_input_to_messages(inp, task_prefix=task_prefix) for inp in input
        ]

        return self._batch_render_chat(
            ctx,
            all_messages,
            truncate_prompt_tokens,
            truncation_side,
        )

    def _get_request_factory_cohere_text_completion(
        self,
        ctx: PoolingServeContext,
        texts: list[str],
        truncate_prompt_tokens: int | None,
        truncation_side: Literal["left", "right"] | None,
    ) -> Sequence[AnyRenderParam]:
        request = ctx.request
        proxy = EmbeddingCompletionRequest(
            model=request.model,
            input=texts,
            dimensions=request.output_dimension,
            encoding_format="float",
            truncate_prompt_tokens=truncate_prompt_tokens,
            truncation_side=truncation_side,
        )
        ctx.request = proxy
        requests = super().get_request_factory_online(ctx)
        ctx.request = request
        return requests

    def _batch_render_chat(
        self,
        ctx: PoolingServeContext,
        all_messages: Sequence[list[ChatCompletionMessageParam]],
        truncate_prompt_tokens: int | None,
        truncation_side: Literal["left", "right"] | None,
    ) -> Sequence[AnyRenderParam]:
        """Batch-render multiple conversations through the chat template."""
        request = ctx.request
        proxy = EmbeddingBatchChatRequest(
            model=request.model,
            messages=all_messages,
            dimensions=request.output_dimension,
            encoding_format="float",
            truncate_prompt_tokens=truncate_prompt_tokens,
            truncation_side=truncation_side,
        )
        ctx.request = proxy
        requests = self._get_request_factory_chat_input_online(ctx)
        ctx.request = request
        return requests

    def _validate_input_type(self, input_type: str | None) -> None:
        """Raise if *input_type* is not supported by this model."""
        if input_type is None:
            return
        if self.task_instructions is None:
            raise ValueError(
                f"Unsupported input_type {input_type!r}. "
                "This model does not define any input_type task instructions."
            )
        if input_type not in self.task_instructions:
            supported = ", ".join(sorted(self.task_instructions))
            raise ValueError(
                f"Unsupported input_type {input_type!r}. Supported values: {supported}"
            )

    def _apply_task_instruction(
        self,
        texts: list[str],
        input_type: str | None,
    ) -> list[str]:
        """Prepend the task-instruction prefix for *input_type*.

        Returns *texts* unchanged when no matching prefix is configured.
        """
        prefix = self._get_task_instruction_prefix(input_type)
        if not prefix:
            return texts
        return [prefix + t for t in texts]

    def _get_task_instruction_prefix(self, input_type: str | None) -> str | None:
        """Return the task-instruction prefix for *input_type*, or `None`."""
        if not self.task_instructions or input_type is None:
            return None
        return self.task_instructions.get(input_type) or None

    def _enforce_cohere_max_tokens(self, ctx: PoolingServeContext) -> None:
        if isinstance(ctx.request, CohereEmbedRequest):
            request = ctx.request
            if request.truncate == "NONE" and request.max_tokens is not None:
                self._check_cohere_max_tokens(ctx.final_res_batch, request.max_tokens)


class TokenEmbedIOProcessor(PoolingIOProcessor):
    name = "token_embed"

    def get_request_factory_online(
        self, ctx: PoolingServeContext
    ) -> Sequence[AnyRenderParam]:
        requests = super().get_request_factory_online(ctx)
        if ctx.pooling_params.late_chunking_params is not None:
            for request in requests:
                slot = LateChunkingSlot()
                ctx.late_chunking.append(slot)
                request["late_chunking"] = slot
        return requests

    def post_process_online(self, ctx: PoolingServeContext):
        if ctx.late_chunking:
            for output, slot in zip(
                ctx.final_res_batch, ctx.late_chunking, strict=True
            ):
                assert slot.metadata is not None
                attach_late_chunking_metadata(output, slot.metadata)

    def get_request_factory_offline(
        self, ctx: AnyOfflineInputsContext
    ) -> tuple[RequestFactory, int]:
        factory, num_requests = super().get_request_factory_offline(ctx)
        assert isinstance(ctx, OfflineEncodeInputsContext)
        if ctx.pooling_params is None or not any(
            p.late_chunking_params is not None
            for p in self._params_to_seq(ctx.pooling_params, num_requests)
        ):
            return factory, num_requests

        if (ctx.tokenization_kwargs or {}).get("padding") not in (
            None,
            False,
            "do_not_pad",
        ):
            raise VLLMValidationError("Late chunking does not support input padding")

        def request_factory() -> RequestGenerator:
            for request in factory():
                slot = None
                if request["params"].late_chunking_params is not None:
                    slot = LateChunkingSlot()
                    request["late_chunking"] = slot
                ctx.late_chunking.append(slot)
                yield request

        return request_factory, num_requests

    def render(self, render_params: AnyRenderParam) -> PoolingEngineInput:
        late_chunking = render_params["params"].late_chunking_params
        if late_chunking is None:
            return super().render(render_params)

        text, tok_params = prepare_late_chunking_input(self.vllm_config, render_params)
        render_params = render_params.copy()
        render_params["tok_params"] = tok_params
        result = super().render(render_params)
        prompt = result["prompts"]
        if prompt["type"] != "token":
            raise VLLMValidationError("Late chunking requires tokenized text")
        render_params["late_chunking"].metadata = build_late_chunking_metadata(
            text,
            len(prompt["prompt_token_ids"]),
            prompt.pop("prompt_token_offsets", None),
            late_chunking.chunk_size,
        )
        return result

    def post_process_offline(self, ctx: OfflineOutputsContext):
        if ctx.late_chunking:
            for output, slot in zip(ctx.outputs, ctx.late_chunking, strict=True):
                if slot is not None:
                    assert slot.metadata is not None
                    attach_late_chunking_metadata(output, slot.metadata)
        return ctx.outputs


class JinaRankingTokenEmbedIOProcessor(
    TokenEmbedIOProcessor, JinaRankingIOProcessorMixin
):
    def render(self, render_params: AnyRenderParam) -> PoolingEngineInput:
        if render_params["params"].late_chunking_params is not None:
            raise VLLMValidationError(
                "JinaForRanking returns document/query vectors and does not support "
                "late chunking"
            )
        return super().render(render_params)

    def get_request_factory_online(
        self, ctx: PoolingServeContext
    ) -> Sequence[AnyRenderParam]:
        request = ctx.request
        if isinstance(request, PoolingCompletionLikeRequest):
            prompts = request.input
            if not isinstance(prompts, Sequence) or len(prompts) < 2:
                raise ValueError("The JinaForRanking model requires at least 2 inputs.")

            text_prompts = self.ensure_str(prompts)

            # The JinaForRanking model concatenates docs first, then query.
            # Let's stay consistent with this novel design.
            prompt_input = self.format_docs_prompts_func(
                query=text_prompts[-1], docs=text_prompts[:-1]
            )

            request.input = prompt_input
            return super().get_request_factory_online(ctx)
        elif isinstance(request, PoolingChatLikeRequest):
            raise ValueError("The JinaForRanking does not support chat Request.")
        else:
            raise ValueError(f"Invalid {self.name} request type")

    def get_request_factory_offline(
        self, ctx: AnyOfflineInputsContext
    ) -> tuple[RequestFactory, int]:
        assert isinstance(ctx, OfflineEncodeInputsContext)
        if not isinstance(ctx.prompts, Sequence) or len(ctx.prompts) < 2:
            raise ValueError("The JinaForRanking model requires at least 2 inputs.")

        text_prompts = self.ensure_str(ctx.prompts)

        # The JinaForRanking model concatenates docs first, then query.
        # Let's stay consistent with this novel design.
        ctx.prompts = self.format_docs_prompts_func(
            query=text_prompts[-1], docs=text_prompts[:-1]
        )

        return super().get_request_factory_offline(ctx)
