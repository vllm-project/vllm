# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
import time
from collections.abc import AsyncGenerator, Callable, Generator, Sequence
from dataclasses import dataclass, field
from typing import (
    Any,
    Generic,
    NotRequired,
    TypeAlias,
    TypedDict,
    TypeGuard,
    TypeVar,
    cast,
)

from fastapi import Request
from pydantic import ConfigDict

from vllm import PoolingParams, PoolingRequestOutput, PromptType
from vllm.exceptions import VLLMValidationError
from vllm.inputs import DataPrompt, EngineInput
from vllm.lora.request import LoRARequest
from vllm.outputs import LateChunkingMetadata
from vllm.renderers import ChatParams, TokenizeParams, merge_kwargs
from vllm.renderers.chat_utils.types import (
    ChatCompletionMessageParam,
    ChatTemplateContentFormatOption,
    OpenAIHarmonyMessage,
)
from vllm.renderers.inputs import DictPrompt
from vllm.tasks import PoolingTask

from ..generate.base.protocol import validate_cache_salt
from .classify.protocol import (
    ClassificationChatRequest,
    ClassificationCompletionRequest,
    ClassificationResponse,
)
from .embed.protocol import (
    CohereEmbedRequest,
    EmbeddingBytesResponse,
    EmbeddingChatInputRequest,
    EmbeddingChatRequest,
    EmbeddingCompletionRequest,
    EmbeddingRequest,
    EmbeddingResponse,
)
from .pooling.protocol import (
    IOProcessorRequest,
    PoolingBytesResponse,
    PoolingChatRequest,
    PoolingCompletionRequest,
    PoolingResponse,
)
from .scoring.protocol import ScoringRequest, ScoringResponse
from .scoring.types import ScoreData, ScoringData
from .token_embed.protocol import TokenEmbeddingRequest, TokenEmbeddingResponse

PoolingCompletionLikeRequest: TypeAlias = (
    EmbeddingCompletionRequest
    | ClassificationCompletionRequest
    | PoolingCompletionRequest
    | TokenEmbeddingRequest
)

PoolingChatLikeRequest: TypeAlias = (
    EmbeddingChatRequest
    | EmbeddingChatInputRequest
    | ClassificationChatRequest
    | PoolingChatRequest
)

AnyPoolingRequest: TypeAlias = (
    EmbeddingRequest
    | PoolingCompletionLikeRequest
    | PoolingChatLikeRequest
    | IOProcessorRequest
    | ScoringRequest
    | CohereEmbedRequest
)

AnyPoolingResponse: TypeAlias = (
    ClassificationResponse
    | EmbeddingResponse
    | EmbeddingBytesResponse
    | PoolingResponse
    | PoolingBytesResponse
    | ScoringResponse
    | TokenEmbeddingResponse
)

PoolingRequestT = TypeVar("PoolingRequestT", bound=AnyPoolingRequest)


ChatType: TypeAlias = list[ChatCompletionMessageParam]
PoolingInput: TypeAlias = PromptType | ChatType


@dataclass(kw_only=True, slots=True)
class ChunkedEmbeddingMetadata:
    prompt_index: int
    chunk_index: int


@dataclass(slots=True)
class LateChunkingSlot:
    """Per-document source ranges shared by frontend rendering and output contexts."""

    metadata: LateChunkingMetadata | None = None


@dataclass(kw_only=True, slots=True)
class PoolingServeContext(Generic[PoolingRequestT]):
    model_config = ConfigDict(arbitrary_types_allowed=True)

    request: PoolingRequestT
    raw_request: Request | None = None
    model_name: str
    request_id: str
    pooling_params: PoolingParams
    lora_request: LoRARequest | None
    priorities: int | Sequence[int] | None
    prompt_extras: dict[str, Any] | None

    created_time: int = field(default_factory=lambda: int(time.time()))
    engine_inputs: Sequence["PoolingEngineInput"] | None = None
    prompt_request_ids: list[str] | None = None

    result_generator: AsyncGenerator[tuple[int, PoolingRequestOutput], None] | None = (
        None
    )
    final_res_batch: list[PoolingRequestOutput] = field(default_factory=list)
    late_chunking: list[LateChunkingSlot] = field(default_factory=list)

    ## for Long Text Embedding with Chunked Processing
    original_engine_inputs: Sequence["PoolingEngineInput"] | None = None
    chunked_embedding_metadata: list[ChunkedEmbeddingMetadata] | None = None

    ## for bi-encoder & late-interaction
    n_queries: int | None = None

    ## for IOProcessorResponse
    response: Any | None = None

    ## for flash-late-interaction
    query_final_res_batch: list[PoolingRequestOutput] | None = None
    late_interaction_query_keys: list[str] | None = None
    late_interaction_doc_keys: list[str] | None = None


@dataclass(kw_only=True, slots=True)
class OfflineInputsContext:
    pooling_task: PoolingTask
    lora_request: Sequence[LoRARequest | None] | None = None
    priorities: int | Sequence[int] | None = None
    late_chunking: list[LateChunkingSlot | None] = field(default_factory=list)

    # tok_params:
    # Tri-state: `None` means "not specified" and falls back to the per-path default
    add_special_tokens: bool | None = None
    tokenization_kwargs: dict[str, Any] | None = None

    # chat_template_kwargs:
    # Tri-state: `None` means "not specified" and falls back to the per-path default
    add_generation_prompt: bool | None = None
    continue_final_message: bool | None = None

    chat_template: str | None = None
    chat_template_kwargs: dict[str, Any] | None = None
    chat_template_content_format: ChatTemplateContentFormatOption = "auto"

    # mm_params->prompt_extras:
    cache_salt: str | None = None
    media_io_kwargs: dict[str, dict[str, Any]] | None = None
    mm_processor_kwargs: dict[str, Any] | None = None

    def build_tok_params(
        self,
        default_tok_params: TokenizeParams,
    ) -> TokenizeParams:
        # Priority:
        # explicit `add_special_tokens` > `tokenization_kwargs` > per-path default.
        tok_kwargs: dict[str, Any] = dict(self.tokenization_kwargs or {})
        if self.add_special_tokens is not None:
            tok_kwargs["add_special_tokens"] = self.add_special_tokens
        if not tok_kwargs:
            return default_tok_params
        return default_tok_params.with_kwargs(**tok_kwargs)

    def build_chat_template_kwargs(
        self,
        params: PoolingParams,
        chat_template_kwargs: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        template_kwargs = merge_kwargs(
            dict(add_generation_prompt=False, continue_final_message=False),
            chat_template_kwargs,
        )
        template_kwargs = merge_kwargs(
            template_kwargs, (params.extra_kwargs or {}).get("chat_template_kwargs")
        )
        template_kwargs = merge_kwargs(template_kwargs, self.chat_template_kwargs)
        template_kwargs = merge_kwargs(
            template_kwargs,
            dict(
                add_generation_prompt=self.add_generation_prompt,
                continue_final_message=self.continue_final_message,
            ),
        )
        if template_kwargs.get("add_generation_prompt") and template_kwargs.get(
            "continue_final_message"
        ):
            raise VLLMValidationError(
                "Cannot set both `continue_final_message` and "
                "`add_generation_prompt` to True."
            )
        return template_kwargs

    def build_chat_params(
        self,
        params: PoolingParams,
        default_chat_template: str | None,
        default_template_kwargs: dict[str, Any] | None,
        *,
        tokenize: bool,
    ) -> ChatParams:
        return ChatParams(
            chat_template=(
                default_chat_template
                if self.chat_template is None
                else self.chat_template
            ),
            chat_template_content_format=self.chat_template_content_format,
            chat_template_kwargs=(
                self.build_chat_template_kwargs(params, default_template_kwargs)
                | {"tokenize": tokenize}
            ),
            mm_processor_kwargs=self._resolve_mm_processor_kwargs(params.extra_kwargs),
        )

    def _resolve_mm_processor_kwargs(
        self, extra_kwargs: dict[str, Any] | None
    ) -> dict[str, Any] | None:
        if self.mm_processor_kwargs is not None:
            return self.mm_processor_kwargs
        return (extra_kwargs or {}).get("mm_processor_kwargs")

    def build_prompt_extras(
        self,
        params: PoolingParams | None,
    ) -> dict[str, Any]:
        prompt_extras: dict[str, Any] = dict(
            params.extra_kwargs if params and params.extra_kwargs else {}
        )
        merged = {}

        req_media_io_kwargs = (
            self.media_io_kwargs
            if self.media_io_kwargs is not None
            else prompt_extras.get("media_io_kwargs")
        )

        cache_salt = self.cache_salt
        if cache_salt is None:
            cache_salt = prompt_extras.get("cache_salt")
        if cache_salt is not None:
            merged["cache_salt"] = cache_salt

        if req_media_io_kwargs is not None:
            merged["media_io_kwargs"] = req_media_io_kwargs

        mm_processor_kwargs = self._resolve_mm_processor_kwargs(prompt_extras)
        if mm_processor_kwargs is not None:
            merged["mm_processor_kwargs"] = mm_processor_kwargs

        # Validate the final resolved `cache_salt` (from context or `extra_kwargs`)
        # before passing `prompt_extras` downstream.
        if "cache_salt" in merged:
            validate_cache_salt(merged["cache_salt"])

        return merged

    def to_encode_context(
        self,
        *,
        prompts: Sequence[PromptType],
        pooling_params: PoolingParams | Sequence[PoolingParams] | None,
    ) -> "OfflineEncodeInputsContext":
        return OfflineEncodeInputsContext(
            prompts=prompts,
            pooling_params=pooling_params,
            pooling_task=self.pooling_task,
            lora_request=self.lora_request,
            priorities=self.priorities,
            add_special_tokens=self.add_special_tokens,
            tokenization_kwargs=self.tokenization_kwargs,
            add_generation_prompt=self.add_generation_prompt,
            continue_final_message=self.continue_final_message,
            chat_template=self.chat_template,
            chat_template_kwargs=self.chat_template_kwargs,
            chat_template_content_format=self.chat_template_content_format,
            cache_salt=self.cache_salt,
            media_io_kwargs=self.media_io_kwargs,
            mm_processor_kwargs=self.mm_processor_kwargs,
        )


@dataclass(slots=True)
class OfflineEncodeInputsContext(OfflineInputsContext):
    prompts: PoolingInput | Sequence[PoolingInput]
    pooling_params: PoolingParams | Sequence[PoolingParams] | None


@dataclass(slots=True)
class OfflineScoringInputsContext(OfflineInputsContext):
    scoring_data: ScoringData
    pooling_params: PoolingParams

    def to_encode_context(
        self,
        *,
        prompts: Sequence[PromptType],
        pooling_params: PoolingParams | Sequence[PoolingParams] | None = None,
    ) -> "OfflineEncodeInputsContext":
        return OfflineInputsContext.to_encode_context(
            self,
            prompts=prompts,
            pooling_params=(
                self.pooling_params if pooling_params is None else pooling_params
            ),
        )


@dataclass(slots=True)
class OfflinePluginInputsContext(OfflineInputsContext):
    prompts: DataPrompt
    pooling_params: PoolingParams | Sequence[PoolingParams] | None


AnyOfflineInputsContext: TypeAlias = (
    OfflineEncodeInputsContext
    | OfflineScoringInputsContext
    | OfflinePluginInputsContext
)


@dataclass(slots=True)
class OfflineOutputsContext:
    outputs: list[PoolingRequestOutput]

    ## for bi-encoder & late-interaction
    n_queries: int | None = None
    late_chunking: list[LateChunkingSlot | None] = field(default_factory=list)


class RenderParams(TypedDict):
    tok_params: TokenizeParams
    prompt_extras: dict[str, Any] | None
    params: PoolingParams
    lora_requests: LoRARequest | None
    priorities: int
    late_chunking: NotRequired[LateChunkingSlot]


class EncodeCMPLRenderParams(RenderParams):
    prompts: DictPrompt


class EncodeChatRenderParams(RenderParams):
    conversations: list["ChatCompletionMessageParam"]
    chat_params: ChatParams


class ScoringRenderParams(RenderParams):
    data_1: ScoreData
    data_2: ScoreData
    chat_template: str | None
    chat_template_content_format: ChatTemplateContentFormatOption
    max_tokens_per_query: int
    max_tokens_per_doc: int


AnyRenderParam: TypeAlias = (
    EncodeCMPLRenderParams | EncodeChatRenderParams | ScoringRenderParams
)
RequestGenerator: TypeAlias = Generator[AnyRenderParam]
RequestFactory: TypeAlias = Callable[[], RequestGenerator]


class PoolingEngineInput(TypedDict):
    prompts: EngineInput
    params: PoolingParams
    lora_requests: LoRARequest | None
    priorities: int


def _is_chat_message(item: Any) -> bool:
    # harmony messages are pydantic models, not dicts
    if OpenAIHarmonyMessage is not None and isinstance(item, OpenAIHarmonyMessage):
        return True
    # OpenAI / Custom chat messages are TypedDicts (plain dicts at runtime)
    return isinstance(item, dict) and "role" in item


def is_conversations(prompt_or_conversations: PoolingInput) -> TypeGuard[ChatType]:
    """Return True if a single PoolingInput is a chat conversation."""
    if not isinstance(prompt_or_conversations, list):
        return False
    if len(prompt_or_conversations) == 0:
        return False
    return all(_is_chat_message(x) for x in prompt_or_conversations)


def input_to_seq(
    input_or_inputs: PoolingInput | Sequence[PoolingInput],
) -> Sequence[PoolingInput]:
    # Treat non-Sequence, str, bytes, and dict as a single prompt.
    if not isinstance(input_or_inputs, Sequence) or isinstance(
        input_or_inputs, (str, bytes, dict)
    ):
        return [cast(PoolingInput, input_or_inputs)]

    # Empty sequence: nothing to normalize.
    if len(input_or_inputs) == 0:
        return input_or_inputs  # type: ignore[return-value]

    # list[int] is a single tokenized prompt. A sequence that mixes ints with
    # other element types is neither a single tokenized prompt nor a valid
    # batch of prompts, so reject it instead of leaking it downstream.
    has_int = any(isinstance(x, int) for x in input_or_inputs)
    all_int = all(isinstance(x, int) for x in input_or_inputs)
    if has_int and not all_int:
        raise VLLMValidationError(
            "Cannot mix token ids with other element types in one input; "
            "expected list[int] (a single tokenized prompt) or a sequence of "
            "prompts. If you meant a batch, wrap each prompt explicitly: "
            "e.g. [[1, 2], [3, 4]]."
        )
    if all_int:
        return [input_or_inputs]  # type: ignore[list-item]

    # A sequence of chat messages is a single conversation, not a batch of inputs.
    if all(_is_chat_message(x) for x in input_or_inputs):
        return [input_or_inputs]  # type: ignore[list-item]

    # Any other Sequence is already a batch of prompts / conversations.
    return input_or_inputs  # type: ignore[return-value]
