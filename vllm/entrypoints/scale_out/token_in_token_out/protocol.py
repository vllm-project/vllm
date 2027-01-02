# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
from dataclasses import dataclass
from typing import Annotated, Any, ClassVar, Literal, TypeAlias

from pydantic import (
    BaseModel,
    ConfigDict,
    Discriminator,
    Field,
    JsonValue,
    NonNegativeInt,
    PrivateAttr,
    Tag,
    field_serializer,
    field_validator,
    model_serializer,
    model_validator,
)

from vllm.config import ModelConfig
from vllm.entrypoints.generate.base.protocol import (
    PRIORITY_MAX,
    PRIORITY_MIN,
    DeltaMessage,
    PerRequestMetrics,
    StreamOptions,
    validate_cache_salt,
)
from vllm.entrypoints.openai.chat_completion.protocol import (
    ChatCompletionLogProbs,
    ChatCompletionNamedToolChoiceParam,
    ChatCompletionRequest,
    ChatCompletionStreamResponse,
    ChatCompletionToolsParam,
    ChatMessage,
)
from vllm.entrypoints.openai.completion.protocol import (
    CompletionRequest,
    CompletionStreamResponse,
)
from vllm.entrypoints.serve.engine.protocol import UsageInfo
from vllm.exceptions import VLLMValidationError
from vllm.logger import init_logger
from vllm.logprobs import Logprob
from vllm.multimodal.tensor_transport import ObjectStorageMMReference
from vllm.outputs import WeightVersionSpan
from vllm.renderers import TokenizeParams
from vllm.sampling_params import SamplingParams
from vllm.utils import random_uuid

logger = init_logger(__name__)

####### Tokens IN <> Tokens OUT #######

OutputMode: TypeAlias = Literal["tokens", "text", "derender"]
MMTensorReference: TypeAlias = ObjectStorageMMReference


class ParseContext(BaseModel):
    """Chat request context the generate server needs to parse output.

    Built by `/render` from the post-`adjust_request` chat request and read
    only when `output_mode="derender"`. Unknown fields from a newer `/render`
    are kept so `GenerateRequest` can reject them only in that mode.
    """

    model_config = ConfigDict(extra="allow")

    tools: list[ChatCompletionToolsParam] | None = None
    tool_choice: (
        Literal["none", "auto", "required"] | ChatCompletionNamedToolChoiceParam | None
    ) = "none"
    parallel_tool_calls: bool | None = True
    include_reasoning: bool = True
    return_tokens_as_token_ids: bool | None = Field(
        default=None, exclude_if=lambda value: value is None
    )
    chat_template_kwargs: dict[str, JsonValue] = Field(default_factory=dict)
    """Template kwargs with the render server's defaults already applied,
    without the API server only entries a handler keeps out of the engine."""
    history_tool_call_cnt: int = Field(default=0, ge=0)
    """Tool calls already in the rendered conversation, for sequential IDs."""

    def to_chat_request(self) -> ChatCompletionRequest:
        """Build the message less chat request the parser reads.

        Built without the chat request validators: the Anthropic converter
        assigns tool fields that they would reject (e.g. `tools: []`) and the
        coupled path serves those as is.

        Raises:
            VLLMValidationError: If a named `tool_choice` matches no tool.

        """
        if isinstance(self.tool_choice, ChatCompletionNamedToolChoiceParam):
            name = self.tool_choice.function.name
            if not any(tool.function.name == name for tool in self.tools or ()):
                raise VLLMValidationError(
                    "The tool specified in `tool_choice` does not match any"
                    " of the specified `tools`",
                    parameter="tool_choice",
                )
        return ChatCompletionRequest.model_construct(
            messages=[],
            tools=self.tools,
            tool_choice=self.tool_choice,
            parallel_tool_calls=self.parallel_tool_calls,
            include_reasoning=self.include_reasoning,
            chat_template_kwargs=self.chat_template_kwargs,
        )


class PlaceholderRangeInfo(BaseModel):
    """Serializable placeholder location for a single multi-modal item."""

    offset: int = Field(ge=0)
    """Start index of the placeholder tokens in the prompt."""

    length: int = Field(gt=0)
    """Number of placeholder tokens."""

    is_embed: list[bool] | None = None
    """Positions in the span that receive embeddings; `None` means all."""

    @model_validator(mode="after")
    def _check_is_embed_length(self) -> "PlaceholderRangeInfo":
        if self.is_embed is not None and len(self.is_embed) != self.length:
            raise ValueError("is_embed must have `length` entries")
        return self


class MultiModalFeatures(BaseModel):
    """Lightweight multimodal metadata produced by the render step.

    Carries hashes (for cache lookup / identification) and placeholder
    positions so the downstream `/generate` service knows *where* in
    the token sequence each multimodal item lives.
    """

    mm_hashes: dict[str, list[Annotated[str, Field(min_length=1)]]]
    """Per-modality item hashes, e.g. `{"image": ["abc", "def"]}`."""

    mm_placeholders: dict[str, list[PlaceholderRangeInfo]]
    """Per-modality placeholder ranges in the token sequence."""

    kwargs_data: dict[str, list[str | None]] | None = None
    """Per-modality serialized tensor data.

    Each value is a list parallel to `mm_hashes[modality]`.  A `str`
    entry is a base64-encoded `MultiModalKwargsItem`; `None` means
    the item should be resolved from cache.  The entire field is
    `None` for metadata-only (cache-hit) responses.
    """

    kwargs_refs: dict[str, list[MMTensorReference | None]] | None = None
    """Per-modality references to processed tensors in external storage.

    Each value is a list parallel to `mm_hashes[modality]`. The server
    downloads each referenced SafeTensors object before engine submission.
    An item can set `kwargs_data` or `kwargs_refs`, but not both.
    """

    mm_metadata: dict[str, list[str | None]] | None = None
    """Per-modality serialized metadata for disaggregated prefill.

    Each value is a list parallel to `mm_hashes[modality]`. A `str`
    entry is a base64-encoded `MultiModalKwargsItem` containing only
    placeholder-metadata and `keep_on_cpu` fields. `None` means that
    the metadata is unavailable for that item. When neither `kwargs_data`
    nor `kwargs_refs` supplies tensors, the item needs EC transfer parameters
    for prefill or remote prefill KV transfer parameters for decode.
    """

    def metadata_only_indices(self) -> dict[str, set[int]]:
        """Identify layout-only items without inline or referenced tensors."""
        result: dict[str, set[int]] = {}
        for modality, items in (self.mm_metadata or {}).items():
            tensors = (self.kwargs_data or {}).get(modality, [None] * len(items))
            references = (self.kwargs_refs or {}).get(modality, [None] * len(items))
            indices = {
                i
                for i, (metadata, tensor, reference) in enumerate(
                    zip(items, tensors, references, strict=True)
                )
                if metadata is not None and tensor is None and reference is None
            }
            if indices:
                result[modality] = indices
        return result

    @model_validator(mode="after")
    def _validate_parallel_fields(self) -> "MultiModalFeatures":
        modalities = set(self.mm_hashes)
        if set(self.mm_placeholders) != modalities:
            raise ValueError(
                "mm_hashes and mm_placeholders must use the same modalities"
            )
        if self.kwargs_data is not None and set(self.kwargs_data) != modalities:
            raise ValueError("kwargs_data must use the same modalities as mm_hashes")
        if self.kwargs_refs is not None and set(self.kwargs_refs) != modalities:
            raise ValueError("kwargs_refs must use the same modalities as mm_hashes")
        if self.mm_metadata is not None and set(self.mm_metadata) != modalities:
            raise ValueError("mm_metadata must use the same modalities as mm_hashes")

        spans: dict[tuple[int, int], list[tuple[str, list[bool] | None]]] = {}
        for modality in modalities:
            num_hashes = len(self.mm_hashes[modality])
            num_placeholders = len(self.mm_placeholders[modality])
            if num_hashes != num_placeholders:
                raise ValueError(
                    f"{modality} mm_hashes and mm_placeholders must have "
                    "the same length"
                )
            if (
                self.kwargs_data is not None
                and len(self.kwargs_data[modality]) != num_hashes
            ):
                raise ValueError(
                    f"{modality} kwargs_data and mm_hashes must have the same length"
                )
            if self.kwargs_refs is not None:
                refs = self.kwargs_refs[modality]
                if len(refs) != num_hashes:
                    raise ValueError(
                        f"{modality} kwargs_refs and mm_hashes must have the same "
                        "length"
                    )
                data = (self.kwargs_data or {}).get(modality, [None] * num_hashes)
                if any(
                    d is not None and r is not None
                    for d, r in zip(data, refs, strict=True)
                ):
                    raise ValueError(
                        f"{modality} items cannot set both kwargs_data and kwargs_refs"
                    )
            if (
                self.mm_metadata is not None
                and len(self.mm_metadata[modality]) != num_hashes
            ):
                raise ValueError(
                    f"{modality} mm_metadata and mm_hashes must have the same length"
                )
            for placeholder in self.mm_placeholders[modality]:
                spans.setdefault((placeholder.offset, placeholder.length), []).append(
                    (modality, placeholder.is_embed)
                )

        # Placeholders must not overlap, except that items of different
        # modalities may share one span when they embed disjoint positions:
        # Qwen2.5-Omni and Qwen3-Omni place a video and its audio track this
        # way with `use_audio_in_video`.
        end = 0
        for (offset, length), items in sorted(spans.items()):
            masks = [is_embed or [True] * length for _, is_embed in items]
            if (
                offset < end
                or len({modality for modality, _ in items}) < len(items)
                or any(sum(position) > 1 for position in zip(*masks))
            ):
                raise ValueError(
                    "mm_placeholders must be non-overlapping, except that items "
                    "of different modalities may share one span with disjoint "
                    "is_embed masks"
                )
            end = offset + length
        return self


class ReasoningParserKwargs(BaseModel):
    """Kwargs for the engine-side reasoning parser that gates structured
    outputs. Typed so clients cannot pass arbitrary constructor kwargs."""

    model_config = ConfigDict(extra="forbid")

    chat_template_kwargs: dict[str, Any] = Field(default_factory=dict)
    """The effective chat template kwargs the prompt was rendered with."""


class GenerateRequest(BaseModel):
    request_id: str = Field(
        default_factory=lambda: f"{random_uuid()}",
        description=(
            "The request_id related to this request. If the caller does "
            "not set it, a random_uuid will be generated. This id is used "
            "through out the inference process and return in response."
        ),
    )
    token_ids: list[int] = Field(min_length=1)
    """The token ids to generate text from."""

    @field_validator("token_ids")
    @classmethod
    def validate_token_ids(cls, v: list[int]) -> list[int]:
        if any(t < 0 for t in v):
            raise ValueError("token_ids must not contain negative values")
        return v

    token_offsets: list[tuple[int, int]] | None = None
    """Char-level (start, end) offsets per token, relative to the
    tokenized source string. Present only when the request set
    `return_token_offsets=True` and the renderer was able to compute
    them (Fast tokenizer, text input, no multimodal data). List length
    equals `token_ids` length when present. None otherwise."""

    features: MultiModalFeatures | None = None
    """Multimodal hashes and placeholder positions (populated for MM inputs)."""

    content_parts: list[dict[str, Any]] | None = None
    """Raw multimodal input; server resolves media and expands its
    placeholders. With `features`, these placeholders must follow the
    last `features` range, which is left as is."""

    mm_processor_kwargs: dict[str, Any] | None = Field(
        default=None, exclude_if=lambda value: value is None
    )
    """Overrides used when processing raw content_parts."""

    media_io_kwargs: dict[str, dict[str, Any]] | None = Field(
        default=None, exclude_if=lambda value: value is None
    )
    """Per-modality media loading overrides for raw content_parts."""

    _metadata_only_requires_transfer: ClassVar[bool] = True

    @model_validator(mode="after")
    def _require_transfer_for_metadata_only(self) -> "GenerateRequest":
        features = self.features
        if not self._metadata_only_requires_transfer or features is None:
            return self
        metadata_only = features.metadata_only_indices()
        if self.ec_transfer_params:
            metadata_only = {
                m: indices
                for m, indices in metadata_only.items()
                if m == "prompt_embeds"
            }
        if not metadata_only:
            return self
        kv_params = self.kv_transfer_params or {}
        if kv_params.get("do_remote_prefill") is not True:
            if "prompt_embeds" in metadata_only:
                error = (
                    "metadata-only prompt_embeds require kwargs_data with inline "
                    "tensors, or kv_transfer_params with do_remote_prefill=true "
                    "covering their entire span"
                )
            else:
                error = (
                    "metadata-only multimodal items require ec_transfer_params "
                    "or kv_transfer_params with do_remote_prefill=true"
                )
            raise ValueError(error)
        sampling = self.sampling_params
        if (
            sampling.prompt_logprobs is not None
            or sampling.prompt_logprob_token_ids is not None
            or sampling.skip_reading_prefix_cache
        ):
            raise ValueError(
                "Metadata-only remote prefill requires reading transferred KV. "
                "Prompt scoring and skip_reading_prefix_cache require media "
                "inputs or an EC consumer."
            )
        # Decode recomputes at least the last token. Connectors may report
        # a shorter prefix when the prefiller stops at a state checkpoint.
        covered_tokens = len(self.token_ids) - 1
        remote_tokens = kv_params.get("remote_num_tokens")
        if type(remote_tokens) is int and remote_tokens >= 0:
            covered_tokens = min(covered_tokens, remote_tokens)
        for modality, indices in metadata_only.items():
            for index in indices:
                span = features.mm_placeholders[modality][index]
                start = max(0, covered_tokens - span.offset)
                if start < span.length and (
                    span.is_embed is None or any(span.is_embed[start:])
                ):
                    raise ValueError(
                        "Metadata-only remote prefill cannot end on a media "
                        "embedding token or leave other media embedding tokens "
                        "outside transferred KV coverage. Decode needs media "
                        "inputs or an EC consumer to recompute those tokens."
                    )
        return self

    sampling_params: SamplingParams
    """The sampling parameters for the model."""

    model: str | None = None

    reasoning_ended: bool | None = None
    """Whether reasoning has ended before the first generated token, as
    resolved by /render. `True` applies structured outputs from the first
    token; `None` lets the engine check the prompt with its reasoning parser."""

    reasoning_parser_kwargs: ReasoningParserKwargs | None = None
    """Set by /render when it has a reasoning parser, so the engine-side
    parser agrees with the frontend on flags such as `enable_thinking`."""

    return_token_ids: bool | None = Field(
        default=None,
        description=(
            "If true, return the final prompt token IDs after multimodal "
            "placeholder expansion, together with multimodal placeholder ranges. "
            "In streaming mode, this metadata is included only in the first chunk."
        ),
    )

    return_prompt_features: bool = Field(
        default=False,
        description=(
            "For non-streaming raw multimodal requests, return the expanded "
            "prompt token IDs and metadata-only features for an EC consumer."
        ),
    )

    encode_media_fragment: Literal["image", "audio", "video"] | None = Field(
        default=None, exclude_if=lambda v: v is None
    )
    """Modality of a marker-only fragment supplied by a fan-out coordinator."""

    output_mode: OutputMode = Field(
        default="tokens",
        description=(
            "Response level. 'tokens' returns token IDs only. 'text' also "
            "returns the detokenized text and logprobs with decoded token "
            "strings. 'derender' returns the parsed assistant message and "
            "needs `parse_context` when the server has a parser. 'text' and "
            "'derender' need a server that loads a tokenizer and "
            "sampling_params.detokenize to be true. With `stream`, "
            "'derender' returns a parsed chat `delta` per chunk."
        ),
    )
    parse_context: ParseContext | None = Field(
        default=None,
        description=(
            "Chat context from `/render`. Read only when "
            "output_mode='derender' and ignored at other levels, so a "
            "rendered request can be sent to a prefill leg unchanged."
        ),
    )

    stream: bool | None = False
    stream_options: StreamOptions | None = None
    cache_salt: str | None = Field(
        default=None,
        min_length=1,
        max_length=1024,
        description=(
            "If specified, the prefix cache will be salted with the provided "
            "string to prevent an attacker to guess prompts in multi-user "
            "environments. The salt should be random, protected from "
            "access by 3rd parties, and long enough to be "
            "unpredictable (e.g., 43 characters base64-encoded, corresponding "
            "to 256 bit)."
        ),
    )
    priority: int = Field(
        default=0,
        ge=PRIORITY_MIN,
        le=PRIORITY_MAX,
        description=(
            "The priority of the request (lower means earlier handling; "
            "default: 0). Any priority other than 0 will raise an error "
            "if the served model does not use priority scheduling."
        ),
    )
    kv_transfer_params: dict[str, Any] | None = Field(
        default=None,
        description="KVTransfer parameters used for disaggregated serving.",
    )
    ec_transfer_params: dict[str, Any] | None = Field(
        default=None,
        description=(
            "ECTransfer parameters used for encoder-cache disaggregated serving."
        ),
    )

    # Tracks which keys the caller explicitly set inside `sampling_params`
    # when the request was parsed from a JSON body. Lets the server tell
    # "client said max_tokens=16" from "client said nothing → dataclass
    # default 16" so it can apply server-side defaulting only in the latter
    # case. `None` means the request was constructed with a pre-built
    # `SamplingParams` instance (e.g. from internal callers that have
    # already resolved values), in which case all fields are considered set.
    _sampling_params_provided_keys: set[str] | None = PrivateAttr(default=None)
    _response_mm_placeholders: dict[str, list[PlaceholderRangeInfo]] | None = (
        PrivateAttr(default=None)
    )
    _response_mm_hashes: dict[str, list[str]] | None = PrivateAttr(default=None)
    _response_prompt_features: MultiModalFeatures | None = PrivateAttr(default=None)

    @model_validator(mode="wrap")
    @classmethod
    def _capture_sampling_params_provided_keys(cls, data: Any, handler):
        provided: set[str] | None = None
        if isinstance(data, dict):
            sp = data.get("sampling_params")
            if isinstance(sp, dict):
                provided = set(sp.keys())
        instance = handler(data)
        instance._sampling_params_provided_keys = provided
        return instance

    @model_serializer(mode="wrap")
    def _serialize(self, handler):
        # `SamplingParams` omits fields equal to their defaults, so a resolved
        # `max_tokens=16` would be dropped and read back as not provided.
        data = handler(self)
        sp = data.get("sampling_params")
        if isinstance(sp, dict) and self.is_sampling_param_provided("max_tokens"):
            sp.setdefault("max_tokens", self.sampling_params.max_tokens)
        return data

    @model_validator(mode="before")
    @classmethod
    def _validate_cache_salt(cls, data: Any) -> Any:
        if isinstance(data, dict):
            validate_cache_salt(data.get("cache_salt"))
        return data

    @model_validator(mode="after")
    def _check_output_mode_detokenizes(self) -> "GenerateRequest":
        if self.output_mode != "tokens" and not self.sampling_params.detokenize:
            raise ValueError(
                f"output_mode={self.output_mode!r} requires "
                "sampling_params.detokenize to be true"
            )
        return self

    @model_validator(mode="after")
    def _check_parse_context_fields(self) -> "GenerateRequest":
        """Fail on fields from a newer `/render` only where they are read."""
        if self.parse_context is None or not (
            unknown := sorted(self.parse_context.model_extra or ())
        ):
            return self
        if self.output_mode == "derender":
            raise ValueError(
                f"Unknown parse_context fields {unknown}; the render server "
                "is newer than this generate server"
            )
        logger.warning_once(
            "Ignoring unknown parse_context fields %s at output_mode=%r",
            ", ".join(unknown),
            self.output_mode,
        )
        return self

    @model_validator(mode="after")
    def _validate_multimodal_feature_bounds(self) -> "GenerateRequest":
        if self.features is None:
            return self

        prompt_len = len(self.token_ids)
        for ranges in self.features.mm_placeholders.values():
            for placeholder in ranges:
                if placeholder.offset + placeholder.length > prompt_len:
                    raise ValueError(
                        "mm_placeholders must remain within the token_ids sequence"
                    )
        return self

    def is_sampling_param_provided(self, name: str) -> bool:
        """Whether the caller explicitly set `sampling_params.<name>`.

        For requests parsed from a JSON body, this reflects the raw input
        dict. For requests constructed with a pre-built `SamplingParams`
        instance, all fields are considered provided so server-side defaults
        do not clobber values already resolved upstream.
        """
        if self._sampling_params_provided_keys is None:
            return True
        return name in self._sampling_params_provided_keys

    def build_tok_params(self, model_config: ModelConfig) -> TokenizeParams:
        return TokenizeParams(
            max_total_tokens=None,
            max_output_tokens=0,
        )


class RenderedGenerateRequest(GenerateRequest):
    """A `GenerateRequest` produced by `/render`.

    Transfer parameters are supplied after rendering by the encode or prefill
    response, so a render with `mm_payload="metadata"` cannot have them yet.
    `/inference/v1/generate`
    still validates the request it receives as a `GenerateRequest`.
    """

    _metadata_only_requires_transfer: ClassVar[bool] = False


class GenerateLogProb(BaseModel):
    """A single (token, logprob) candidate on the generate wire protocol.

    Unlike the OpenAI logprob shapes this carries the integer token id: the
    generate server has no tokenizer, so decoding to a string belongs in
    derender (or the coupled chat/completions path), not here.
    """

    token_id: int
    logprob: float
    rank: int | None = None


class GenerateLogProbsContent(GenerateLogProb):
    """The sampled token at one position, plus its top-k candidates.

    `top_logprobs` is a list, not a dict: JSON turns dict keys into strings
    and the order would be implicit. It is in the engine's order: the sampled
    token first, then the remaining candidates in rank order.
    """

    top_logprobs: list[GenerateLogProb] = []


class GenerateLogProbs(BaseModel):
    """Output logprobs for one choice.

    `content` holds one entry per generated token.
    """

    content: list[GenerateLogProbsContent] | None = None


class GenerateChoiceBase(BaseModel):
    """Fields shared by every `output_mode` of a non-streaming choice."""

    index: int
    # per OpenAI spec this is the default
    finish_reason: str | None = "stop"
    # Stop string or token id that ended generation (repetition detection
    # sets it too); None on EOS, length and abort.
    stop_reason: int | str | None = None
    token_ids: list[int] | None = None
    # Per-token expert routing decisions, base64-encoded `.npy` bytes
    # (numpy serialization). Shape after decode:
    #   (num_tokens - 1, num_layers, num_experts_per_tok) dtype uint8/uint16/int32
    # `num_tokens - 1` because the last sampled token has not been
    # forwarded yet and therefore has no routing data.
    # Decode:
    #   np.load(io.BytesIO(base64.b64decode(s)))
    # `None` if (a) the request was aborted before any forward pass,
    # or (b) `enable_return_routed_experts` is off server-side.
    routed_experts: str | None = None
    sampling_mask: list[list[int]] | None = None
    # Contiguous weight version spans over output-token indexes.
    weight_versions: list[WeightVersionSpan] | None = None
    aux_objects: list[tuple[str, int, int]] | None = None

    @field_validator("token_ids")
    @classmethod
    def validate_token_ids(cls, v: list[int] | None) -> list[int] | None:
        if v is not None and any(t < 0 for t in v):
            raise ValueError("token_ids must not contain negative values")
        return v


class GenerateTokensChoice(GenerateChoiceBase):
    logprobs: GenerateLogProbs | None = None
    """Logprobs with integer token ids (no tokenizer on the generate server)."""


class GenerateTextChoice(GenerateChoiceBase):
    text: str
    """Detokenized output. Excludes a matched stop string unless
    `include_stop_str_in_output` is set, while `token_ids` keeps every
    generated token."""

    logprobs: ChatCompletionLogProbs | None = None
    """Logprobs with decoded token strings and `bytes`."""


class GenerateStreamChoiceBase(BaseModel):
    """Fields shared by every `output_mode` of a streaming choice."""

    index: int
    finish_reason: str | None = None
    # Stop string or token id that ended generation (repetition detection
    # sets it too); None on EOS, length and abort.
    stop_reason: int | str | None = None
    token_ids: list[int] | None = None
    routed_experts: str | None = None
    sampling_mask: list[list[int]] | None = None
    # Set on the final chunk only; covers the whole output.
    weight_versions: list[WeightVersionSpan] | None = None
    aux_objects: list[tuple[str, int, int]] | None = None


class GenerateTokensStreamChoice(GenerateStreamChoiceBase):
    logprobs: GenerateLogProbs | None = None


class GenerateTextStreamChoice(GenerateStreamChoiceBase):
    text: str
    """Text delta since the previous chunk of this choice."""

    logprobs: ChatCompletionLogProbs | None = None


class GenerateDerenderStreamChoice(GenerateStreamChoiceBase):
    delta: DeltaMessage
    """Parsed delta since the previous chunk of this choice."""

    logprobs: ChatCompletionLogProbs | None = None
    """Logprobs with decoded token strings and `bytes`. None when reasoning
    is hidden by `include_reasoning=false`."""

    @field_serializer("delta")
    def _serialize_delta(self, delta: DeltaMessage) -> dict[str, Any]:
        return delta.model_dump(exclude_none=True)


class GenerateStreamResponseBase(BaseModel):
    request_id: str = Field(
        default_factory=lambda: f"{random_uuid()}",
        description=(
            "The request_id related to this request. If the caller does "
            "not set it, a random_uuid will be generated. This id is used "
            "through out the inference process and return in response."
        ),
    )
    usage: UsageInfo | None = Field(default=None)
    prompt_token_ids: list[NonNegativeInt] | None = None
    mm_placeholders: dict[str, list[PlaceholderRangeInfo]] | None = None
    mm_hashes: dict[str, list[str]] | None = None
    """Per-modality processor cache keys, parallel to `mm_placeholders`. Pass
    back with `mm_placeholders` as `features` to reuse the items without
    `kwargs_data`."""
    metrics: PerRequestMetrics | None = None


class GenerateTokensStreamResponse(GenerateStreamResponseBase):
    output_mode: Literal["tokens"] = "tokens"
    choices: list[GenerateTokensStreamChoice]


class GenerateTextStreamResponse(GenerateStreamResponseBase):
    output_mode: Literal["text"] = "text"
    choices: list[GenerateTextStreamChoice]


class GenerateDerenderStreamResponse(GenerateStreamResponseBase):
    output_mode: Literal["derender"] = "derender"
    choices: list[GenerateDerenderStreamChoice]


class GenerateDerenderChoice(GenerateChoiceBase):
    message: ChatMessage
    """Assistant message parsed from the output text."""

    logprobs: ChatCompletionLogProbs | None = None
    """Logprobs with decoded token strings and `bytes`. None when reasoning
    is hidden by `include_reasoning=false`."""


class GenerateResponseBase(BaseModel):
    request_id: str = Field(
        default_factory=lambda: f"{random_uuid()}",
        description=(
            "The request_id related to this request. If the caller does "
            "not set it, a random_uuid will be generated. This id is used "
            "through out the inference process and return in response."
        ),
    )
    model: str | None = None
    created: int | None = None
    usage: UsageInfo | None = Field(default=None)
    prompt_logprobs: list[dict[int, Logprob] | None] | None = None
    prompt_token_id_logprobs: str | None = None
    prompt_token_ids: list[NonNegativeInt] | None = None
    mm_placeholders: dict[str, list[PlaceholderRangeInfo]] | None = None
    mm_hashes: dict[str, list[str]] | None = None
    """Per-modality processor cache keys, parallel to `mm_placeholders`. Pass
    back with `mm_placeholders` as `features` to reuse the items without
    `kwargs_data`."""
    metrics: PerRequestMetrics | None = None
    features: MultiModalFeatures | None = Field(
        default=None, exclude_if=lambda value: value is None
    )
    media_fragment: Literal[True] | None = Field(
        default=None, exclude_if=lambda v: v is None
    )
    """The worker accepted independent markers; the caller assembles the layout."""

    kv_transfer_params: dict[str, Any] | None = Field(
        default=None,
        description="KVTransfer parameters used for disaggregated serving.",
    )
    ec_transfer_params: dict[str, Any] | None = Field(
        default=None,
        description=(
            "ECTransfer parameters used for encoder-cache disaggregated serving."
        ),
    )


class GenerateTokensResponse(GenerateResponseBase):
    output_mode: Literal["tokens"] = "tokens"
    choices: list[GenerateTokensChoice]


class GenerateTextResponse(GenerateResponseBase):
    output_mode: Literal["text"] = "text"
    choices: list[GenerateTextChoice]


class GenerateDerenderResponse(GenerateResponseBase):
    output_mode: Literal["derender"] = "derender"
    choices: list[GenerateDerenderChoice]


@dataclass
class RenderedGenerateResponse:
    """The JSON of a non-streaming `GenerateResponse`, as parts to send
    without joining them into one copy."""

    parts: list[bytes]


def output_mode_or_tokens(value: Any) -> Any:
    """Discriminator for `GenerateResponse` and `GenerateStreamResponse`.

    A missing `output_mode` means `tokens`. Existing clients and servers
    that predate the field never send it.
    """
    if isinstance(value, dict):
        return value.get("output_mode", "tokens")
    return getattr(value, "output_mode", "tokens")


# Type aliases, not classes: use `GenerateResponseBase` or
# `GenerateStreamResponseBase` for `isinstance` checks and the
# `Generate<Level>...` classes to construct.
GenerateResponse: TypeAlias = Annotated[
    Annotated[GenerateTokensResponse, Tag("tokens")]
    | Annotated[GenerateTextResponse, Tag("text")]
    | Annotated[GenerateDerenderResponse, Tag("derender")],
    Discriminator(output_mode_or_tokens),
]
GenerateStreamResponse: TypeAlias = Annotated[
    Annotated[GenerateTokensStreamResponse, Tag("tokens")]
    | Annotated[GenerateTextStreamResponse, Tag("text")]
    | Annotated[GenerateDerenderStreamResponse, Tag("derender")],
    Discriminator(output_mode_or_tokens),
]


class AbortRequestsRequest(BaseModel):
    """Request for the /inference/v1/abort_requests endpoint."""

    request_ids: str | list[str]


class DerenderChatRequest(BaseModel):
    """Request for the /v1/chat/completions/derender endpoint (non-streaming).

    Wraps a complete GenerateResponse and caller supplied metadata needed to
    produce a fully formed ChatCompletionResponse without a GPU.
    """

    # --8<-- [start:derender-chat-request]
    stream: Literal[False] = False

    model: str | None = None
    """Served model name. Defaults to the server's served model name."""

    generate_response: GenerateTokensResponse
    """The complete token-in / token-out engine response to derender.

    Only `output_mode="tokens"` responses are accepted. Other modes are
    already detokenized and re-decoding their `token_ids` would undo the
    engine's stop string truncation.
    """

    prompt_tokens: int | None = None
    """Prompt token count for usage. If omitted, falls back to
    `generate_response.usage.prompt_tokens`, then to 0.
    """

    prompt_token_ids: list[NonNegativeInt] | None = None
    """Prompt token IDs (`GenerateRequest.token_ids` from /render). Seeds
    detokenization from the prompt tail so the first output token keeps its
    leading space on SentencePiece tokenizers. Falls back to
    `generate_response.prompt_token_ids`, then to unseeded decoding.

    With a tool or reasoning parser configured, the parser also reads these
    IDs when `generate_response.prompt_token_ids` is unset, so send the full
    list: parsers look back to the last reasoning marker, which can be
    anywhere in the prompt. Without a parser, only the last few IDs are
    read, so a suffix is enough.
    """

    chat_request: ChatCompletionRequest | None = None
    """The original (post-adjust_request) ChatCompletionRequest from /render.

    Required by the parsing so that tool/reasoning parsers can receive the full
    request context they expect (request.tools, request.tool_choice,
    request._grammar_from_parser, etc.).
    """
    # --8<-- [end:derender-chat-request]


class DerenderCompletionRequest(BaseModel):
    """Request for the /v1/completions/derender endpoint (non-streaming).

    Parallel to DerenderChatRequest but handles the multi-prompt completions
    case: one GenerateResponse per prompt, mirroring the list[GenerateRequest]
    returned by /v1/completions/render.
    """

    # --8<-- [start:derender-completion-request]
    stream: Literal[False] = False

    model: str | None = None
    """Served model name. Defaults to the server's served model name."""

    generate_responses: list[GenerateTokensResponse]
    """One `output_mode="tokens"` response per prompt, parallel to the
    list[GenerateRequest] returned by /v1/completions/render."""

    prompt_tokens: list[int] | None = None
    """One prompt token count per response. If omitted, each falls back to
    that response's `usage.prompt_tokens`, then to 0.

    If provided, len(prompt_tokens) must equal len(generate_responses).
    """

    prompt_token_ids: list[list[NonNegativeInt] | None] | None = None
    """One prompt token ID list per response, used to seed detokenization.
    See `DerenderChatRequest.prompt_token_ids`.

    If provided, len(prompt_token_ids) must equal len(generate_responses).
    A `None` entry falls back to `generate_responses[i].prompt_token_ids`.
    """

    completion_request: CompletionRequest | None = None
    """The original (post-adjust_request) CompletionRequest from /render.

    Mirrors chat_request on DerenderChatRequest. Required by the parsing
    so parsers receive the full request context.
    """
    # --8<-- [end:derender-completion-request]

    @model_validator(mode="after")
    def _validate_prompt_tokens_length(self) -> "DerenderCompletionRequest":
        if self.prompt_tokens is not None and len(self.prompt_tokens) != len(
            self.generate_responses
        ):
            raise ValueError(
                f"prompt_tokens length ({len(self.prompt_tokens)}) must equal "
                f"generate_responses length ({len(self.generate_responses)})"
            )
        if self.prompt_token_ids is not None and len(self.prompt_token_ids) != len(
            self.generate_responses
        ):
            raise ValueError(
                f"prompt_token_ids length ({len(self.prompt_token_ids)}) must "
                f"equal generate_responses length ({len(self.generate_responses)})"
            )
        return self


class DerenderStreamState(BaseModel):
    """Per sequence state for stateless streaming derender.

    The client carries this between successive per chunk HTTP calls to the
    streaming derender endpoint. All fields are plain JSON serializable data.
    No opaque tokenizer or parser internals are stored here.

    Two separate sets of fields support two different streaming modes:

    - For plain streaming (no parser configured including the completions path):
      `prev_token_ids`, `prefix_offset` and `read_offset` maintain a bounded incremental
      decoding window. This requires O(window) transport and O(delta) computation
      per chunk.
    - For parser enabled chat streaming: `output_token_ids`, `output_chunk_lens`,
      `tools_streamed` and `last_tool_call_ids` are used to replay `parse_delta()`
      from scratch on every chunk because parser state cannot be serialized. This
      incurs O(n) transport per chunk (O(n²) per generation) and O(n²)
      `parse_delta()` calls per generation. Since many parsers re-scan the
      entire accumulated text on each invocation, `parse_delta()` itself is
      O(n) yielding a true worst case compute cost of O(n³) per generation.
      No caching is performed. Work is bounded by `max_model_len`.
      See `OnlineDerenderer._derender_chat_stream_parsed`.

    The detokenization strategy carries the incremental decode offsets
    directly rather than re-sending the whole token history each chunk.
    `detokenize_incrementally` only ever reads the trailing token window
    from `prefix_offset`, so we carry just that tail, as ids because pieces may
    be raw bytes, plus the two offsets. Each chunk resumes exactly where the
    last one stopped, including any partially processed multi-byte character
    (tracked by `read_offset`), then trims and rebases the window so it never
    grows with generation length.

    Performance:
    - Compute per chunk is O(delta). One `detokenize_incrementally` call per
      new token, independent of how many tokens preceded it.
    - Transport per chunk is O(window). The carried tail is bounded by the
      incremental detokenization offset, so cumulative bytes over the wire are
      O(n) rather than the O(n^2) a full history round trip would incur.
    """

    prev_token_ids: list[NonNegativeInt] = Field(default_factory=list)
    """Trailing decode window. Token ids from `prefix_offset` onward, excluding
    ids that `skip_special_tokens` drops.

    Bounded, trimmed and rebased each chunk to the tail
    `detokenize_incrementally` still reads, so it does not grow with the
    number of chunks.
    """

    prefix_offset: int = Field(default=0, ge=0)
    """Prefix offset into `prev_token_ids` for incremental detokenization."""

    read_offset: int = Field(default=0, ge=0)
    """Read offset into `prev_token_ids` for incremental detokenization."""

    @field_validator("prev_token_ids")
    @classmethod
    def _bound_prev_token_ids(cls, v: list[int]) -> list[int]:
        # INITIAL_INCREMENTAL_DETOKENIZATION_OFFSET is small (5) and the trimmed
        # window is O(offset). A generous limit rejects unusually large or malformed
        # payloads without restricting legitimate multi-byte sequences.
        limit = 1024
        if len(v) > limit:
            raise ValueError(
                f"prev_token_ids length ({len(v)}) exceeds maximum ({limit})"
            )
        return v

    role_sent: bool = False
    """True once the initial role delta (and any `echo` text) has been emitted.

    Prevents re-emitting the role on subsequent chunks even when the detok
    window is transiently empty (e.g. usage only final chunk).
    """

    logprob_context_token_ids: list[int] = Field(default_factory=list, max_length=4)
    """Trailing sampled token IDs carried across chunks so byte-fallback
    (U+FFFD) correction during logprob placeholder resolution has context
    at chunk boundaries. Bounded to the 4-token window that
    `_correct_decoded_token` reads."""

    logprob_text_offset: int = Field(default=0, ge=0)
    """Cumulative length of reported logprob tokens, including special tokens.
    Seeds `text_offset` for completion
    streaming logprobs so offsets stay absolute across chunks, mirroring
    `initial_text_offset` in the generate streaming path."""

    output_token_ids: list[int] = Field(default_factory=list)
    """All output tokens seen so far. Parser path only.

    Replay buffer: each chunk rebuilds a fresh parser and replays every
    token in here through `parse_delta` (discarding the result) before
    processing the current chunk's tokens since parser internal state
    cannot be serialized into this stateless model. Unavoidably O(n)
    bounded by `max_model_len` (enforced server side, not by a field
    validator here since the bound is model dependent).
    """

    output_chunk_lens: list[Annotated[int, Field(gt=0)]] = Field(default_factory=list)
    """Token count of each chunk in `output_token_ids`. Parser path only.

    Replay uses these to reproduce the original `parse_delta` call
    boundaries. Must sum to `len(output_token_ids)`.
    """

    @model_validator(mode="after")
    def _validate_output_chunk_lens(self) -> "DerenderStreamState":
        total = sum(self.output_chunk_lens)
        if total != len(self.output_token_ids):
            raise ValueError(
                f"output_chunk_lens must sum to len(output_token_ids) "
                f"(got sum={total}, len(output_token_ids)="
                f"{len(self.output_token_ids)})"
            )
        return self

    tools_streamed: bool = False
    """True once a tool call delta has been emitted. Parser path only.

    Drives the `finish_reason` -> `"tool_calls"` rewrite on the final
    chunk mirroring the generate streaming path.
    """

    last_tool_call_ids: list[str] = Field(default_factory=list)
    """Stable tool call IDs, assigned once when each call first appears.

    Indexed by tool call index. Parser path only. Prevents ID regeneration
    when replay reprocesses a tool call that already has a pinned ID.
    """


class DerenderChatStreamRequest(BaseModel):
    """One chunk streaming derender request for /v1/chat/completions/derender.

    The client sends one request per SSE chunk received from
    `/inference/v1/generate`.  Each request carries the generate chunk
    plus the `stream_state` returned by the previous call (`None` on the
    first call).  The response contains the derendered chunk and the updated
    state to be passed to the next call.

    This implements stateless no server side session. All mutable state lives in
    the client carried `stream_state`.
    """

    # --8<-- [start:derender-chat-stream-request]
    stream: Literal[True]

    model: str | None = None
    generate_chunk: GenerateTokensStreamResponse
    """One `output_mode="tokens"` SSE chunk from `/inference/v1/generate`
    (`stream=True`)."""

    stream_state: DerenderStreamState | None = None
    """Client carried detok state from the previous call. `None` on first."""

    prompt_tokens: int | None = None
    """Prompt token count for usage. Forwarded from the render step."""

    prompt_token_ids: list[NonNegativeInt] | None = None
    """Prompt token IDs. Required by the parser path's `parse_delta` to
    settle its initial reasoning state (e.g. chat templates that pre-open
    `<think>`). `prompt_tokens` is a usage count and cannot serve this
    purpose. Sourced from `GenerateRequest.token_ids` at the render step.

    Rejected with a 400 (by `ServingDerender`) when a tool or reasoning
    parser is configured and this is omitted. Without it, `parse_delta`
    cannot tell whether the prompt left reasoning open and would silently
    misclassify reasoning content as plain content. On all paths it also
    seeds detokenization on the first chunk, falling back to
    `generate_chunk.prompt_token_ids` when omitted (see
    `DerenderChatRequest.prompt_token_ids`).

    With a parser configured, send the full list. Parsers look back to the
    last reasoning marker which can be anywhere in the prompt, so a suffix
    can flip the initial reasoning state. Without a parser, a suffix is
    enough.
    """

    chat_request: ChatCompletionRequest | None = None
    """The original (post adjust_request) ChatCompletionRequest from /render."""
    # --8<-- [end:derender-chat-stream-request]


class DerenderCompletionStreamRequest(BaseModel):
    """One chunk streaming derender request for /v1/completions/derender.

    Parallel to `DerenderChatStreamRequest` for the completions endpoint.
    Each call processes one SSE chunk (one output sequence's delta) and
    returns the derendered chunk plus updated state.
    """

    # --8<-- [start:derender-completion-stream-request]
    stream: Literal[True]

    model: str | None = None
    generate_chunk: GenerateTokensStreamResponse
    """One `output_mode="tokens"` SSE chunk from `/inference/v1/generate`."""

    stream_state: DerenderStreamState | None = None
    """Client-carried detok state. `None` on the first call."""

    prompt_tokens: int | None = None
    """Prompt token count for usage."""

    prompt_token_ids: list[NonNegativeInt] | None = None
    """Prompt token IDs, used on the first chunk to seed detokenization.
    Falls back to `generate_chunk.prompt_token_ids`. See
    `DerenderChatRequest.prompt_token_ids`.
    """

    completion_request: CompletionRequest | None = None
    """The original (post adjust_request) CompletionRequest from /render."""
    # --8<-- [end:derender-completion-stream-request]


class DerenderChatStreamResponse(BaseModel):
    """Response for one streaming chat derender chunk.

    Pairs the derendered SSE chunk with the updated client carried state to
    pass to the next call.
    """

    chunk: ChatCompletionStreamResponse
    stream_state: DerenderStreamState


class DerenderCompletionStreamResponse(BaseModel):
    """Response for one streaming completions derender chunk.

    Parallel to `DerenderChatStreamResponse` for the completions endpoint.
    """

    chunk: CompletionStreamResponse
    stream_state: DerenderStreamState


# Determines the type by checking the `stream` field's literal value. A body without
# `stream` validates as the non-streaming member
# (`stream` defaults to `False` there), so FastAPI can validate and dispatch both
# shapes on a single path.
DerenderChatRequestUnion: TypeAlias = DerenderChatRequest | DerenderChatStreamRequest
DerenderCompletionRequestUnion: TypeAlias = (
    DerenderCompletionRequest | DerenderCompletionStreamRequest
)
