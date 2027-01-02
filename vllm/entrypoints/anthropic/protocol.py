# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Pydantic models for Anthropic API protocol."""

import time
from http import HTTPStatus
from typing import Annotated, Any, Literal

from pydantic import BaseModel, Field, TypeAdapter, field_validator, model_validator

import vllm.envs as envs
from vllm.entrypoints.generate.base.protocol import (
    MMPayload,
    resolve_return_mm_kwargs_alias,
)

_INT64_MAX = 2**63 - 1


class AnthropicError(BaseModel):
    """Error structure for Anthropic API."""

    type: str
    message: str


class AnthropicErrorResponse(BaseModel):
    """Error response structure for Anthropic API."""

    type: Literal["error"] = "error"
    error: AnthropicError


# Anthropic SDKs dispatch on ``error.type``, which must use Anthropic's own
# vocabulary rather than vLLM's internal/Python error class names.
_ANTHROPIC_ERROR_TYPE_BY_STATUS: dict[int, str] = {
    HTTPStatus.BAD_REQUEST.value: "invalid_request_error",
    HTTPStatus.UNAUTHORIZED.value: "authentication_error",
    HTTPStatus.FORBIDDEN.value: "permission_error",
    HTTPStatus.NOT_FOUND.value: "not_found_error",
    HTTPStatus.REQUEST_ENTITY_TOO_LARGE.value: "request_too_large",
    HTTPStatus.TOO_MANY_REQUESTS.value: "rate_limit_error",
    # vLLM reports overload (e.g. QueueOverflowError) as HTTP 503.
    HTTPStatus.SERVICE_UNAVAILABLE.value: "overloaded_error",
}


def translate_error_type(status_code: int) -> str:
    """Translate an HTTP status code to Anthropic's `error.type` vocabulary."""
    error_type = _ANTHROPIC_ERROR_TYPE_BY_STATUS.get(status_code)
    if error_type is not None:
        return error_type
    if status_code >= HTTPStatus.INTERNAL_SERVER_ERROR.value:
        return "api_error"
    return "invalid_request_error"


class AnthropicOutputTokensDetails(BaseModel):
    thinking_tokens: int


class AnthropicUsage(BaseModel):
    """Token usage information."""

    input_tokens: int
    output_tokens: int
    cache_creation_input_tokens: int | None = None
    cache_read_input_tokens: int | None = None
    output_tokens_details: AnthropicOutputTokensDetails | None = None


class AnthropicReferenceText(BaseModel):
    type: Literal["text"]
    text: str


class AnthropicReferenceImage(BaseModel):
    type: Literal["image"]


AnthropicReferencePart = Annotated[
    AnthropicReferenceText | AnthropicReferenceImage, Field(discriminator="type")
]


class AnthropicTextDocumentSource(BaseModel):
    type: Literal["text"]
    data: str


class AnthropicContentDocumentSource(BaseModel):
    type: Literal["content"]
    content: str | list[AnthropicReferencePart]


class AnthropicUnreadableDocumentSource(BaseModel):
    type: Literal["base64", "url", "file"]


class AnthropicDocument(BaseModel):
    type: Literal["document"]
    source: Annotated[
        AnthropicTextDocumentSource
        | AnthropicContentDocumentSource
        | AnthropicUnreadableDocumentSource,
        Field(discriminator="type"),
    ]
    title: str | None = None
    context: str | None = None


class AnthropicSearchResult(BaseModel):
    type: Literal["search_result"]
    source: str
    title: str
    content: list[AnthropicReferenceText]


ANTHROPIC_REFERENCE_BLOCK: TypeAdapter[AnthropicDocument | AnthropicSearchResult] = (
    TypeAdapter(
        Annotated[
            AnthropicDocument | AnthropicSearchResult, Field(discriminator="type")
        ]
    )
)
REFERENCE_BLOCK_TYPES = ("document", "search_result")


class AnthropicContentBlock(BaseModel):
    """Content block in message."""

    type: Literal[
        "text",
        "image",
        "tool_use",
        "tool_result",
        "tool_reference",
        "thinking",
        "redacted_thinking",
        "tool_addition",
        "tool_removal",
        "document",
        "search_result",
    ]
    text: str | None = None
    # For image, document and search_result content
    source: dict[str, Any] | str | None = None
    # For document and search_result content
    title: str | None = None
    context: str | None = None
    # For tool use/result
    id: str | None = None
    tool_use_id: str | None = None
    name: str | None = None
    input: dict[str, Any] | None = None
    content: str | list[dict[str, Any]] | None = None
    is_error: bool | None = None
    # For tool_reference content
    tool_name: str | None = None
    # For thinking content
    thinking: str | None = None
    signature: str | None = None
    # For redacted thinking content (safety-filtered by the API)
    data: str | None = None
    # For tool_addition/tool_removal content
    tool: "AnthropicToolChange | None" = None

    @model_validator(mode="after")
    def validate_reference_blocks(self) -> "AnthropicContentBlock":
        if self.type in REFERENCE_BLOCK_TYPES:
            ANTHROPIC_REFERENCE_BLOCK.validate_python(
                self.model_dump(exclude_none=True)
            )
        elif isinstance(self.source, str):
            raise ValueError(f"{self.type} source must be an object")
        elif self.type == "tool_result" and isinstance(self.content, list):
            for item in self.content:
                if isinstance(item, dict) and item.get("type") in REFERENCE_BLOCK_TYPES:
                    ANTHROPIC_REFERENCE_BLOCK.validate_python(item)
        return self

    @model_validator(mode="after")
    def validate_tool_change(self) -> "AnthropicContentBlock":
        if self.type not in ("tool_addition", "tool_removal"):
            return self
        if self.tool is None:
            raise ValueError(f"tool is required for {self.type} blocks")
        if self.type == "tool_removal" and self.tool.type != "tool_reference":
            raise ValueError("tool_removal only accepts a tool_reference")
        return self


def _reject_tool_changes(content: str | list[AnthropicContentBlock] | None) -> None:
    if content is None or isinstance(content, str):
        return
    for block in content:
        if block.type in ("tool_addition", "tool_removal"):
            raise ValueError(
                f'{block.type} blocks are only allowed in messages with role "system"'
            )


def _reject_reference_blocks(
    content: str | list[AnthropicContentBlock] | None,
) -> None:
    if content is None or isinstance(content, str):
        return
    for block in content:
        if block.type in REFERENCE_BLOCK_TYPES:
            raise ValueError(
                f'{block.type} blocks are only allowed in messages with role "user"'
            )


class AnthropicMessage(BaseModel):
    """Message structure."""

    role: Literal["user", "assistant", "system"]
    content: str | list[AnthropicContentBlock]

    @model_validator(mode="after")
    def validate_tool_change_role(self) -> "AnthropicMessage":
        if self.role != "system":
            _reject_tool_changes(self.content)
        if self.role != "user":
            _reject_reference_blocks(self.content)
        return self


class AnthropicTool(BaseModel):
    """Tool definition."""

    type: Literal["custom"] | None = None
    name: str
    description: str | None = None
    input_schema: dict[str, Any]
    strict: bool | None = None
    defer_loading: bool | None = None

    @model_validator(mode="before")
    @classmethod
    def reject_anthropic_defined_tools(cls, data: Any) -> Any:
        # Anthropic-defined tools (web_search_*, code_execution_*, bash_*,
        # text_editor_*, ...) carry a versioned ``type`` and no input_schema.
        # Reject them by name here, before field validation would report a
        # missing input_schema and point the client at the wrong problem.
        if isinstance(data, dict):
            tool_type = data.get("type")
            if tool_type not in (None, "custom"):
                raise ValueError(
                    f"tool type {tool_type!r} is not supported; only custom "
                    "tools with an input_schema are supported"
                )
        return data

    @field_validator("input_schema")
    @classmethod
    def validate_input_schema(cls, v):
        if not isinstance(v, dict):
            raise ValueError("input_schema must be a dictionary")
        if "type" not in v:
            v["type"] = "object"  # Default to object type
        return v


class AnthropicToolChangeReference(BaseModel):
    """A tool named by a tool_addition or tool_removal block."""

    type: Literal["tool_reference"]
    name: str


class AnthropicToolChangeDefinition(BaseModel):
    """A tool defined by value in a tool_addition block."""

    type: Literal["tool_definition"]
    definition: AnthropicTool


AnthropicToolChange = Annotated[
    AnthropicToolChangeReference | AnthropicToolChangeDefinition,
    Field(discriminator="type"),
]


class AnthropicToolChoice(BaseModel):
    """Tool Choice definition."""

    type: Literal["auto", "any", "tool", "none"]
    name: str | None = None
    disable_parallel_tool_use: bool | None = None

    @model_validator(mode="after")
    def validate_name_required_for_tool(self) -> "AnthropicToolChoice":
        if self.type == "tool" and not self.name:
            raise ValueError("tool_choice.name is required when type is 'tool'")
        return self


class AnthropicJsonOutputFormat(BaseModel):
    """JSON output format configuration."""

    json_schema: dict[str, Any] | None = Field(default=None, alias="schema")
    type: Literal["json_schema"] = "json_schema"


AnthropicEffort = Literal["low", "medium", "high", "xhigh", "max"]
# reasoning_effort sent to the chat template when upfront thinking is disabled.
AnthropicDisabledThinkingEffort = Literal["none", AnthropicEffort]
AnthropicDisabledThinkingEffortOption = Literal["auto", AnthropicDisabledThinkingEffort]
AnthropicThinkingDisplay = Literal["summarized", "omitted", "updates"]


class AnthropicOutputConfig(BaseModel):
    """Configuration options for the model's output, such as the output format."""

    effort: AnthropicEffort | None = None
    format: AnthropicJsonOutputFormat | None = None


class AnthropicThinkingConfigEnabled(BaseModel):
    """Extended thinking with a fixed token budget.

    `display` is accepted but ignored: reasoning is always returned.
    """

    type: Literal["enabled"]
    budget_tokens: int = Field(ge=1024)
    display: AnthropicThinkingDisplay | None = None


class AnthropicThinkingConfigDisabled(BaseModel):
    type: Literal["disabled"]


class AnthropicThinkingConfigAdaptive(BaseModel):
    """Extended thinking whose depth the model chooses.

    `display` is accepted but ignored: reasoning is always returned.
    """

    type: Literal["adaptive"]
    display: AnthropicThinkingDisplay | None = None


class AnthropicThinkingConfigBetweenTools(BaseModel):
    """Thinking that is off up front but may resume between tool calls.

    vLLM maps this to disabled thinking. It cannot force a model to emit
    progress notes between tool calls; any reasoning the model emits is still
    returned as thinking blocks.
    """

    type: Literal["between_tools"]


AnthropicThinkingConfig = Annotated[
    AnthropicThinkingConfigEnabled
    | AnthropicThinkingConfigDisabled
    | AnthropicThinkingConfigAdaptive
    | AnthropicThinkingConfigBetweenTools,
    Field(discriminator="type"),
]


class _AnthropicChatTemplateRequest(BaseModel):
    chat_template_kwargs: dict[str, Any] | None = Field(
        default=None,
        description="Additional arguments for the server's chat template.",
    )

    @model_validator(mode="before")
    @classmethod
    def reject_template_override(cls, data: Any) -> Any:
        from vllm.renderers.chat_utils.chat_template import has_request_chat_template

        if not isinstance(data, dict):
            return data
        kwargs = data.get("chat_template_kwargs")
        if has_request_chat_template(
            data.get("chat_template"), kwargs if isinstance(kwargs, dict) else None
        ):
            raise ValueError(
                "This endpoint does not support chat_template overrides. "
                "Configure the server with --chat-template instead."
            )
        return data


class AnthropicMessagesRequest(_AnthropicChatTemplateRequest):
    """Anthropic Messages API request."""

    model: str
    messages: list[AnthropicMessage]
    max_tokens: int
    metadata: dict[str, Any] | None = None
    output_config: AnthropicOutputConfig | None = None
    thinking: AnthropicThinkingConfig | None = None
    stop_sequences: (
        Annotated[list[str], Field(max_length=envs.VLLM_MAX_STOP_STRINGS)] | None
    ) = None
    stream: bool | None = False
    system: str | list[AnthropicContentBlock] | None = None
    temperature: float | None = None
    tool_choice: AnthropicToolChoice | None = None
    tools: list[AnthropicTool] | None = None
    top_k: int | None = Field(None, le=_INT64_MAX)
    top_p: float | None = None

    # vLLM-specific fields that are not in Anthropic spec
    mm_payload: MMPayload = Field(
        default="tensors",
        description=(
            "What the render response's `features` carry for multimodal "
            "items. 'tensors' serializes the processed tensors into "
            "`kwargs_data` and `mm_metadata`. 'metadata' sets `kwargs_data` to "
            "null and keeps `mm_metadata` for prefill with "
            "`ec_transfer_params`. 'none' sets both to null for callers that "
            "need only the token layout and item hashes, such as cache-aware "
            "routers. `mm_metadata` is null if any modality has no metadata, "
            "which 'metadata' rejects. Do not send a 'none' response to "
            "`/inference/v1/generate` which reads a null `kwargs_data` as "
            "every item being cached. Only supported on the render endpoints. "
            "Ignored on regular generation endpoints."
        ),
    )
    return_mm_kwargs: bool | None = Field(
        default=None,
        deprecated="return_mm_kwargs is deprecated in favor of the mm_payload field",
        description=(
            "Deprecated alias: false is the same as `mm_payload='none'`. "
            "Ignored when `mm_payload` is set."
        ),
    )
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
    watermarking: bool | None = Field(
        default=None,
        description=(
            "Whether to apply the engine's configured watermark to this request."
        ),
    )
    min_tokens: int = Field(
        default=0,
        description=(
            "Minimum number of tokens to generate before EOS or a stop "
            "sequence can end the response."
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
    vllm_xargs: dict[str, str | int | float | list[str | int | float]] | None = Field(
        default=None,
        description=(
            "Additional request parameters with (list of) string or "
            "numeric values, used by custom extensions."
        ),
    )

    @field_validator("model")
    @classmethod
    def validate_model(cls, v):
        if not v:
            raise ValueError("Model is required")
        return v

    @field_validator("max_tokens")
    @classmethod
    def validate_max_tokens(cls, v):
        if v == 0:
            raise ValueError(
                "max_tokens=0 (prompt-cache pre-warming) is not supported: "
                "vLLM samples at least one token per request, so use "
                "max_tokens=1 to warm the cache"
            )
        if v < 0:
            raise ValueError("max_tokens must be positive")
        return v

    @field_validator("system")
    @classmethod
    def validate_system(cls, v):
        _reject_tool_changes(v)
        _reject_reference_blocks(v)
        return v

    @model_validator(mode="before")
    @classmethod
    def apply_return_mm_kwargs_alias(cls, data: Any) -> Any:
        return resolve_return_mm_kwargs_alias(data)

    @model_validator(mode="after")
    def validate_thinking_budget(self) -> "AnthropicMessagesRequest":
        # P/D prefill legs are sent with max_tokens=1 and never decode; the
        # decode leg carries the client's max_tokens and is still checked.
        if self.kv_transfer_params and self.kv_transfer_params.get("do_remote_decode"):
            return self
        if (
            isinstance(self.thinking, AnthropicThinkingConfigEnabled)
            and self.thinking.budget_tokens >= self.max_tokens
        ):
            raise ValueError("thinking.budget_tokens must be less than max_tokens")
        return self


class AnthropicDelta(BaseModel):
    """Delta for streaming responses."""

    type: (
        Literal["text_delta", "input_json_delta", "thinking_delta", "signature_delta"]
        | None
    ) = None
    text: str | None = None
    thinking: str | None = None
    partial_json: str | None = None
    signature: str | None = None

    # Message delta
    stop_reason: (
        Literal["end_turn", "max_tokens", "stop_sequence", "tool_use"] | None
    ) = None
    stop_sequence: str | None = None


class AnthropicStreamEvent(BaseModel):
    """Streaming event."""

    type: Literal[
        "message_start",
        "message_delta",
        "message_stop",
        "content_block_start",
        "content_block_delta",
        "content_block_stop",
        "ping",
        "error",
    ]
    message: "AnthropicMessagesResponse | None" = None
    delta: AnthropicDelta | None = None
    content_block: AnthropicContentBlock | None = None
    index: int | None = None
    error: AnthropicError | None = None
    usage: AnthropicUsage | None = None


class AnthropicMessagesResponse(BaseModel):
    """Anthropic Messages API response."""

    id: str
    type: Literal["message"] = "message"
    role: Literal["assistant"] = "assistant"
    content: list[AnthropicContentBlock]
    model: str
    stop_reason: (
        Literal["end_turn", "max_tokens", "stop_sequence", "tool_use"] | None
    ) = None
    stop_sequence: str | None = None
    usage: AnthropicUsage | None = None

    # vLLM-specific fields that are not in Anthropic spec
    kv_transfer_params: dict[str, Any] | None = Field(
        default=None, description="KVTransfer parameters."
    )
    ec_transfer_params: dict[str, Any] | None = Field(
        default=None, description="ECTransfer parameters."
    )

    def model_post_init(self, __context):
        if not self.id:
            self.id = f"msg_{int(time.time() * 1000)}"


class AnthropicContextManagement(BaseModel):
    """Context management information for token counting."""

    original_input_tokens: int


class AnthropicCountTokensRequest(_AnthropicChatTemplateRequest):
    """Anthropic messages.count_tokens request."""

    model: str
    messages: list[AnthropicMessage]
    output_config: AnthropicOutputConfig | None = None
    system: str | list[AnthropicContentBlock] | None = None
    thinking: AnthropicThinkingConfig | None = None
    tool_choice: AnthropicToolChoice | None = None
    tools: list[AnthropicTool] | None = None

    @field_validator("model")
    @classmethod
    def validate_model(cls, v):
        if not v:
            raise ValueError("Model is required")
        return v

    @field_validator("system")
    @classmethod
    def validate_system(cls, v):
        _reject_tool_changes(v)
        _reject_reference_blocks(v)
        return v


class AnthropicCountTokensResponse(BaseModel):
    """Anthropic messages.count_tokens response."""

    input_tokens: int
    context_management: AnthropicContextManagement | None = None
