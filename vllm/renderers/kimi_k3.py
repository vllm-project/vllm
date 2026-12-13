# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
from dataclasses import replace
from functools import cached_property
from typing import Any, cast

from openai.types.chat import ChatCompletionFunctionToolParam
from transformers import PreTrainedTokenizerBase

from vllm.config import VllmConfig
from vllm.exceptions import VLLMValidationError
from vllm.inputs import TextPrompt, TokensPrompt
from vllm.renderers.chat_utils import (
    ChatCompletionMessageParam,
    ConversationMessage,
)
from vllm.renderers.chat_utils.chat_message import (
    TEXT_PART_TYPES,
    parse_chat_message_content_mm_part,
)
from vllm.tokenizers.hf import HfTokenizer, ThreadSafeHFTokenizerMixin
from vllm.transformers_utils.processors.kimi_k3 import (
    KIMI_K3_VIDEO_PLACEHOLDER,
    encode_k3_text_prompt,
)
from vllm.utils.async_utils import make_async

from .base import HF_SERVER_OWNED_CHAT_TEMPLATE_KWARGS
from .hf import BaseHfRenderer
from .inputs import DictPrompt
from .inputs.preprocess import parse_dec_only_prompt
from .params import ChatParams, TokenizeParams

# Keep the original image mode (including the alpha channel) for K3 instead of
# flattening images onto a background color. Server-level (--media-io-kwargs)
# and request-level media_io_kwargs still take precedence over this default.
_K3_MEDIA_IO_DEFAULTS: dict[str, dict[str, Any]] = {"image": {"image_mode": None}}
_K3_THINKING_EFFORTS = ("low", "high", "max")
_K31_THINKING_EFFORTS = ("low", "medium", "high", "max")


def _merge_k3_media_io_kwargs(
    defaults: dict[str, dict[str, Any]],
    overrides: dict[str, dict[str, Any]] | None,
) -> dict[str, dict[str, Any]]:
    overrides = overrides or {}
    merged = {
        modality: {**defaults.get(modality, {}), **overrides.get(modality, {})}
        for modality in defaults.keys() | overrides.keys()
    }
    if video := defaults.get("video"):
        # The frame plan is owned by the checkpoint, not the server or a request.
        merged["video"]["video_backend"] = video["video_backend"]
        merged["video"]["media_proc_cfg"] = video["media_proc_cfg"]
    return merged


def _dump_k3_template_value(value: Any) -> Any:
    model_dump = getattr(value, "model_dump", None)
    if callable(model_dump):
        return model_dump(mode="json", exclude_none=True)

    to_dict = getattr(value, "to_dict", None)
    if callable(to_dict):
        return to_dict()

    return value


def _apply_k3_thinking_kwargs(
    kwargs: dict[str, Any], thinking_efforts: tuple[str, ...]
) -> None:
    if (enable_thinking := kwargs.pop("enable_thinking", None)) is not None:
        kwargs.setdefault("thinking", enable_thinking)

    reasoning_effort = kwargs.pop("reasoning_effort", None)
    if reasoning_effort == "none":
        kwargs.setdefault("thinking", False)
    elif reasoning_effort is not None:
        kwargs.setdefault("thinking_effort", reasoning_effort)

    thinking_effort = kwargs.get("thinking_effort")
    if thinking_effort is not None and thinking_effort not in thinking_efforts:
        supported = ", ".join(thinking_efforts)
        raise VLLMValidationError(
            f"This model supports thinking_effort values: {supported}",
            parameter="thinking_effort",
            value=thinking_effort,
        )


def _k3_text_parts(content: list[Any]) -> list[dict[str, str]] | None:
    """Text parts as parsing reads them, or None if `content` has others."""
    parts = []
    for part in content:
        if isinstance(part, str):
            parts.append({"type": "text", "text": part})
            continue
        part_type, text = parse_chat_message_content_mm_part(part)
        if part_type not in TEXT_PART_TYPES:
            return None
        if text is not None:
            parts.append({"type": "text", "text": cast(str, text)})
    return parts


def _drop_k3_tool_nulls(tools: list[Any]) -> list[Any]:
    """Drop `None` fields of each tool and of its function.

    `model_dump()` keeps them, and the encoder would render a missing
    description as `"description": null`. `parameters` is left as sent.
    """
    cleaned = []
    for tool in tools:
        if not isinstance(tool, dict):
            cleaned.append(tool)
            continue
        tool = {k: v for k, v in tool.items() if v is not None}
        function = tool.get("function")
        if isinstance(function, dict):
            tool["function"] = {k: v for k, v in function.items() if v is not None}
        cleaned.append(tool)
    return cleaned


def _keep_k3_message_tools(
    messages: list[ChatCompletionMessageParam],
    conversation: list[ConversationMessage],
) -> None:
    """Keep dynamic tools declared on system or developer messages.

    Parsing keeps a message's `tools` only for role "developer"; K3 declares
    dynamic tools on "system" messages too, and its encoder renders them.
    """
    for request_message, message in zip(messages, conversation, strict=True):
        if message["role"] not in ("system", "developer"):
            continue
        tools = request_message.get("tools")
        if isinstance(tools, list):
            message["tools"] = cast("list[ChatCompletionFunctionToolParam]", tools)


def _prepare_k3_conversation(
    messages: list[ChatCompletionMessageParam],
    conversation: list[ConversationMessage],
    tool_attrs: dict[int, tuple[str, int]],
) -> None:
    """Restore K3's content parts and add the encoder's private tool attributes.

    The encoder renders and tokenizes each part in order with no separator.
    Parsing joins the text parts of a tool message with newlines, so those are
    taken from the request instead. The encoder has no video part, so a video
    becomes a text part holding its placeholder.
    """
    for request_message, message in zip(messages, conversation, strict=True):
        content = message.get("content")
        request_content = request_message.get("content")
        if (
            message["role"] == "tool"
            and isinstance(content, str)
            and isinstance(request_content, list)
        ):
            message["content"] = _k3_text_parts(request_content) or content
        elif isinstance(content, list):
            message["content"] = [  # type: ignore[typeddict-item]
                {"type": "text", "text": part["name"]}
                if part["type"] == "tool_reference"
                else {"type": "text", "text": KIMI_K3_VIDEO_PLACEHOLDER}
                if part["type"] == "video"
                else part
                for part in content
            ]

    for index, (name, call_index) in tool_attrs.items():
        tool_message = cast(dict[str, Any], conversation[index])
        tool_message["tool"] = name
        tool_message["index"] = call_index


def _order_k3_tool_messages(
    messages: list[ChatCompletionMessageParam],
) -> tuple[list[ChatCompletionMessageParam], dict[int, tuple[str, int]]]:
    """Order messages before the media tracker binds images and UUIDs to slots.

    Supports matching by `tool_call_id` or by the synthetic
    `"{tool}:{zero_based_index}"` alias. When any tool message in a
    block cannot be resolved, the whole block is left in its original
    order (graceful fallback).

    Private XTML attributes are added to the parsed messages, so unresolved
    calls cannot acquire them from arbitrary request fields.
    """
    ordered: list[ChatCompletionMessageParam] = []
    tool_attrs: dict[int, tuple[str, int]] = {}
    i = 0

    while i < len(messages):
        message = messages[i]
        ordered.append(message)
        i += 1

        if message.get("role") != "assistant":
            continue

        tool_calls = message.get("tool_calls")
        if not tool_calls:
            continue

        # OpenAI permits an iterable here. Parsing must see the calls too.
        if not isinstance(tool_calls, list):
            tool_calls = list(tool_calls)
            ordered[-1] = cast(
                ChatCompletionMessageParam, {**message, "tool_calls": tool_calls}
            )

        # Build the lookup table from the assistant's tool_calls.
        targets_by_id: dict[str, tuple[int, str]] = {}
        for position, tool_call in enumerate(tool_calls):
            if not isinstance(tool_call, dict):
                continue  # The common chat parser validates malformed calls.
            function = tool_call.get("function")
            if not isinstance(function, dict):
                continue
            name = function.get("name")
            if not isinstance(name, str) or not name:
                continue

            call_target = (position, name)
            aliases = [f"{name}:{position}"]
            if tool_call_id := tool_call.get("id"):
                aliases.insert(0, str(tool_call_id))
            for alias in aliases:
                targets_by_id.setdefault(alias, call_target)

        # Collect consecutive tool messages.
        block_start = i
        while i < len(messages) and messages[i].get("role") == "tool":
            i += 1
        if i == block_start:
            continue

        # Try to resolve every tool message in the block.
        resolved: list[tuple[int, str, ChatCompletionMessageParam]] = []
        for tool_message in messages[block_start:i]:
            tool_call_id = tool_message.get("tool_call_id")
            resolved_target = (
                targets_by_id.get(str(tool_call_id))
                if tool_call_id is not None
                else None
            )
            if resolved_target is None:
                ordered.extend(messages[block_start:i])
                break

            position, name = resolved_target
            resolved.append((position, name, tool_message))
        else:
            for position, name, item in sorted(resolved, key=lambda entry: entry[0]):
                tool_attrs[len(ordered)] = (name, position + 1)
                ordered.append(item)

    return ordered, tool_attrs


class KimiK3Renderer(BaseHfRenderer[HfTokenizer]):
    """Render chat prompts with Kimi K3's Python XTML encoding.

    K3 ships no Jinja chat template; its tokenizer renders messages through
    `encoding_k3` instead. We tokenize eagerly so the structural markers keep
    their special-token ids while user- and tool-supplied text stays ordinary.
    """

    _server_owned_chat_template_kwargs = HF_SERVER_OWNED_CHAT_TEMPLATE_KWARGS

    def __init__(self, config: VllmConfig, tokenizer: HfTokenizer | None) -> None:
        super().__init__(config, tokenizer)

        self._thinking_efforts = (
            _K31_THINKING_EFFORTS
            if self.model_config.hf_config.model_type == "kimi_k31"
            else _K3_THINKING_EFFORTS
        )
        self._apply_chat_template_async = make_async(
            self._apply_chat_template, executor=self._executor
        )

    def continues_chat_message(
        self, messages: list[ChatCompletionMessageParam], params: ChatParams
    ) -> bool:
        # XTML closes the last message before optionally opening an assistant turn.
        return False

    @cached_property
    def _k3_media_io_defaults(self) -> dict[str, dict[str, Any]]:
        get_kwargs = getattr(
            getattr(self.mm_processor, "info", None), "get_video_loader_kwargs", None
        )
        if get_kwargs is None or not (video := get_kwargs()):
            return _K3_MEDIA_IO_DEFAULTS
        return {**_K3_MEDIA_IO_DEFAULTS, "video": video}

    def _get_default_media_io_kwargs(self) -> dict[str, dict[str, Any]] | None:
        return _merge_k3_media_io_kwargs(
            self._k3_media_io_defaults, super()._get_default_media_io_kwargs()
        )

    def _with_k3_media_io_defaults(self, params: ChatParams) -> ChatParams:
        return replace(
            params,
            media_io_kwargs=_merge_k3_media_io_kwargs(
                self._k3_media_io_defaults, params.media_io_kwargs
            ),
        )

    def _apply_chat_template(
        self,
        conversation: list[ConversationMessage],
        params: ChatParams,
    ) -> list[int]:
        tokenizer = self.get_tokenizer()
        tokenizer_cls: type[PreTrainedTokenizerBase] = type(tokenizer)
        if issubclass(tokenizer_cls, ThreadSafeHFTokenizerMixin):
            # The pool overrides apply_chat_template to route calls to its
            # copies; check the class it wraps.
            tokenizer_cls = cast(
                type[PreTrainedTokenizerBase], tokenizer_cls.__bases__[0]
            )
        if (
            tokenizer_cls.apply_chat_template
            is PreTrainedTokenizerBase.apply_chat_template
        ):
            raise VLLMValidationError(
                "The kimi_k3 tokenizer mode requires native chat encoding.",
                parameter="tokenizer_mode",
            )

        # Tokenize eagerly: K3 encodes structural markers as special tokens and
        # user/tool text as ordinary tokens, so we cannot defer to a plain
        # re-tokenization of the rendered string downstream.
        kwargs = params.get_apply_chat_template_kwargs()
        if kwargs.get("tools"):
            kwargs["tools"] = _drop_k3_tool_nulls(kwargs["tools"])
        _apply_k3_thinking_kwargs(kwargs, self._thinking_efforts)
        if params.tool_choice not in (None, "auto"):
            kwargs["tool_choice"] = _dump_k3_template_value(params.tool_choice)
        if params.response_format is not None:
            kwargs["response_format"] = _dump_k3_template_value(params.response_format)
        kwargs["tokenize"] = True
        try:
            return tokenizer.apply_chat_template(conversation, **kwargs)
        except AssertionError as e:
            # The checkpoint's encoder asserts on request values it rejects.
            raise VLLMValidationError(str(e)) from e

    def _tokenize_prompt(
        self,
        prompt: TextPrompt,
        params: TokenizeParams,
    ) -> TokensPrompt:
        if not (prompt.get("multi_modal_data") or prompt.get("multi_modal_uuids")):
            return super()._tokenize_prompt(prompt, params)

        # Truncation is applied to the token ids after tokenization.
        token_ids = encode_k3_text_prompt(
            self.get_tokenizer(),
            prompt["prompt"],
            self.model_config.hf_config.image_placeholder,
            add_special_tokens=params.add_special_tokens,
        )
        return self._build_tokens_prompt(token_ids, prompt)

    def render_messages(
        self,
        messages: list[ChatCompletionMessageParam],
        params: ChatParams,
    ) -> tuple[list[ConversationMessage], DictPrompt]:
        messages, tool_attrs = _order_k3_tool_messages(messages)
        conversation, mm_data, mm_uuids = self._parse_chat_messages(
            messages, self._with_k3_media_io_defaults(params), content_format="openai"
        )

        _prepare_k3_conversation(messages, conversation, tool_attrs)
        _keep_k3_message_tools(messages, conversation)
        prompt = parse_dec_only_prompt(self._apply_chat_template(conversation, params))
        if mm_data is not None:
            prompt["multi_modal_data"] = mm_data
        if mm_uuids is not None:
            prompt["multi_modal_uuids"] = mm_uuids

        return conversation, prompt

    async def render_messages_async(
        self,
        messages: list[ChatCompletionMessageParam],
        params: ChatParams,
    ) -> tuple[list[ConversationMessage], DictPrompt]:
        messages, tool_attrs = _order_k3_tool_messages(messages)
        conversation, mm_data, mm_uuids = await self._parse_chat_messages_async(
            messages, self._with_k3_media_io_defaults(params), content_format="openai"
        )

        _prepare_k3_conversation(messages, conversation, tool_attrs)
        _keep_k3_message_tools(messages, conversation)
        token_ids = await self._apply_chat_template_async(conversation, params)
        prompt = parse_dec_only_prompt(token_ids)
        if mm_data is not None:
            prompt["multi_modal_data"] = mm_data
        if mm_uuids is not None:
            prompt["multi_modal_uuids"] = mm_uuids

        return conversation, prompt
