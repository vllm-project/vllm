# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
from typing import TYPE_CHECKING, Any, cast

from transformers import PreTrainedTokenizerBase

from vllm.config import VllmConfig
from vllm.exceptions import VLLMValidationError
from vllm.inputs import TextPrompt, TokensPrompt
from vllm.logger import init_logger
from vllm.multimodal.media.connector import merge_media_io_kwargs
from vllm.renderers.chat_utils import (
    ChatCompletionMessageParam,
    ConversationMessage,
    parse_chat_messages,
    parse_chat_messages_async,
)
from vllm.renderers.chat_utils.chat_message import (
    TEXT_PART_TYPES,
    parse_chat_message_content_mm_part,
)
from vllm.tokenizers.hf import HfTokenizer, ThreadSafeHFTokenizerMixin
from vllm.transformers_utils.processors.kimi_k3 import encode_k3_text_prompt
from vllm.utils.async_utils import make_async

from .base import HF_SERVER_OWNED_CHAT_TEMPLATE_KWARGS, SERVER_TOKENIZED_KEY
from .hf import BaseHfRenderer
from .inputs import DictPrompt
from .inputs.preprocess import parse_dec_only_prompt
from .kimi_k3_frontend import (
    K3ChatEncoder,
    KimiK3RendererOptions,
    build_chat_encoder,
    make_k3_byte_detokenizer,
)
from .params import ChatParams, TokenizeParams

if TYPE_CHECKING:
    from .base import IncrementalDetokenizerFactory

logger = init_logger(__name__)

# Keep the original image mode (including the alpha channel) for K3 instead of
# flattening images onto a background color. Server-level (--media-io-kwargs)
# and request-level media_io_kwargs still take precedence over this default.
_K3_MEDIA_IO_DEFAULTS: dict[str, dict[str, Any]] = {"image": {"image_mode": None}}
_K3_THINKING_EFFORTS = ("low", "high", "max")
_K31_THINKING_EFFORTS = ("low", "medium", "high", "max")


def _merge_k3_media_io_kwargs(
    media_io_kwargs: dict[str, dict[str, Any]] | None,
) -> dict[str, dict[str, Any]] | None:
    return merge_media_io_kwargs(_K3_MEDIA_IO_DEFAULTS, media_io_kwargs)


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


def _prepare_k3_conversation(
    messages: list[ChatCompletionMessageParam],
    conversation: list[ConversationMessage],
    tool_attrs: dict[int, tuple[str, int]],
) -> None:
    """Restore K3's content parts and add the encoder's private tool attributes.

    The encoder renders and tokenizes each part in order with no separator.
    Parsing joins the text parts of a tool message with newlines, so those are
    taken from the request instead.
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


def _k3_tokenizer_cls(tokenizer: HfTokenizer) -> type[PreTrainedTokenizerBase]:
    """The tokenizer's class; for a pooled tokenizer, the class it wraps (the
    pool overrides apply_chat_template to route calls to its copies)."""
    tokenizer_cls: type[PreTrainedTokenizerBase] = type(tokenizer)
    if issubclass(tokenizer_cls, ThreadSafeHFTokenizerMixin):
        tokenizer_cls = cast(type[PreTrainedTokenizerBase], tokenizer_cls.__bases__[0])
    return tokenizer_cls


class KimiK3Renderer(BaseHfRenderer[HfTokenizer]):
    """Render chat prompts with Kimi K3's Python XTML encoding.

    K3 ships no Jinja chat template; its tokenizer renders messages through
    `encoding_k3` instead. We tokenize eagerly so the structural markers keep
    their special-token ids while user- and tool-supplied text stays ordinary.
    """

    _server_owned_chat_template_kwargs = HF_SERVER_OWNED_CHAT_TEMPLATE_KWARGS
    _renderer_kwarg_names = KimiK3RendererOptions.names()

    def __init__(self, config: VllmConfig, tokenizer: HfTokenizer | None) -> None:
        super().__init__(config, tokenizer)

        # Frontend options from --renderer-kwargs (see kimi_k3_frontend).
        self.options = KimiK3RendererOptions.from_kwargs(
            getattr(self.model_config, "renderer_kwargs", None)
        )
        # The renderer's own chat encoder (fast_split / token_cache_bytes);
        # None keeps the tokenizer's encoding (the stock path).
        self._chat_encoder: K3ChatEncoder | None = None
        if self.options.wants_chat_encoder and self.tokenizer is not None:
            if isinstance(self.tokenizer, ThreadSafeHFTokenizerMixin):
                # Pooled tokenizers route calls through copies; keep that path.
                logger.warning(
                    "Kimi K3 fast_split/token_cache_bytes ignored for a pooled "
                    "tokenizer"
                )
            else:
                self._chat_encoder = build_chat_encoder(
                    self.tokenizer, _k3_tokenizer_cls(self.tokenizer), self.options
                )

        self._thinking_efforts = (
            _K31_THINKING_EFFORTS
            if self.model_config.hf_config.model_type == "kimi_k31"
            else _K3_THINKING_EFFORTS
        )
        self._apply_chat_template_async = make_async(
            self._apply_chat_template, executor=self._executor
        )

    def _apply_chat_template(
        self,
        conversation: list[ConversationMessage],
        params: ChatParams,
    ) -> list[int]:
        tokenizer = self.get_tokenizer()
        tokenizer_cls = _k3_tokenizer_cls(tokenizer)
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
        _apply_k3_thinking_kwargs(kwargs, self._thinking_efforts)
        if params.tool_choice not in (None, "auto"):
            kwargs["tool_choice"] = _dump_k3_template_value(params.tool_choice)
        if params.response_format is not None:
            kwargs["response_format"] = _dump_k3_template_value(params.response_format)
        kwargs["tokenize"] = True
        try:
            if (encoder := self._chat_encoder) is not None:
                return encoder.apply_chat_template(conversation, **kwargs)
            return tokenizer.apply_chat_template(conversation, **kwargs)
        except AssertionError as e:
            # The checkpoint's encoder asserts on request values it rejects.
            raise VLLMValidationError(str(e)) from e

    def get_incremental_detokenizer_factory(self) -> "IncrementalDetokenizerFactory":
        if self.options.byte_detokenizer:
            return make_k3_byte_detokenizer
        return None

    def _mark_server_tokenized(self, prompt: DictPrompt) -> None:
        if self.options.skip_id_validation:
            cast(dict, prompt)[SERVER_TOKENIZED_KEY] = True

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
        conversation, mm_data, mm_uuids = parse_chat_messages(
            messages,
            self.model_config,
            content_format="openai",
            media_io_kwargs=_merge_k3_media_io_kwargs(params.media_io_kwargs),
            mm_processor_kwargs=params.mm_processor_kwargs,
        )

        _prepare_k3_conversation(messages, conversation, tool_attrs)
        prompt = parse_dec_only_prompt(self._apply_chat_template(conversation, params))
        self._mark_server_tokenized(prompt)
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
        conversation, mm_data, mm_uuids = await parse_chat_messages_async(
            messages,
            self.model_config,
            content_format="openai",
            media_io_kwargs=_merge_k3_media_io_kwargs(params.media_io_kwargs),
            mm_processor_kwargs=params.mm_processor_kwargs,
        )

        _prepare_k3_conversation(messages, conversation, tool_attrs)
        token_ids = await self._apply_chat_template_async(conversation, params)
        prompt = parse_dec_only_prompt(token_ids)
        self._mark_server_tokenized(prompt)
        if mm_data is not None:
            prompt["multi_modal_data"] = mm_data
        if mm_uuids is not None:
            prompt["multi_modal_uuids"] = mm_uuids

        return conversation, prompt
