# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
import json
from typing import Any, cast

from transformers import PreTrainedTokenizerBase

from vllm.config import VllmConfig
from vllm.exceptions import VLLMValidationError
from vllm.renderers.chat_utils import (
    ChatCompletionMessageParam,
    ConversationMessage,
    parse_chat_messages,
    parse_chat_messages_async,
)
from vllm.tokenizers.hf import HfTokenizer, ThreadSafeHFTokenizerMixin
from vllm.utils.async_utils import make_async
from vllm.utils.func_utils import supports_kw

from .base import HF_SERVER_OWNED_CHAT_TEMPLATE_KWARGS
from .hf import BaseHfRenderer
from .inputs import DictPrompt
from .inputs.preprocess import parse_dec_only_prompt
from .params import ChatParams


def _reorder_tool_results(
    messages: list[ChatCompletionMessageParam],
) -> list[ChatCompletionMessageParam]:
    """Match Qwen4's rendering order before collecting multimodal payloads."""
    normalized: list[ChatCompletionMessageParam] = []
    id_index: dict[str, int] = {}
    i = 0
    while i < len(messages):
        message = messages[i]
        role = message.get("role")
        if role == "assistant":
            id_index = {}
            tool_calls = message.get("tool_calls")
            if isinstance(tool_calls, list):
                for position, tool_call in enumerate(tool_calls):
                    if not isinstance(tool_call, dict):
                        continue
                    call_id = tool_call.get("id")
                    if call_id is not None:
                        id_index.setdefault(str(call_id), position)
        if role != "tool":
            normalized.append(message)
            i += 1
            continue

        run: list[tuple[int, ChatCompletionMessageParam]] = []
        unresolved = False
        while i < len(messages) and messages[i].get("role") == "tool":
            tool_message = messages[i]
            call_id = tool_message.get("tool_call_id", tool_message.get("id"))
            position = id_index.get(str(call_id), -1) if call_id is not None else -1
            unresolved |= position < 0
            run.append((position, tool_message))
            i += 1
        if not unresolved:
            run.sort(key=lambda item: item[0])
        normalized.extend(item[1] for item in run)
    return normalized


def _expand_tool_references(
    conversation: list[ConversationMessage], tools: list[dict[str, Any]] | None
) -> list[ConversationMessage]:
    """Represent tool references as text for Qwen4's native encoder."""
    definitions = {}
    for tool in tools or []:
        function = tool.get("function", tool)
        if isinstance(function, dict) and isinstance(function.get("name"), str):
            definitions[function["name"]] = function
    normalized: list[ConversationMessage] = []
    for message in conversation:
        content = message.get("content")
        if not isinstance(content, list):
            normalized.append(message)
            continue
        parts = []
        for part in content:
            if not isinstance(part, dict) or part.get("type") != "tool_reference":
                parts.append(part)
                continue
            name = part.get("name")
            if not isinstance(name, str) or not name:
                raise VLLMValidationError("tool_reference requires a tool name")
            data: dict[str, Any] = {"tool_name": name}
            if name in definitions:
                data["definition"] = definitions[name]
            parts.append({"type": "text", "text": json.dumps(data, ensure_ascii=False)})
        normalized.append({**message, "content": parts})
    return normalized


class Qwen4Renderer(BaseHfRenderer[HfTokenizer]):
    """Render prompts with the checkpoint's native Qwen4 chat encoder."""

    _server_owned_chat_template_kwargs = HF_SERVER_OWNED_CHAT_TEMPLATE_KWARGS

    def __init__(self, config: VllmConfig, tokenizer: HfTokenizer | None) -> None:
        super().__init__(config, tokenizer)
        self._apply_chat_template_async = make_async(
            self._apply_chat_template, executor=self._executor
        )

    def _apply_chat_template(
        self,
        conversation: list[ConversationMessage],
        params: ChatParams,
    ) -> list[int]:
        tokenizer = self.get_tokenizer()
        tokenizer_cls: type[PreTrainedTokenizerBase] = type(tokenizer)
        if issubclass(tokenizer_cls, ThreadSafeHFTokenizerMixin):
            tokenizer_cls = cast(
                type[PreTrainedTokenizerBase], tokenizer_cls.__bases__[0]
            )
        if (
            tokenizer_cls.apply_chat_template
            is PreTrainedTokenizerBase.apply_chat_template
        ):
            raise VLLMValidationError(
                "The qwen4 tokenizer mode requires native chat encoding.",
                parameter="tokenizer_mode",
            )

        kwargs = params.get_apply_chat_template_kwargs()
        if kwargs.pop("chat_template", None) is not None:
            raise VLLMValidationError(
                "Qwen4 native chat encoding does not accept a Jinja chat template.",
                parameter="chat_template",
            )
        kwargs.pop("continue_final_message", None)
        if params.continue_final_message:
            raise VLLMValidationError(
                "Qwen4 native chat encoding does not support continuing "
                "a final message.",
                parameter="continue_final_message",
            )
        if "thinking" in kwargs:
            kwargs["enable_thinking"] = kwargs.pop("thinking")
        if kwargs.get("reasoning_effort") == "none":
            kwargs["reasoning_effort"] = "off"
        tools = kwargs.pop("tools", None)
        conversation = _expand_tool_references(conversation, tools)
        kwargs = {
            key: value
            for key, value in kwargs.items()
            if supports_kw(
                tokenizer_cls.apply_chat_template, key, allow_var_kwargs=False
            )
        }
        kwargs["tokenize"] = True
        return tokenizer.apply_chat_template(conversation, tools=tools, **kwargs)

    def render_messages(
        self,
        messages: list[ChatCompletionMessageParam],
        params: ChatParams,
    ) -> tuple[list[ConversationMessage], DictPrompt]:
        messages = _reorder_tool_results(messages)
        conversation, mm_data, mm_uuids = parse_chat_messages(
            messages,
            self.model_config,
            content_format="openai",
            media_io_kwargs=params.media_io_kwargs,
            mm_processor_kwargs=params.mm_processor_kwargs,
            # The native encoder tokenizes each tool-result part separately;
            # Jinja-oriented joining changes its token IDs.
            normalize_for_jinja=False,
        )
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
        messages = _reorder_tool_results(messages)
        conversation, mm_data, mm_uuids = await parse_chat_messages_async(
            messages,
            self.model_config,
            content_format="openai",
            media_io_kwargs=params.media_io_kwargs,
            mm_processor_kwargs=params.mm_processor_kwargs,
            # The native encoder tokenizes each tool-result part separately;
            # Jinja-oriented joining changes its token IDs.
            normalize_for_jinja=False,
        )
        token_ids = await self._apply_chat_template_async(conversation, params)
        prompt = parse_dec_only_prompt(token_ids)
        if mm_data is not None:
            prompt["multi_modal_data"] = mm_data
        if mm_uuids is not None:
            prompt["multi_modal_uuids"] = mm_uuids
        return conversation, prompt
