# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
from typing import cast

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

_IM_END = "<|im_end|>"
_THINK_CLOSE = "</think>"


def _has_assistant_content(message: ConversationMessage) -> bool:
    content = message.get("content")
    if isinstance(content, str):
        return True
    if isinstance(content, list):
        return len(content) > 0
    return False


def _keep_thinking_open(message: ConversationMessage) -> bool:
    reasoning = message.get("reasoning") or message.get("reasoning_content")
    return (
        bool(reasoning)
        and not _has_assistant_content(message)
        and not message.get("tool_calls")
    )


def _strip_trailing_tokens(token_ids: list[int], suffix: list[int]) -> list[int] | None:
    if suffix and len(token_ids) >= len(suffix) and token_ids[-len(suffix) :] == suffix:
        return token_ids[: -len(suffix)]
    return None


def _strip_final_turn_terminator(
    token_ids: list[int],
    tokenizer: HfTokenizer,
    *,
    keep_thinking_open: bool,
) -> list[int]:
    im_end_ids = tokenizer.encode(_IM_END, add_special_tokens=False)
    newline_ids = tokenizer.encode("\n", add_special_tokens=False)
    stripped = _strip_trailing_tokens(token_ids, im_end_ids + newline_ids)
    if stripped is None:
        stripped = _strip_trailing_tokens(token_ids, im_end_ids)
    if stripped is None:
        raise VLLMValidationError(
            "Qwen4 native chat encoding did not end with the expected turn "
            "terminator for `continue_final_message`.",
            parameter="continue_final_message",
        )
    if keep_thinking_open:
        think_close_ids = tokenizer.encode(_THINK_CLOSE, add_special_tokens=False)
        without_think_close = _strip_trailing_tokens(stripped, think_close_ids)
        if without_think_close is not None:
            stripped = without_think_close
    return stripped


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
        continue_final_message = bool(kwargs.pop("continue_final_message", False))
        if continue_final_message:
            if kwargs.get("add_generation_prompt", False):
                raise VLLMValidationError(
                    "Cannot set both `continue_final_message` and "
                    "`add_generation_prompt` to True.",
                    parameter="continue_final_message",
                )
            if not conversation or conversation[-1].get("role") != "assistant":
                raise VLLMValidationError(
                    "Cannot set `continue_final_message` to True when the "
                    "last message is not from the assistant.",
                    parameter="continue_final_message",
                )
            kwargs["add_generation_prompt"] = False
        if "thinking" in kwargs:
            kwargs["enable_thinking"] = kwargs.pop("thinking")
        if kwargs.get("reasoning_effort") == "none":
            kwargs["reasoning_effort"] = "off"
        tools = kwargs.pop("tools", None)
        native_continue = continue_final_message and supports_kw(
            tokenizer_cls.apply_chat_template,
            "continue_final_message",
            allow_var_kwargs=False,
        )
        kwargs = {
            key: value
            for key, value in kwargs.items()
            if supports_kw(
                tokenizer_cls.apply_chat_template, key, allow_var_kwargs=False
            )
        }
        if native_continue:
            kwargs["continue_final_message"] = True
        kwargs["tokenize"] = True
        token_ids = tokenizer.apply_chat_template(conversation, tools=tools, **kwargs)
        if continue_final_message and not native_continue:
            return _strip_final_turn_terminator(
                list(token_ids),
                tokenizer,
                keep_thinking_open=_keep_thinking_open(conversation[-1]),
            )
        return token_ids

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
