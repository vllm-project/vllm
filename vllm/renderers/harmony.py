# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Native Harmony chat renderer for GPT-OSS models.

Renders chat conversations directly to token IDs via `openai_harmony`,
matching the online Harmony serving path and the Rust frontend's
`HarmonyChatRenderer`.
"""

from vllm.config import VllmConfig
from vllm.entrypoints.openai.parser.harmony_utils import (
    build_harmony_chat_messages,
    render_for_completion,
)
from vllm.exceptions import VLLMValidationError
from vllm.renderers.chat_utils import (
    ChatCompletionMessageParam,
    ConversationMessage,
    has_non_text_content,
    parse_chat_messages,
    parse_chat_messages_async,
)
from vllm.tokenizers.hf import HfTokenizer
from vllm.utils.async_utils import make_async

from .base import HF_SERVER_OWNED_CHAT_TEMPLATE_KWARGS
from .hf import BaseHfRenderer
from .inputs import DictPrompt
from .inputs.preprocess import parse_dec_only_prompt
from .params import ChatParams


class HarmonyRenderer(BaseHfRenderer[HfTokenizer]):
    """Render chat prompts with `openai_harmony` directly to token IDs."""

    _server_owned_chat_template_kwargs = HF_SERVER_OWNED_CHAT_TEMPLATE_KWARGS

    def __init__(
        self,
        config: VllmConfig,
        tokenizer: HfTokenizer | None,
    ) -> None:
        super().__init__(config, tokenizer)
        self._render_async = make_async(self._render, executor=self._executor)

    def validate_request_chat_template(self) -> None:
        raise VLLMValidationError(
            "Harmony tokenizer mode does not accept a Jinja chat template. "
            "Use tokenizer_mode='hf' to apply a custom Jinja chat template.",
            parameter="chat_template",
        )

    def _render(
        self,
        messages: list[ChatCompletionMessageParam],
        params: ChatParams,
    ) -> list[int]:
        kwargs = params.chat_template_kwargs or {}

        if params.chat_template is not None or kwargs.get("chat_template") is not None:
            raise VLLMValidationError(
                "Harmony native chat encoding does not accept a Jinja chat "
                "template. Use tokenizer_mode='hf' to apply a custom Jinja "
                "chat template.",
                parameter="chat_template",
            )
        if kwargs.get("continue_final_message"):
            raise VLLMValidationError(
                "Harmony renderer does not support continue_final_message.",
                parameter="continue_final_message",
            )

        raw_effort = params.reasoning_effort
        if raw_effort is None:
            raw_effort = kwargs.get("reasoning_effort")
        reasoning_effort = self.chat_template_config.resolve_reasoning_effort(
            raw_effort
        )

        add_generation_prompt = kwargs.get("add_generation_prompt")
        if add_generation_prompt is None:
            add_generation_prompt = True

        harmony_messages = build_harmony_chat_messages(
            messages,
            tools=kwargs.get("tools"),
            reasoning_effort=reasoning_effort,
        )
        return render_for_completion(
            harmony_messages,
            add_generation_prompt=add_generation_prompt,
        )

    def render_messages(
        self,
        messages: list[ChatCompletionMessageParam],
        params: ChatParams,
    ) -> tuple[list[ConversationMessage], DictPrompt]:
        if has_non_text_content(messages):
            raise VLLMValidationError(
                "Harmony renderer does not support multimodal inputs.",
                parameter="messages",
            )
        conversation, mm_data, _ = parse_chat_messages(
            messages,
            self.model_config,
            content_format="string",
            media_io_kwargs=params.media_io_kwargs,
            mm_processor_kwargs=params.mm_processor_kwargs,
        )
        if mm_data:
            raise VLLMValidationError(
                "Harmony renderer does not support multimodal inputs.",
                parameter="messages",
            )

        token_ids = self._render(messages, params)
        return conversation, parse_dec_only_prompt(token_ids)

    async def render_messages_async(
        self,
        messages: list[ChatCompletionMessageParam],
        params: ChatParams,
    ) -> tuple[list[ConversationMessage], DictPrompt]:
        if has_non_text_content(messages):
            raise VLLMValidationError(
                "Harmony renderer does not support multimodal inputs.",
                parameter="messages",
            )
        conversation, mm_data, _ = await parse_chat_messages_async(
            messages,
            self.model_config,
            content_format="string",
            media_io_kwargs=params.media_io_kwargs,
            mm_processor_kwargs=params.mm_processor_kwargs,
        )
        if mm_data:
            raise VLLMValidationError(
                "Harmony renderer does not support multimodal inputs.",
                parameter="messages",
            )

        token_ids = await self._render_async(messages, params)
        return conversation, parse_dec_only_prompt(token_ids)
