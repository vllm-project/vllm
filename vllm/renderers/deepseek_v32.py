# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

from vllm.config import VllmConfig
from vllm.renderers.chat_utils import (
    ChatCompletionMessageParam,
    ConversationMessage,
)
from vllm.tokenizers.deepseek_v32 import DeepseekV32Tokenizer
from vllm.utils.async_utils import make_async

from .base import SERVER_OWNED_CHAT_TEMPLATE_KWARGS
from .hf import BaseHfRenderer
from .inputs import DictPrompt
from .inputs.preprocess import parse_dec_only_prompt
from .params import EMPTY_MM_PARAMS, ChatParams, MMParams


class DeepseekV32Renderer(BaseHfRenderer[DeepseekV32Tokenizer]):
    _server_owned_chat_template_kwargs = SERVER_OWNED_CHAT_TEMPLATE_KWARGS

    def __init__(
        self,
        config: VllmConfig,
        tokenizer: DeepseekV32Tokenizer | None,
    ) -> None:
        super().__init__(config, tokenizer)

        self._apply_chat_template_async = make_async(
            self._apply_chat_template, executor=self._executor
        )

    def continues_chat_message(
        self, messages: list[ChatCompletionMessageParam], params: ChatParams
    ) -> bool:
        role = messages[-1]["role"] if messages else None
        # Standalone derender skips the encoder's assistant-only prefix check.
        if params.continue_final_message:
            return role == "assistant"
        if params.add_generation_prompt:
            return False
        return role in ("user", "developer", "system")

    def _apply_chat_template(self, *args, **kwargs):
        return self.get_tokenizer().apply_chat_template(*args, **kwargs)

    def render_messages(
        self,
        messages: list[ChatCompletionMessageParam],
        params: ChatParams,
        mm_params: MMParams = EMPTY_MM_PARAMS,
    ) -> tuple[list[ConversationMessage], DictPrompt]:
        conversation, mm_data, mm_uuids = self._parse_chat_messages(
            messages, mm_params, content_format="string"
        )

        prompt_raw = self._apply_chat_template(
            conversation=conversation,
            messages=messages,
            **params.get_apply_chat_template_kwargs(),
        )

        prompt = parse_dec_only_prompt(prompt_raw)
        if mm_data is not None:
            prompt["multi_modal_data"] = mm_data
        if mm_uuids is not None:
            prompt["multi_modal_uuids"] = mm_uuids

        return conversation, prompt

    async def render_messages_async(
        self,
        messages: list[ChatCompletionMessageParam],
        params: ChatParams,
        mm_params: MMParams = EMPTY_MM_PARAMS,
    ) -> tuple[list[ConversationMessage], DictPrompt]:
        conversation, mm_data, mm_uuids = await self._parse_chat_messages_async(
            messages, mm_params, content_format="string"
        )

        prompt_raw = await self._apply_chat_template_async(
            conversation=conversation,
            messages=messages,
            **params.get_apply_chat_template_kwargs(),
        )

        prompt = parse_dec_only_prompt(prompt_raw)
        if mm_data is not None:
            prompt["multi_modal_data"] = mm_data
        if mm_uuids is not None:
            prompt["multi_modal_uuids"] = mm_uuids

        return conversation, prompt
