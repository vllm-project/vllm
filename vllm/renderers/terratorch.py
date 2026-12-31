# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

from vllm.renderers.chat_utils import (
    ChatCompletionMessageParam,
    ConversationMessage,
)

from .base import BaseRenderer
from .inputs import DictPrompt
from .inputs.preprocess import parse_dec_only_prompt
from .params import EMPTY_MM_PARAMS, ChatParams, MMParams


class TerratorchRenderer(BaseRenderer):
    def render_messages(
        self,
        messages: list[ChatCompletionMessageParam],
        params: ChatParams,
        mm_params: MMParams = EMPTY_MM_PARAMS,
    ) -> tuple[list[ConversationMessage], DictPrompt]:
        conversation, mm_data, mm_uuids = self._parse_chat_messages(
            messages, mm_params, content_format="string"
        )

        prompt = parse_dec_only_prompt([1])  # Dummy token IDs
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

        prompt = parse_dec_only_prompt([1])  # Dummy token IDs
        if mm_data is not None:
            prompt["multi_modal_data"] = mm_data
        if mm_uuids is not None:
            prompt["multi_modal_uuids"] = mm_uuids

        return conversation, prompt
