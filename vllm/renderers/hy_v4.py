# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
from typing import TYPE_CHECKING

from typing_extensions import override

from .hf import HfRenderer

if TYPE_CHECKING:
    from vllm.entrypoints.chat_utils import ChatTemplateContentFormat

    from .chat_utils import ChatCompletionMessageParam
    from .params import ChatParams


class HYV4Renderer(HfRenderer):
    """HF rendering with string content for the default HYV4 VL template.

    The VL template renders only text parts, but the AST-based content-format
    detection picks `openai` for it, which would drop image placeholders.
    """

    @override
    def continues_chat_message(
        self, messages: list["ChatCompletionMessageParam"], params: "ChatParams"
    ) -> bool:
        if params.chat_template is not None:
            return super().continues_chat_message(messages, params)
        if params.continue_final_message:
            return True
        # The default template also omits hy_end for assistant prefill and retry.
        kwargs = params.chat_template_kwargs
        return (
            bool(messages)
            and messages[-1]["role"] == "assistant"
            and (
                bool(kwargs.get("raw_last_assistant"))
                or kwargs.get("fallback_strategy") == "reasoning_toolcall_retry"
            )
        )

    @override
    def _resolve_content_format(
        self, params: "ChatParams"
    ) -> "ChatTemplateContentFormat":
        if params.chat_template is None:
            given_format = params.chat_template_content_format
            return "string" if given_format == "auto" else given_format
        return super()._resolve_content_format(params)
